"""Queued decode launches (DSV41_QUEUE_DEPTH, default 2): the host side, a mixin of runtime_core.DSv41GKCore.

Today's step (depth 1) reads the target's tokens, accepts on the host, launches the drafter, reads its drafts and only
then builds and launches the next target: the device idles while the host works and every launch starts on an idle
device. With depth 2 the host launches step n+1 (target + drafter, back to back behind step n's programs in the
device queue) BEFORE it reads step n; the result of step n is returned while step n+1 runs.

What makes that possible, and its limit: under SYNTHETIC acceptance (DSV41_SYNTHETIC_AL) the accepted count of a step
is a function of (launch number, slot), so the host knows every position of step n+1 without step n's readback. It
does not know step n's token values; those stay on the device: the target builds its verify rows from the previous
target call's tokens (the bonus token of each slot, row index = the accept count) and the previous drafter call's
drafts, and takes its compressor carry from the previous call's states (rows_device.token_row_ids / verify_row_ids /
carry_rows); the drafter takes its block token t_a from the same step's tokens. Under real acceptance the accept
count itself needs the readback, so the core stays at depth 1 with the depth-1 programs (queue_fallback says why).

Per-step output buffers: io_tokens / io_state / io_drafts are rings of two device tensors; launch n writes ring[n & 1]
and reads launch n-1's ring[(n-1) & 1], so a result is intact until launch n+2 ends, and the host has read launch n
before it launches n+2. Uploads go through device_io.UploadRing (side stream), readbacks through
device_io.readback_many (direct runtime reads): nothing but graphs on the graphs' stream.

Invariant: when launch n+1 is built, at most launch n is unread. The host's slot state (Slot.pos / last / drafts /
tail) is the state after the last READ launch; the launch-side state is that state advanced through the one unread
launch's record.

Slot control with a launch in flight (the serving worker, dsv41serve/worker.py, calls admit / release / step as before):
  * release (a request finished, was aborted or left the batch): waits for the in-flight launches that still run the
    slot's rows (no result is consumed out of order), then resets the slot. That launch's tokens and drafts of the
    slot are discarded at its read (slot generation). Nothing else may touch the slot's caches before those rows have
    finished; the step after a release therefore starts on an idle device (one depth-1 step).
  * admit: the slot was idle in the in-flight launch (its rows wrote nothing). The slot joins the next launch with
    host-given rows and carry (the hand-off's). step() returns only when every active, not held slot has had a launch
    read in this call, so the call that admits reads two launches (the in-flight one and the first with the new slot).
  * hold (a slot that runs its rows but commits nothing): the pipeline is drained first (the held slot's ids and carry
    come back to the host), then steps run at depth 1 while any slot is held.

Touched-only routed experts (DSV41_MOE_SPARSE=1) under the queue: the target is one program a size variant
(runtime_core._moe_variants), and every launch carries its own live-row mask and runs the variant picked for ITS rows.
Both are computed where the launch is built, from the launch-side slot state (the committed state advanced through the
one unread launch), never from the state at the read: a slot counts in launch n+1 exactly when launch n+1 runs its
rows. So a request that finishes in step n's tokens is still live in the already queued launch n+1 (its rows run
there; the results are discarded) and is out of the mask and of the count from the first launch after its release; a
request admitted between launches was idle (not live) in the in-flight launch and counts from the first launch that
runs its rows, with 1 live row (its first token, no drafts yet), then 6. The slots' bookkeeping and the launch order
are the same on all 64 ranks, so every rank runs the same variant in the same launch. Rank 0 reads the launch's
touched counts with its tokens and counts the overflow against the variant that launch ran.

The host canonical record (rank 0's tokens + drafts of every launch, shared memory, indexed by launch number) is kept
as a detector: every rank compares its own readback with rank 0's, counts and logs a difference, and uses rank 0's.
"""

from __future__ import annotations

import logging
import os
import time

import numpy as np
import torch

from . import host
from . import sampling as smp

log = logging.getLogger(__name__)
_QC_K = 4  # launches kept in the canonical record
_QC_N = 128 + 80  # tokens [16, 8] + drafts [16, 5]


class QueueMixin:
    # ---------------- setup ----------------
    def _q_setup(self):
        from . import runtime_core as rc
        self.queue_depth, self.queue_fallback = 1, None
        self._q_fl, self._q_n = [], 0  # launched, unread records (oldest first); launch counter
        self._q_gen = [0] * rc.NSLOT
        self._q_stats = dict(launches=0, reads=0, discarded=0, release_waits=0, noncanon=0, check_bad=0, checked=0,
                             drains=0, calls=0, double_reads=0)
        try:
            d = int(os.environ.get("DSV41_QUEUE_DEPTH", "2"))
        except ValueError:
            d = 1
        if d <= 1:
            return
        why = None
        dbg = [v for v in ("DSV41_DEBUG_ROUTE", "DSV41_TARGET_LOGITS", "DSV41_DEBUG_SEL", "DSV41_DSPARK_TRACE",
                           "DSV41_ENG_CHECK", "DSV41_DUMP_TRACE", "DSV41_DUMP_MH") if os.environ.get(v)]
        if os.environ.get("DSV41_INDEXER_RERANK", "0") == "1":
            dbg.append("DSV41_INDEXER_RERANK")
        if not self.dspark or self.fused:
            why = "it needs the two-call step with the drafter"
        elif not self.synthetic_al > 0:
            why = ("the acceptance is not synthetic (DSV41_SYNTHETIC_AL unset): the accept decision and the next "
                   "step's positions need the step's readback on the host")
        elif not (self.pack and self.engram_device):
            why = "it needs DSV41_PACK=1 and DSV41_ENGRAM=device"
        elif dbg:
            why = "a debug output switch is set (%s)" % ", ".join(dbg)
        elif os.environ.get("TORCH_NEURONX_ENABLE_STREAMS") != "1":
            why = "TORCH_NEURONX_ENABLE_STREAMS=1 is not set (the uploads would sit on the graphs' stream)"
        if why:
            self.queue_fallback = f"DSV41_QUEUE_DEPTH={d} ignored, decode runs at depth 1: {why}"
            if self.rank == 0:
                log.warning("DSv41 GK: %s", self.queue_fallback)
            return
        self.queue_depth = 2  # target + drafter of step n+1 before step n's readback
        if d > 2 and self.rank == 0:
            log.warning("DSv41 GK: DSV41_QUEUE_DEPTH=%d: depth 2 is used (deeper queues gave nothing, the host round "
                        "trip is shorter than a device step)", d)

    def _q_compile(self, sc, tsc, g):
        from sglang_neuron.backend import device_io
        from sglang_neuron.backend.stack import wrap_nki
        from . import runtime_core as rc
        from .loaders import make_shim
        R = self.R
        device_io.install()  # every graph submit waits for the side-stream uploads its thread enqueued
        self._q_check = os.environ.get("DSV41_QUEUE_CHECK", "0") == "1"
        chk = dict(q_check=True) if self._q_check else {}
        P = rc.NSLOT * rc.ROWS
        # target: the packed host inputs without x_shard / eng_win, + the row sources and the carry index
        names = [n for n in self._step_names() if n not in ("x_shard", "eng_win")]
        names += ["row_host_ids", "row_didx", "row_tidx", "row_tails", "carry_idx"]
        t = dict(self._step_template())
        t.update(row_host_ids=np.zeros((P, 1), np.float32), row_didx=np.zeros((P, 1), np.int32),
                 row_tidx=np.zeros((P, 1), np.int32), row_tails=np.zeros((rc.NSLOT, 3), np.int32),
                 carry_idx=np.zeros((1, 1), np.int32))
        self._q_tnames = names
        self._q_tpack = rc._pack_layout({n: t[n] for n in names})
        tn = ["step_pack"] + self._weight_names() + ["embed_shard"] + R.CACHES + ["prev_tokens", "prev_state", "io_drafts"]
        # DSV41_MOE_SPARSE: one queued target program a size variant, built at its first launch (_q_tfn); the packed
        # inputs (moe_live included, by _step_names) and the weights are the same for every variant
        self._q_build = (tn, dict(tsc, **chk), g, ("step_pack", self._q_tpack[0]))
        self._q_fns = {}
        if not self.moe_sparse:
            self._qfn = self._q_tfn(None)
        # drafter: no x_shard / t_a from the host
        dsc = dict(sc, top_k=3, **chk)
        dsc.pop("num_layers")
        d = self._dstep_template()
        dt = {n: d[n] for n in ("dwin_slot", "bwin_slot", "bwin_mask", "cos_m", "sin_m", "cos_b", "sin_b")}
        dt.update(row_host_ids=np.zeros((P, 1), np.float32), row_tidx=np.zeros((P, 1), np.int32))
        self._q_dpack = rc._pack_layout(dt)
        dn = ["main_hidden", "dstep_pack"] + R.D_WEIGHTS + ["embed_shard"] + R.D_CACHES + ["tok_in"]
        dk = wrap_nki(make_shim("dsv41gk.queue_kernels:dsv41_dspark_q", dn, dsc, g,
                                pack=("dstep_pack", self._q_dpack[0])), alias_outputs_in_place=True)[2]
        self._qdfn = torch.compile(lambda *x: dk(*x), backend="neuron", fullgraph=True, dynamic=False)
        # per-step output buffers: two of each (launch n writes [n & 1])
        r = self.resident
        self._q_ring = {}
        for n in ("io_tokens", "io_state", "io_drafts"):
            z = torch.zeros(r[n].numel() * r[n].element_size(), dtype=torch.uint8).view(r[n].dtype).reshape(r[n].shape)
            self._q_ring[n] = [r[n], z.contiguous().to(self.dev)]
        self._q_up = {"t": device_io.UploadRing((self._q_tpack[1],), torch.uint8, self.dev, size=2),
                      "d": device_io.UploadRing((self._q_dpack[1],), torch.uint8, self.dev, size=2)}
        self._q_hb = {"t": [np.zeros((self._q_tpack[1],), np.uint8) for _ in range(2)],
                      "d": [np.zeros((self._q_dpack[1],), np.uint8) for _ in range(2)]}
        self._q_chk_state = None

    def _q_tfn(self, v):
        """The queued target program: the dense one (v None), or the touched-only variant v (compiled at first use;
        the server's idle warm-up steps launch every sized variant once)."""
        fn = self._q_fns.get(v)
        if fn is None:
            from sglang_neuron.backend.stack import wrap_nki
            from .loaders import make_shim
            tn, tsc, g, pack = self._q_build
            if v is not None:
                tsc = dict(tsc, moe_sizes=tuple(self._moe_variants[v][2])[:tsc["num_layers"]])
            k = wrap_nki(make_shim("dsv41gk.dsv41_gk:dsv41_decode_giga_kernel_trn2", tn, tsc, g, pack=pack),
                         alias_outputs_in_place=True)[2]
            from . import runtime_core as rc
            f = rc._variant_fn(k, "dense" if v is None else self._moe_variants[v][0])
            fn = self._q_fns[v] = torch.compile(f, backend="neuron", fullgraph=True, dynamic=False)
        return fn

    def _q_target(self, live, ins):
        """Launch the target of one launch. DSV41_MOE_SPARSE: the variant for THIS launch's live rows (`live`
        [16, 8], built with the launch's rows). Returns (outs without the touched counts, variant, touched tensor)."""
        if not self.moe_sparse:
            return self._qfn(*ins), None, None
        v = self._moe_pick(live)
        first = v not in self._q_fns
        t_v = time.time()
        outs = self._q_tfn(v)(*ins)
        if first and self.rank == 0:
            name, rows, sizes = self._moe_variants[v]
            log.warning("DSv41 GK MOE_SPARSE: variant %s (<= %d live rows, mean size %.1f) first queued launch %.1f s",
                        name, rows, float(np.mean(sizes)), time.time() - t_v)
        return tuple(outs[:-1]), v, outs[-1]

    def _q_moe_want(self, rec) -> list:
        """Rank 0 reads the launch's touched counts with its tokens (the overflow counters)."""
        if rec.get("moe_v") is None:
            return []
        if self.rank != 0:  # DSV41_MOE_EXACT_LOG: every rank reads its own counts (check runs)
            return [rec["moe_t"]] if os.environ.get("DSV41_MOE_EXACT_LOG") else []
        if os.environ.get("DSV41_MOE_OVF_READ", "1") != "1":
            return []
        return [rec["moe_t"]]

    @staticmethod
    def _q_fill(layout, vals, buf):
        from . import runtime_core as rc
        for n, off, nb, shp, dt in layout[0]:
            b, dt2, _ = rc._pack_bytes(vals[n])
            assert b.size == nb and dt2 == dt, (n, b.size, nb, dt2, dt)
            buf[off:off + nb] = b
        return torch.from_numpy(buf)

    # ---------------- slot control ----------------
    def _q_admit(self, slot: int, platform: bool):
        if self.queue_depth <= 1:
            return
        if platform:
            raise ValueError("top_p / top_k / min_p rows are sampled on the host from the step's logits: not served "
                             "with DSV41_QUEUE_DEPTH > 1")
        self._q_gen[slot] += 1
        s = self.slots[slot]
        s.q_n, s.q_carry_ok = -1, True

    def _q_release(self, slot: int):
        """Before the slot is reset: wait for the in-flight launches that still run its rows."""
        if self.queue_depth <= 1:
            return
        for rec in reversed(self._q_fl):
            r = rec["slots"].get(slot)
            if r is not None and r["gen"] == self._q_gen[slot]:
                rec["ev"].synchronize()
                self._q_stats["release_waits"] += 1
                break
        self._q_gen[slot] += 1

    # ---------------- one launch: target + drafter ----------------
    def _q_launch(self, hold):
        import torch_neuronx
        from . import runtime_core as rc
        NSLOT, ROWS, OOB, NOISE = rc.NSLOT, rc.ROWS, rc.OOB, rc.NOISE
        assert len(self._q_fl) <= 1, len(self._q_fl)
        t0 = time.time()
        self._q_n += 1
        n = self._q_n
        par = n & 1
        prev = self._q_fl[-1] if self._q_fl else None
        ids = np.full((NSLOT, ROWS), 2.0, np.float32)  # idle rows: the pad id
        didx = np.full((NSLOT, ROWS), -1, np.int32)
        tidx = np.full((NSLOT, ROWS), -1, np.int32)
        tails = np.zeros((NSLOT, 3), np.int32)
        b_ids = np.zeros((NSLOT, ROWS), np.float32)  # the drafter's block rows [t_a, NOISE x 4, t_a x 3]
        b_ids[:, 1:5] = NOISE
        b_tidx = np.full((NSLOT, ROWS), -1, np.int32)
        keys = np.zeros((NSLOT, ROWS), np.int32)
        inv = np.ones((NSLOT, ROWS), np.float32)
        neg = np.zeros((NSLOT, ROWS), np.float32)
        tk = np.full((NSLOT, ROWS), float(smp.POOL + 1), np.float32)
        tp = np.ones((NSLOT, ROWS), np.float32)
        slots = {}
        live = np.zeros((NSLOT, ROWS), np.float32)  # DSV41_MOE_SPARSE: the rows of THIS launch that carry tokens
        me_l = None  # this rank's slot: (pos before the launch, kept, held, carry index, host carry)
        for si, s in enumerate(self.slots):
            tails[si] = s.tail
            if not s.active:
                continue
            held = si in hold
            u = prev["slots"].get(si) if prev is not None else None
            if u is not None and (u["gen"] != self._q_gen[si] or u["held"]):
                u = None
            pos, tail, pend = s.pos, list(s.tail), list(s.pending_prompt)
            if u is not None:  # the unread launch n-1 committed this slot: advance through it
                if held:
                    raise RuntimeError("DSv41 GK queue: a held slot with an unread launch (the hold call drains first)")
                rows_u = self._rows(s)[0]
                pos += u["kept"]
                tail = (tail + [int(x) for x in rows_u[:u["kept"]]])[-3:]
                if u["pre"]:
                    pend = pend[u["kept"]:]
            tails[si] = tail
            if pend:  # prompt rows through the GK (host ids)
                rows = pend[:rc._PROMPT_ROWS]
                k, pre = len(rows), True
                ids[si] = rows + [rows[-1]] * (ROWS - k)
            elif u is not None:  # [bonus token of launch n-1, its drafter's drafts] built on the device
                k, pre = 1 + rc.NDRAFT, False
                tidx[si, 0] = ROWS * si + u["idx"]
                didx[si, 1:] = np.minimum(np.arange(ROWS - 1), rc.NDRAFT - 1)
            else:  # the host has the ids (an admission, a read launch, a held slot)
                rows, k, pre = self._rows(s)
                ids[si] = rows
            live[si, :k] = 1.0
            if pre:
                a, kept = 0, k
                idx = k - 1
            else:
                nd = k - 1
                # the draw's key: the launch number (= the depth-1 call count)
                a = rc.synthetic_accept(self.synthetic_al, n, si, nd) if nd else 0
                kept = a + 1
                idx = a
            slots[si] = dict(gen=self._q_gen[si], a=a, kept=kept, idx=idx, pre=pre, held=held, pos=pos)
            # the drafter's block token: this launch's bonus token (device), or the slot's unchanged / next prompt id
            if held:
                b_ids[si, [0, 5, 6, 7]] = ids[si, 0]
            elif pre and len(pend) > k:
                b_ids[si, [0, 5, 6, 7]] = pend[k]
            else:
                b_tidx[si, [0, 5, 6, 7]] = ROWS * si + idx
            if s.temperature > 0.0:
                keys[si] = smp.row_keys(s.seed, pos + np.arange(ROWS))
                inv[si] = np.float32(1.0) / np.float32(s.temperature)
                neg[si] = -1.0
                tk[si] = float(s.top_k) if 0 < s.top_k <= smp.POOL else float(smp.POOL + 1)
                tp[si] = float(s.top_p)
            if si == self.slot_id:
                if u is not None:
                    cidx, carry = u["kept"] - 1, None
                elif s.q_carry_ok:
                    cidx, carry = -1, s.carry
                elif s.q_n == n - 1:  # read already; its states are still in the previous launch's buffer
                    cidx, carry = s.q_kept - 1, None
                else:
                    raise RuntimeError(f"DSv41 GK queue: slot {si} has no carry (last commit at launch {s.q_n}, "
                                       f"launch {n})")
                me_l = (pos, kept, held, cidx, carry)
        if me_l is None:
            me = rc.Slot()
            me_l = (me.pos, me.kept, True, -1, me.carry)
            md = self._slot_md(me)
            p_rows0, s0 = me.pos - me.kept, me.pos - 1
        else:
            md = self._slot_md(rc.Slot(active=True, pos=me_l[0]))
            p_rows0, s0 = (me_l[0] - 1, me_l[0] - 1) if me_l[2] else (me_l[0], me_l[0] + me_l[1] - 1)
        vals = dict(md)
        vals["carry_r2"] = me_l[4] if me_l[4] is not None else np.zeros((3, 1, 1024), np.float32)
        vals.update(row_host_ids=ids.reshape(-1, 1), row_didx=didx.reshape(-1, 1), row_tidx=tidx.reshape(-1, 1),
                    row_tails=tails, carry_idx=np.array([[me_l[3]]], np.int32),
                    smp_keys=keys.reshape(-1, 1), smp_inv=inv.reshape(-1, 1), smp_neg=neg.reshape(-1, 1),
                    smp_topk=tk.reshape(-1, 1), smp_topp=tp.reshape(-1, 1), moe_live=live.reshape(-1, 1))
        # the drafter's positional inputs of this rank's slot (as _draft, on the predicted positions)
        kept = me_l[1]
        posr = np.arange(p_rows0, p_rows0 + ROWS)
        dslot = np.where(np.arange(ROWS) < kept, posr % 128, OOB).astype(np.int32).reshape(ROWS, 1)
        if me_l[2]:
            dslot[:] = OOB
        heldp = np.array([s0 - ((s0 - j) % 128) for j in range(128)])
        vis = np.concatenate([heldp >= 0, np.array([True] * 5 + [False] * 3)])
        cm, sm = host.rope_rows(posr, False)
        cb, sb_ = host.rope_rows(np.arange(s0 + 1, s0 + 1 + ROWS), False)
        dvals = {"dwin_slot": dslot,
                 "bwin_slot": np.where(np.arange(ROWS) < 5, 128 + np.arange(ROWS), OOB).astype(np.int32).reshape(ROWS, 1),
                 "bwin_mask": np.tile(np.where(vis, 0.0, -1e30).astype(np.float32), (ROWS, 1)),
                 "cos_m": cm, "sin_m": sm, "cos_b": cb, "sin_b": sb_,
                 "row_host_ids": b_ids.reshape(-1, 1), "row_tidx": b_tidx.reshape(-1, 1)}
        R, r, ring = self.R, self.resident, self._q_ring
        t1 = time.time()
        tpk = self._q_up["t"].put(self._q_fill(self._q_tpack, vals, self._q_hb["t"][par]))
        if prev is not None:
            p_tok, p_state, p_dr = prev["outs"][0], prev["outs"][1], prev["douts"][0]
        else:
            p_tok, p_state, p_dr = (ring[x][par ^ 1] for x in ("io_tokens", "io_state", "io_drafts"))
        cur = {"io_tokens": ring["io_tokens"][par], "io_state": ring["io_state"][par]}
        ins = [tpk] + [r[x] for x in self._weight_names()] + [r["embed_shard"]]
        ins += [cur.get(x, r.get(x)) for x in R.CACHES] + [p_tok, p_state, p_dr]
        self._mark("target_submit")
        outs, moe_v, moe_t = self._q_target(live, ins)
        self._q_up["t"].used()
        t2 = time.time()
        dpk = self._q_up["d"].put(self._q_fill(self._q_dpack, dvals, self._q_hb["d"][par]))
        dins = [outs[2], dpk] + [r["d" + x] if x in R.D_MOE else r[x] for x in R.D_WEIGHTS] + [r["embed_shard"]]
        dins += [ring["io_drafts"][par] if x == "io_drafts" else r[x] for x in R.D_CACHES] + [outs[0]]
        self._mark("drafter_submit")
        douts = self._qdfn(*dins)
        self._q_up["d"].used()
        ev = torch_neuronx.current_stream().record_event()
        t3 = time.time()
        self._q_fl.append(dict(n=n, slots=slots, outs=outs, douts=douts, ev=ev, cidx=me_l[3], moe_v=moe_v, moe_t=moe_t,
                               ms=[(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3]))
        self._q_stats["launches"] += 1

    # ---------------- read one launch ----------------
    def _q_canon(self, n: int, flat: np.ndarray, ignore=None) -> np.ndarray:
        """Rank 0's tokens + drafts of launch n on every rank (shared memory, _QC_K records indexed by n % _QC_K:
        rank 0 rewrites a record only _QC_K launches later, which every rank has launched after reading this one)."""
        st = getattr(self, "_q_shm", None)
        W = 1 + _QC_N
        if st is None:
            from multiprocessing import shared_memory
            from . import runtime_core as rc
            dist, grp = self._bc_group()
            name = f"dsv41gk_qc_{os.getppid()}"
            if self.rank == 0:
                try:
                    old = shared_memory.SharedMemory(name=name)
                    old.close()
                    old.unlink()
                except FileNotFoundError:
                    pass
                shm = shared_memory.SharedMemory(name=name, create=True, size=8 * _QC_K * W)
                np.ndarray((_QC_K * W,), np.int64, buffer=shm.buf)[:] = 0
                import atexit
                atexit.register(rc._shm_unlink, shm)
            dist.barrier(group=grp)
            if self.rank != 0:
                shm = shared_memory.SharedMemory(name=name)
            arr = np.ndarray((_QC_K, W), np.int64, buffer=shm.buf)
            st = self._q_shm = (shm, arr)
            dist.barrier(group=grp)
        row = st[1][n % _QC_K]
        if self.rank == 0:
            row[1:1 + _QC_N] = flat
            row[0] = n
            return flat
        while int(row[0]) != n:
            time.sleep(0)
        canon = row[1:1 + _QC_N].copy()
        differ = canon != flat
        if ignore is not None and len(ignore):
            differ[ignore[ignore < flat.size]] = False
        if differ.any():
            self._q_stats["noncanon"] += 1
            self._noncanon = getattr(self, "_noncanon", 0) + 1
            if self._noncanon <= 20:
                bad = np.nonzero(differ)[0][:8].tolist()
                log.warning("DSv41 GK: rank %d's tokens+drafts of launch %d differ from rank 0's at %s (own %s, rank 0 "
                            "%s); rank 0's are used on the host, the device rows are this rank's own", self.rank, n, bad,
                            flat[bad].tolist(), canon[bad].tolist())
        return canon

    def _q_read(self, committed: dict, served: set):
        from sglang_neuron.backend import device_io
        from . import runtime_core as rc
        NSLOT, ROWS = rc.NSLOT, rc.ROWS
        rec = self._q_fl.pop(0)
        outs, douts, n = rec["outs"], rec["douts"], rec["n"]
        t0 = time.time()
        nchk = 3 if self._q_check else 0
        det = outs[len(outs) - 1 - nchk] if os.environ.get("DSV41_IDX_GATHER_CHECK", "1") == "1" else None
        want = [outs[0], douts[0]] + ([det] if det is not None else [])
        if self._q_check:
            want += [outs[-3], outs[-2], douts[2], outs[1], outs[-1], douts[3]]
        mw = self._q_moe_want(rec)
        vals = device_io.readback_many(mw + want, rec["ev"])
        if mw:
            self._moe_read_counts(rec["moe_v"], vals[0].numpy())
            vals = vals[1:]
        t1 = time.time()
        tok = vals[0].view(NSLOT, ROWS).to(torch.int64).numpy()
        dr = vals[1].numpy().astype(np.int64)
        if det is not None:
            gsum = vals[2].view(2, vals[2].shape[1], -1).sum(-1)
            gb = int(gsum.sum())
            self.gather_bad_last = gb
            self.gather_bad = getattr(self, "gather_bad", 0) + gb
            if gb:
                log.warning("DSv41 GK: rank %d GATHER_BAD %d corrupt gathered positions in launch %d (program x index "
                            "layer %s; total %d)", self.rank, gb, n, (gsum > 0).nonzero().tolist()[:8], self.gather_bad)
        both = self._q_canon(n, np.concatenate([tok.reshape(-1), dr.reshape(-1)]))
        toks_all, dr = both[:tok.size].reshape(tok.shape), both[tok.size:].reshape(dr.shape)
        self._check_tokens(toks_all, "tokens")
        self._check_tokens(dr, "drafts")
        self._syn_calls = n
        if self._q_check:  # the rows / carry the device built against the ones the host would have uploaded
            q_ids, q_car, q_ta, q_st = (vals[i].numpy() for i in (-6, -5, -4, -3))
            q_x, q_dx = (vals[i].float().numpy() for i in (-2, -1))
            q_ids = q_ids.reshape(NSLOT, ROWS)
            own = slice(2 * self.q, 2 * self.q + 2)
            emb = lambda rows: torch.from_numpy(self.tables.embed_rows(rows).copy()).view(torch.bfloat16).float().numpy()  # noqa: E731
            me = self.slots[self.slot_id]
            mr = rec["slots"].get(self.slot_id)
            mine = mr is not None and mr["gen"] == self._q_gen[self.slot_id] and me.active
            bad = []
            if mine and not np.array_equal(emb(self._rows(me)[0][own]), q_x):
                bad.append(("x_shard", self.slot_id, int((emb(self._rows(me)[0][own]) != q_x).sum())))
            for si, r in rec["slots"].items():
                s = self.slots[si]
                if r["gen"] != self._q_gen[si] or not s.active:
                    continue
                exp = np.asarray(self._rows(s)[0], np.float32)
                self._q_stats["checked"] += 1
                if not np.array_equal(exp, q_ids[si]):
                    bad.append(("rows", si, exp.tolist(), q_ids[si].tolist()))
            ps = self._q_chk_state
            if rec["cidx"] >= 0 and ps is not None and ps[0] == n - 1:
                if not np.array_equal(ps[1][:, rec["cidx"]], q_car[:, 0]):
                    bad.append(("carry", self.slot_id, rec["cidx"], float(np.abs(ps[1][:, rec["cidx"]] - q_car[:, 0]).max())))
            self._q_chk_state = (n, q_st.copy())
        for si, r in rec["slots"].items():
            s = self.slots[si]
            if r["gen"] != self._q_gen[si] or not s.active:
                self._q_stats["discarded"] += 1
                continue
            served.add(si)
            if r["held"]:
                continue
            if s.pos != r["pos"]:
                self.bad_events = getattr(self, "bad_events", 0) + 1
                log.error("DSv41 GK rank %d: BAD_EVENT %d queue launch %d ran slot %d at position %d, the slot is at %d",
                          self.rank, self.bad_events, n, si, r["pos"], s.pos)
                raise RuntimeError(f"DSv41 GK queue: slot {si} launched at {r['pos']}, committed state at {s.pos}")
            srows, sk, spre = self._rows(s)
            t = toks_all[si]
            new = None
            if spre:
                s.pending_prompt = s.pending_prompt[sk:]
                kept = sk
                s.pos += sk
                if not s.pending_prompt:
                    s.last = int(t[sk - 1])
                    new = [s.last]
                else:
                    s.last = s.pending_prompt[0]
            else:
                a = r["a"]
                new = [int(x) for x in srows[1:1 + a]] + [int(t[a])]
                if os.environ.get("DSV41_DEBUG_DRAFTS"):
                    self.debug_log.append((si, s.pos, list(srows[1:sk]), [int(x) for x in t[:sk]], a))
                kept = a + 1
                s.pos += kept
                s.last = new[-1]
            assert kept == r["kept"] and spre == r["pre"], (si, kept, r)
            if new is not None:
                committed.setdefault(si, []).extend(new)
            s.tail = (s.tail + [int(x) for x in srows[:kept]])[-3:]
            s.kept = kept
            s.step += 1
            s.q_n, s.q_idx, s.q_kept, s.q_carry_ok = n, r["idx"], kept, False
            if not s.pending_prompt:  # the launch's drafter drafted for it
                s.drafts = [int(x) for x in dr[si]]
        if self._q_check:
            q_ta = q_ta.reshape(NSLOT)
            if mine:  # the drafter's block rows [t_a, NOISE x 4, t_a x 3] of this rank
                brows = [me.last] + [rc.NOISE] * 4 + [me.last] * 3
                if not np.array_equal(emb(brows[own]), q_dx):
                    bad.append(("d_x_shard", self.slot_id, int((emb(brows[own]) != q_dx).sum())))
            for si, s in enumerate(self.slots):
                r = rec["slots"].get(si)
                if r is None or r["gen"] != self._q_gen[si] or not s.active:
                    continue
                if float(q_ta[si]) != float(s.last):
                    bad.append(("t_a", si, s.last, float(q_ta[si])))
            if bad:
                self._q_stats["check_bad"] += len(bad)
                if self._q_stats["check_bad"] <= 20:
                    log.error("DSv41 GK rank %d: QUEUE_CHECK launch %d: %s", self.rank, n, bad[:4])
        self._q_stats["reads"] += 1
        self._q_last_ms = rec["ms"] + [(t1 - t0) * 1e3, (time.time() - t1) * 1e3]
        self._mark("q_read")

    def _q_drain(self, committed: dict, served: set, hold) -> bool:
        """Read everything in flight; then the carry of this rank's slot comes back to the host if the slot is held
        (its states buffer is rewritten by the launches it does not commit in)."""
        ran = bool(self._q_fl)
        while self._q_fl:
            self._q_read(committed, served)
        self._q_stats["drains"] += 1
        me = self.slots[self.slot_id]
        if me.active and self.slot_id in hold and not me.q_carry_ok:
            if me.q_n != self._q_n:
                raise RuntimeError(f"DSv41 GK queue: held slot {self.slot_id} last committed at launch {me.q_n} of "
                                   f"{self._q_n}")
            st = self._q_ring["io_state"][me.q_n & 1].cpu().numpy()  # nothing is queued: a plain read
            me.carry = st[:, me.q_kept - 1:me.q_kept, :].copy()
            me.q_carry_ok = True
        return ran

    # ---------------- the step ----------------
    def _q_step(self, hold=()):
        hold = frozenset(hold)
        T0 = time.time()
        committed, served = {}, set()
        need = {si for si, s in enumerate(self.slots) if s.active and si not in hold}
        self._q_stats["calls"] += 1
        if hold:  # depth 1 while a slot is held
            ran = self._q_drain(committed, served, hold)
            if not ran or not need <= served:
                self._q_launch(hold)
                self._q_drain(committed, served, hold)
        else:
            reads = 0
            while True:
                while len(self._q_fl) < self.queue_depth:
                    self._q_launch(hold)
                self._q_read(committed, served)
                reads += 1
                if need <= served:
                    break
            if reads > 1:
                self._q_stats["double_reads"] += 1
        # launch-side build + target submit, drafter build + submit, readback wait, bookkeeping (the read launch), call
        self.timing = [round(x, 2) for x in getattr(self, "_q_last_ms", [0.0] * 5)] + [round((time.time() - T0) * 1e3, 2)]
        return committed
