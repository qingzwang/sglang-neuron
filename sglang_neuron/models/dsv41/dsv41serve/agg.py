"""DSV41_AGG=1: the aggregated one-node server (prefill and decode on the same 64 ranks of one trn2.48xlarge, one
SGLang server without --disaggregation-mode; tools/dsv41/README.md, "Aggregated one-node deployment").

One model host owns both engines on every rank: the decode GK core (dense experts, DSV41_MOE_SPARSE=0) and the dsv41cp
prefill engine, which reads the GK's device tensors instead of loading its own copies (shared_of) and keeps its own
remaining projections as FP8 (prep_hook). SGLang's own scheduler interleaves the two: an EXTEND forward runs the
prefill engine (PrefillHostCP.extend: chunked prefill, radix hits, HiCache loads), a DECODE forward runs the GK
(worker.Engine.decode); a forward is synchronous, so every rank runs one program at a time.

AggEngine (the worker's engine in this mode):
- at a request's first engine call its GK slot is planned (worker.Engine.choose_slot over the slots neither decoding
  nor planned; rows_from R = the slot's retained prefix in whole 512 pages, the PD plan_dest rule) and handed to the
  prefill as its rows_from;
- after a request's final call, in the same forward: the local hand-off (HandOff.stage: the agg_kernel program a 16K
  piece of [R0, P), R0 = R // 16384 * 16384, writes the request's FP8 records into kv_stage on every rank, window by
  window when the hand-off is longer than kv_stage's window; rank 0's small regions - window rings, drafter window,
  carry - go to the slot's ranks over the host group) and core.admit(slot, handoff={"landed", "carry_r2", "fp8",
  "first_token"}, rows_from=R), which converts kv_stage [R, P) into the slot's bf16 caches on the slot's chip (the PD
  decode's admission of a device push);
- the first token is the prefill's.

The radix hook (install_radix_hook): SGLang's pool holds only prompt KV here (the generated tokens' KV is in the GK's
caches), so a finished request caches only its prompt pages (Req.owned_kv_len capped at the prompt, the path SGLang's
strip_thinking_cache takes).

Switches:
- DSV41_AGG_SHARE (default moe,engram,cbuf,attn,router,sh8,fr8,eg8 = the measured configuration; every item is
  needed for a 1M context): what the prefill takes from the GK instead of its own copy - moe (the EP64 dense routed
  experts), engram (the Engram table shards), cbuf (its gathered-context buffers inside kv_stage), attn (wq_b / wo_a /
  wo_b: the GK's FP8 codes + column scales), router (the GK's bf16 router) - and which of its own weights it holds as
  FP8 codes + power-of-two column scales: sh8 (shared expert), fr8 (wq_a / wkv), eg8 (the Engram projection). A
  subset is a fallback for a smaller DSV41_CTX (moe,engram,cbuf alone fits 256K);
- DSV41_AGG_HO_CHECK=N (0): verify the first N hand-offs' kv_stage bytes against xfer_p3.plan on every rank (a
  mismatch raises);
- DSV41_AGG_LOG (1): one log line per hand-off (rank 0 and the slot's first rank); 0 = none.
"""
from __future__ import annotations

import logging
import os
import time

import numpy as np
import torch

from dsv41serve import worker as W

logger = logging.getLogger(__name__)

PIECE, PAGE, PAGES = 16384, 512, 32  # positions a hand-off program call stages; pool page; pages a piece
REGIONS = ("cmp1", "cmp2_0", "cmp2_1", "cmp2_2", "idx1", "idx2_0", "idx2_1", "idx2_2")
DIV = {"cmp1": 8, "cmp2_0": 8, "cmp2_1": 8, "cmp2_2": 8, "idx1": 32, "idx2_0": 32, "idx2_1": 32, "idx2_2": 32}
CORE = {"cmp1": 0, "idx1": 0, "idx2_0": 0, "idx2_1": 0, "idx2_2": 0, "cmp2_0": 1, "cmp2_1": 1, "cmp2_2": 1}
SHARE_DEFAULT = "moe,engram,cbuf,attn,router,sh8,fr8,eg8"  # the measured configuration (README, aggregated)
SHARE = frozenset(x.strip() for x in os.environ.get("DSV41_AGG_SHARE", SHARE_DEFAULT).split(",") if x.strip())
NWIN = 20  # encoder layers whose window ring comes from win_head


def shared_of(core) -> dict:
    """The GK core's device tensors the prefill engine uses instead of its own (PrefillEngineCP(shared=...))."""
    r = core.resident
    out = {}
    if "moe" in SHARE:
        if core.moe_sparse:
            raise ValueError("DSV41_AGG=1 shares the dense EP64 experts with the prefill: launch with "
                             "DSV41_MOE_SPARSE=0")
        f8 = torch.float8_e4m3fn
        # the decode's dense store and the prefill's weight cache hold the same values (scales byte equal, codes
        # value-equal; FP4 -0 is 0x80 in one and 0x00 in the other)
        out["layers"] = {L: {"moe_gu": r["rgu_w_all"][L].view(f8), "moe_gu_s": r["rgu_s_all"][L].view(6, 1, 4608),
                             "moe_dn": r["rd_w_all"][L].view(f8), "moe_dn_s": r["rd_s_all"][L].view(6, 1, 5120)}
                         for L in range(int(r["rgu_w_all"].shape[0]))}
    if "attn" in SHARE:  # wq_b / wo_a / wo_b: the GK's FP8 codes + column scales (prefill kernels linear8 / o_path8)
        if r["wq_b"].dtype != torch.uint8 or r["wq_b"].dim() != 5:
            raise ValueError("DSV41_AGG_SHARE=attn needs the GK's FP8 attention store (DSV41_ATTN_FP8=1)")
        for L, w in out.setdefault("layers", {}).items():
            w.update({f"{n}_q": r[n][L] for n in ("wq_b", "wo_a", "wo_b")})
            w.update({f"{n}_s": r[f"{n}_s"][L] for n in ("wq_b", "wo_a", "wo_b")})
            w["_drop"] = ("wq_b", "wo_a", "wo_b")
    if "router" in SHARE:  # cut C: the GK's bf16 router (value for value the prefill's fp32 gate_w)
        for L, w in out.setdefault("layers", {}).items():
            w["gate_w"] = r["router_w_all"][L]
            w["gate_b"] = r["router_b_all"][L].reshape(-1)
    if SHARE & {"sh8", "fr8", "eg8"}:  # the prefill's own weights as e4m3 codes + column scales (prep_hook)
        out["prep"] = prep_hook
    if "engram" in SHARE and all(f"eng_{x}{li}" in r for x in ("wt", "st") for li in (0, 1)):
        out["engram"] = {f"eng_{x}{li}": r[f"eng_{x}{li}"] for x in ("wt", "st") for li in (0, 1)}
    if "cbuf" in SHARE and "kv_stage" in r:
        from dsv41gk.kvstage import agg_window, stage_layout

        # cut A (kvstage.agg_window, as the loader sized kv_stage; the core's compile() sets core.stage_win later):
        # kv_stage sized to the prefill's buffers, packed; else the decode's full layout
        out["kv_stage"] = r["kv_stage"]
        out["kv_stage_layout"] = "packed" if agg_window(core.cap) else stage_layout(core.cap)
    return out


SH8_STATS = {}


def _fp8_cols(w: torch.Tensor):
    """bf16 [K, N] -> (e4m3 codes uint8 [K, N], power-of-two scales fp32 [1, N]) as dsv41gk.store_attn_fp8.convert
    (IEEE e4m3, max 240; values below a column's subnormal floor flush to 0)."""
    import ml_dtypes

    K, N = w.shape
    q = np.empty((K, N), np.uint8)
    s = np.empty(N, np.float32)
    st = SH8_STATS.setdefault("n", [0, 0, 0])
    for c0 in range(0, N, 2048):  # column blocks (each column's scale is its own): bounded host memory a rank
        a = w[:, c0:c0 + 2048].float().numpy()
        amax = np.abs(a).max(0)
        sc = np.exp2(np.ceil(np.log2(np.maximum(amax, 1e-30) / 240.0))).astype(np.float32)
        sc[amax == 0] = 1.0
        qc = (a / sc[None, :]).astype(ml_dtypes.float8_e4m3)
        back = qc.astype(np.float32) * sc[None, :]
        st[0] += a.size
        st[1] += int((back == a).sum())
        st[2] += int(((back == 0) & (a != 0)).sum())
        q[:, c0:c0 + 2048] = qc.view(np.uint8)
        s[c0:c0 + 2048] = sc
    return torch.from_numpy(q), torch.from_numpy(s.reshape(1, -1))


def prep_hook(L: int, W: dict) -> dict:
    """dsv41pf.engine.PREP_HOOK: the layer's own bf16 weights -> e4m3 codes + power-of-two column scales on the
    device (half the bytes), per DSV41_AGG_SHARE: sh8 (cut B) sh_w1 / sh_w3 / sh_w2 -> sh_w*_q / _s
    (shared_mlp_fp8_kernel); fr8 wq_a / wkv -> *_q [K, N] / *_s [1, N] (attn_front_fp8_kernel); eg8 eg_wkv ->
    eg_wkv_q [2, 128, K / 128, N / 2] k-major / eg_wkv_s [2, N / 2] (linear_fp8_kernel, the GK's attn_fp8 layout)."""
    W = dict(W)
    names = (("sh_w1", "sh_w3", "sh_w2") if "sh8" in SHARE else ()) + (("wq_a", "wkv") if "fr8" in SHARE else ())
    for n in names:
        if n in W:
            W[n + "_q"], W[n + "_s"] = _fp8_cols(W.pop(n))
    if "eg8" in SHARE and "eg_wkv" in W:
        q, sc = _fp8_cols(W.pop("eg_wkv"))  # [K, N] codes, [1, N] scales
        K, N = q.shape
        if K % 128 or N % 1024:
            raise ValueError(f"DSV41_AGG eg8: eg_wkv [{K}, {N}] does not tile as [2, 128, K / 128, N / 2]")
        W["eg_wkv_q"] = q.reshape(K // 128, 128, 2, N // 2).permute(2, 1, 0, 3).contiguous()
        W["eg_wkv_s"] = sc.reshape(2, N // 2).contiguous()
    return W


def build_prefill(core, rank: int):
    from dsv41serve.prefill_host_cp import PrefillHostCP

    sh = shared_of(core)
    pf = PrefillHostCP(rank, shared=sh)
    if rank == 0:
        logger.info("DSv41 agg: prefill engine on the GK's tensors (%s); %s; own weights as FP8 (%s): %s values, "
                    "exact %s, flushed to 0 %s", ",".join(sorted(k for k in sh if k != "kv_stage_layout")),
                    pf.eng.base.hbm(), ",".join(sorted(SHARE & {"sh8", "fr8", "eg8"})), *SH8_STATS.get("n", [0, 0, 0]))
    return pf


def install_radix_hook() -> None:
    """A finished (or released) request keeps only its prompt in the radix tree: the pool pages of its generated
    tokens were never written (their KV is in the GK slot caches). Req.owned_kv_len capped at the prompt length; the
    rest falls into release_kv_cache's over-allocated range and is freed (SGLang's strip_thinking_cache path)."""
    from sglang.srt.managers.schedule_batch import Req

    if getattr(Req.owned_kv_len, "_dsv41_agg", False):
        return
    orig = Req.owned_kv_len

    def owned_kv_len(self):
        return min(orig(self), len(self.origin_input_ids))

    owned_kv_len._dsv41_agg = True
    Req.owned_kv_len = owned_kv_len


class HandOff:
    """The local hand-off of one finished prefill (every rank makes the same calls)."""

    def __init__(self, core, pf):
        from dsv41gk.kvstage import stage_layout
        from dsv41cp import layout as L

        self.core, self.pf, self.eng = core, pf, pf.eng
        self.rank = pf.rank
        self.kv = core.resident["kv_stage"]
        from dsv41gk.kvstage import agg_window

        sw = agg_window(core.cap)  # cut A: kv_stage holds a window of win positions; the core converts with the same
        if sw != getattr(core, "stage_win", None):
            raise RuntimeError(f"DSV41_AGG: the hand-off's kv_stage window {sw} differs from the core's "
                               f"{getattr(core, 'stage_win', None)} (core.compile() first)")
        self.windowed = sw is not None  # items window-relative (w0 = the window's first position), else absolute
        self.win = sw[0] if sw else core.cap
        self.lay = stage_layout(self.win)
        if core.cap % PIECE:
            raise ValueError(f"DSV41_AGG: DSV41_CTX {core.cap} is not a multiple of {PIECE}")
        st = self.eng.stores
        self.np = int(self.eng.pages)
        self.srcs = [st[n] for n in REGIONS]
        regs, col = [], 0
        for n, t in zip(REGIONS, self.srcs):
            w = t.numel() // self.np
            if t.dtype != torch.bfloat16 or w * self.np != t.numel() or 2 * w != self.lay[n][1]:
                raise RuntimeError(f"DSV41_AGG hand-off: store {n} {tuple(t.shape)} {t.dtype} does not hold one "
                                   f"{self.lay[n][1]}-byte kv_stage item a page (DSV41CP_KV8=ci records needed)")
            regs.append((col, w, n.startswith("idx"), CORE[n]))
            col += w
        self.regions = tuple(regs)
        self.world = (tuple(range(L.WORLD)),)
        dev = self.kv.device
        self.pages_d = torch.zeros(PAGES, dtype=torch.int64, device=dev)
        self.offs_d = torch.zeros(1, len(REGIONS), dtype=torch.int32, device=dev)
        self.fn = None
        self.n = 0
        self.check = int(os.environ.get("DSV41_AGG_HO_CHECK", "0") or 0)
        self.stats = {"handoffs": 0, "pieces": 0, "s": 0.0, "small_s": 0.0}

    def _build(self):
        from torch_neuronx.nki_hop import wrap_nki

        from dsv41serve.agg_kernel import agg_handoff_kernel

        k = wrap_nki(agg_handoff_kernel, alias_outputs_in_place=True)[2]
        NP, regions, world = self.np, self.regions, self.world

        def prog(c1, c20, c21, c22, i1, i20, i21, i22, pages, offs, kv):
            loc = torch.cat([s.reshape(NP, -1).index_select(0, pages) for s in (c1, c20, c21, c22, i1, i20, i21, i22)],
                            1)
            return k(loc.contiguous(), offs, kv, world_cells=world, regions=regions, tp=4, tag="aggho")

        self.fn = torch.compile(prog, backend="neuron", fullgraph=True, dynamic=False)

    def offsets(self, S: int, w0: int = 0) -> list:
        return [(self.lay[n][0] + ((S - w0) // DIV[n]) * self.lay[n][1]) // 64 for n in REGIONS]

    def _piece(self, bt: np.ndarray, S: int, w0: int = 0) -> None:
        k0 = S // PAGE
        pg = np.zeros(PAGES, np.int64)  # pages past the request's: SGLang's padding page 0 (rows >= P, unread)
        seg = bt[k0:k0 + PAGES]
        pg[:len(seg)] = seg
        self.pages_d.copy_(torch.from_numpy(pg))
        self.offs_d.copy_(torch.tensor([self.offsets(S, w0)], dtype=torch.int32))
        self.fn(*self.srcs, self.pages_d, self.offs_d, self.kv)

    def warm(self) -> None:
        """Compile + load the program (all ranks) with piece 0 of page 0 (kv_stage holds nothing yet)."""
        t0 = time.time()
        self._build()
        self._piece(np.zeros(PAGES, np.int64), 0)
        torch.neuron.synchronize()
        if self.rank == 0:
            logger.info("DSv41 agg: hand-off program compiled and loaded in %.0fs", time.time() - t0)

    def windows(self, P: int, R: int) -> list:
        """[(w0, w1)]: the staged windows of [R0, P), R0 = R // PIECE * PIECE (one unless cut A's window is shorter
        than the hand-off)."""
        R0 = R // PIECE * PIECE
        return [(w0, min(P, w0 + self.win)) for w0 in range(R0, P, self.win)]

    def stage(self, P: int, R: int, bt, w0: int | None = None) -> int:
        """kv_stage <- the records of [w0, P) (w0 default R0 = R // PIECE * PIECE; [w0, P) inside one window) on every
        rank; returns the pieces."""
        if self.fn is None:
            self._build()
        bt = np.asarray(bt, np.int64)
        R0 = R // PIECE * PIECE if w0 is None else w0
        if P - R0 > self.win:
            raise ValueError(f"DSv41 agg: hand-off [{R0}, {P}) longer than the {self.win}-position kv_stage window")
        n = -(-(P - R0) // PIECE)
        torch.neuron.synchronize()  # the piece inputs (one buffer pair) are rewritten below
        for i in range(n):
            self._piece(bt, R0 + i * PIECE, R0 if self.windowed else 0)
            if i + 1 < n:
                torch.neuron.synchronize()
        return n

    def small(self, rid, P: int, slot: int):
        """Rank 0's small regions of ``rid`` -> carry_r2 [3, 1, 1024] on every rank (host); the window rings (win_head
        L0..19, win_tail L20..39) and the drafter window written into the slot ranks' win_cache / dwin_cache. A region
        [layers, W, 512] holds positions max(0, P - W) + i, i < min(P, W) (xfer_p3.descs' row runs, the same bytes)."""
        import torch.distributed as dist

        names = ("win_head", "win_tail", "dspark_win")
        hdr = torch.zeros(4, dtype=torch.int64)
        sm = None
        if self.rank == 0:
            sm = self.eng.small_regions(rid)
            ok = sm is not None and all(k in sm for k in names + ("carry_r2",)) and \
                tuple(sm["win_head"].shape[::2]) == (NWIN, 512) and tuple(sm["win_tail"].shape[::2]) == (40 - NWIN, 512)
            if not ok:
                logger.error("DSv41 agg: small regions of %s: %s (needs DSV41CP_WINHEAD=1)", rid,
                             None if sm is None else {k: tuple(v.shape) for k, v in sm.items()})
            else:
                hdr[:] = torch.tensor([1] + [int(sm[k].shape[1]) for k in names])
        g = self.pf.group
        dist.broadcast(hdr, src=0, group=g)
        if not int(hdr[0]):
            raise RuntimeError(f"DSv41 agg: rank 0 has no small regions for {rid}")
        Ws = [int(x) for x in hdr[1:]]
        lay = [(NWIN, Ws[0]), (40 - NWIN, Ws[1]), (3, Ws[2])]
        nbs = [n * w * 512 * 2 for n, w in lay]
        buf = torch.zeros(sum(nbs) + 3 * 1024 * 4, dtype=torch.uint8)
        if self.rank == 0:
            buf.copy_(torch.cat([sm[k].to(torch.bfloat16).cpu().contiguous().view(torch.uint8).reshape(-1) for k in names]
                                + [sm["carry_r2"].float().cpu().contiguous().view(torch.uint8).reshape(-1)]))
        dist.broadcast(buf, src=0, group=g)
        carry = buf[sum(nbs):].view(torch.float32).reshape(3, 1, 1024).clone()
        if self.core.slot_id == slot:
            r = self.core.resident
            ring = torch.zeros(tuple(r["win_cache"].shape), dtype=torch.bfloat16)
            dring = torch.zeros(tuple(r["dwin_cache"].shape), dtype=torch.bfloat16) if "dwin_cache" in r else None
            o = 0
            for k, (n, w), nb, l0 in zip(names, lay, nbs, (0, NWIN, 0)):
                t = buf[o:o + nb].view(torch.bfloat16).reshape(n, w, 512)
                o += nb
                m = min(P, w)
                pos = torch.arange(max(0, P - w), max(0, P - w) + m)
                if k == "dspark_win":
                    if dring is not None:
                        dring[:, pos % 128] = t[:, :m]
                else:
                    ring[l0:l0 + n, pos % 136] = t[:, :m]
            r["win_cache"].copy_(ring)
            if dring is not None:
                r["dwin_cache"].copy_(dring)
        return carry

    def verify(self, P: int, R: int, bt) -> None:
        """DSV41_AGG_HO_CHECK: this rank's own P3 items of [R, P) (xfer_p3.plan) must sit in its kv_stage byte for
        byte (every rank holds every rank's items after the all-gather), and kv_stage [R, P) must be the same on
        every rank. All ranks agree on the result (all-reduce); a mismatch raises."""
        import hashlib

        import torch.distributed as dist

        from dsv41serve import xfer_p3 as X3

        w0 = self.windows(P, R)[-1][0]  # the last staged window (the only one unless cut A split the hand-off)
        if w0 > R // PIECE * PIECE:  # several windows: kv_stage holds the last one, [w0, P) is what can be checked
            if self.rank == 0:
                logger.info("DSV41_AGG_HO_CHECK P %d R %d: %d windows, checking the last [%d, %d)", P, R,
                            len(self.windows(P, R)), w0, P)
            R = w0
        pl = X3.plan(self.rank, np.asarray(bt, np.int64), P, R, self.core.cap, fp8=X3.FP8 | X3.STAGED)
        kv = None
        bad, items, digest = 0, 0, hashlib.md5()
        for n, s in zip(REGIONS, self.srcs):
            src, dst = pl[n]
            off, ib, _ = self.lay[n]
            b0 = w0 // DIV[n]  # window-relative items (0 without cut A: w0 = R0 is then the first of one window)
            b0 = b0 if self.windowed else 0
            lo = R // DIV[n] - b0
            hi = -(-P // DIV[n]) - b0
            if kv is None:
                kv = self.kv.cpu().numpy()
            reg = kv[off + lo * ib: off + hi * ib]
            digest.update(reg.tobytes())
            if len(src):
                st = s.cpu().view(torch.uint8).reshape(self.np, ib).numpy()
                got = kv[off:off + ib * self.lay[n][2]].reshape(-1, ib)[np.asarray(dst) - b0]
                bad += int((got != st[src]).any(1).sum())
                items += len(src)
        h = int.from_bytes(digest.digest()[:7], "little")
        t = torch.tensor([bad, h, -h, items], dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.pf.group)
        same = int(t[1]) == -int(t[2])
        if self.rank == 0:
            logger.info("DSV41_AGG_HO_CHECK P %d R %d: item mismatches (max over ranks) %d of %d items a rank; kv_stage "
                        "[R, P) identical on all ranks: %s", P, R, int(t[0]), int(t[3]), same)
        if int(t[0]) or not same:
            raise RuntimeError(f"DSv41 agg: hand-off check failed (P {P}, R {R}: {int(t[0])} items differ, ranks "
                               f"identical {same})")


class AggEngine(W.Engine):
    """worker.Engine over the GK with the prefill engine in front (module docstring)."""

    def __init__(self, core, rank: int, pf):
        super().__init__(core, rank, role="agg")
        self.pf, self.group = pf, pf.group
        self.plans = {}  # str(rid) -> (slot, rows_from): requests in prefill, their GK slot
        self._done = []
        pf.on_final = lambda c, tok: self._done.append((c, tok))
        self.ho = HandOff(core, pf)
        self.ho.warm()
        self.log_ho = os.environ.get("DSV41_AGG_LOG", "1") == "1"

    def _plan(self, req):
        rid = str(req.rid)
        P = len(req.origin_input_ids)
        if P + 8 + W.MARGIN >= self.core.ctx:
            W.finish_failed(req, f"a prompt of {P} tokens does not fit a GK slot of {self.core.ctx} positions", 400,
                            "BadRequestError")
            return
        ids = np.asarray(req.origin_input_ids, dtype=np.int32)
        taken = {s for s, _ in self.plans.values()}
        slot, match = self.choose_slot(ids, avoid=taken)
        if slot is None or slot in taken or slot in self.reqs:
            raise RuntimeError(f"DSv41 agg: no free GK slot for {rid} (decoding {sorted(self.reqs)}, planned "
                               f"{sorted(taken)}); the server runs at most {self.nslots} requests")
        R = (min(match, P - 1) // PAGE * PAGE) if match >= W.MIN_REUSE else 0
        self.plans[rid] = (slot, R)
        self.pf.rows_from[rid] = R

    def extend(self, batch, host_load_failed: bool = False) -> list:
        self.sweep()
        present = {str(r.rid) for r in batch.reqs}
        for rid in [r for r in self.plans if r not in present]:  # aborted between chunks
            self.plans.pop(rid, None)
        for req in batch.reqs:
            if req.finished() or str(req.rid) in self.plans:
                continue
            if req.rid in self.slot_of:  # a retracted request comes back as a new extend
                self.release(self.slot_of[req.rid], why="retracted")
            self._plan(req)
        self._done = []
        first = self.pf.extend(batch, host_load_failed=host_load_failed)
        done, self._done = self._done, []
        for c, tok in done:
            self._admit(c, tok)
        if done:
            self._barrier()
        return first

    def _admit(self, c, tok: int) -> None:
        req, rid, P, R, bt = c["req"], c["rid"], c["P"], c["R"], c["bt"]
        slot = self.plans.pop(rid)[0]
        self.core.finish_drafts()  # DSV41_LATE_DRAFTS: no slot's caches change with drafts pending
        t0 = time.time()
        wins, n = self.ho.windows(P, R), 0
        for w0, w1 in wins[:-1]:  # cut A: a hand-off longer than the kv_stage window, staged + converted in windows
            n += self.ho.stage(w1, R, bt, w0)
            self.core.convert_window(slot, max(R & ~1, w0), w1, w0)
        n += self.ho.stage(P, R, bt, wins[-1][0])
        if hasattr(self.core, "stage_w0"):
            self.core.stage_w0 = wins[-1][0] if self.ho.windowed else 0
        t1 = time.time()
        carry = self.ho.small(rid, P, slot)
        t2 = time.time()
        if self.ho.check > self.ho.n:
            self.ho.verify(P, R, bt)
        self.ho.n += 1
        ids = [int(x) for x in req.origin_input_ids]
        self.core.admit(slot, ids, {"landed": True, "carry_r2": carry, "fp8": True, "first_token": int(tok)},
                        rows_from=R, **self._sampling(req))
        self.pf.eng.release(rid)
        self.reqs[slot], self.slot_of[req.rid] = req, slot
        self.seq[slot] = ids + [int(tok)]
        self.queue[slot] = []
        st = self.ho.stats
        st["handoffs"] += 1
        st["pieces"] += n
        st["s"] += t1 - t0
        st["small_s"] += t2 - t1
        self.pd_stats["admits"] += 1
        self.pd_stats["reused_rows"] += R
        self.pd_stats["rows"] += P
        if self.log_ho and (self.rank == 0 or self.rank == self.core.slot_id * 4) and (self.rank == 0 or slot == self.core.slot_id):
            logger.info("DSv41 agg (rank %d): %s -> slot %d P %d rows_from %d first %d: hand-off %d piece(s) %.1f ms, "
                        "small %.1f ms, admit %.1f ms %s; totals %s %s", self.rank, rid, slot, P, R, tok, n,
                        (t1 - t0) * 1e3, (t2 - t1) * 1e3, (time.time() - t2) * 1e3,
                        getattr(self.core, "admit_timing", "") if slot == self.core.slot_id else "", st, self.pd_stats)

    def release_rid(self, rid, natural_stop=None) -> None:
        self.plans.pop(str(rid), None)
        super().release_rid(rid, natural_stop=natural_stop)
