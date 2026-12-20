"""moe_sparse_unit.py: the touched-only routed-expert kernel (hy4kern/moe_sparse.py) and today's dense routed
experts (hy4kern/expert_mlp.py) on ONE logical core (LNC2: both programs), no collectives, no GK. Adapted from the
DSv4.1 unit test (tools/dsv41/tests/moe_sparse_unit.py of the branch dsv41-trn2-pd-decode-v2).

usage (decode node environment; NEURON_RT_VISIBLE_CORES = the logical core to use):
  python moe_sparse_unit.py <job> ...                              env UNIT_RANK (0), UNIT_REPS (3), UNIT_CALLS (20)
    unit:<store layer>:<size>[:<live slots>[:<expert pool>]]   correctness of one sparse layer: the device's offset
          tiles and touched / trip counts against the host rule, this rank's partial [128, 6144] against a numpy
          reference from the TS store's own bytes (the kernel) and from the CHECKPOINT (the kernel + the store's
          requantization); a pool above <size> exercises the overflow region
    ts:<size>:<layers>[:<live slots>[:<pool>]]                 timing: <layers> chained sparse layers (store layers 0 ..)
    dense:<layers>                                             timing: <layers> chained dense layers (today's path)
  Timing = best (UNIT_STAT=median: the median) of UNIT_REPS repetitions of UNIT_CALLS calls; the per-layer cost is the
  slope between two layer counts.
  UNIT_NOREGION=1 (timing only): no overflow region; UNIT_PROF=<dir>: a device profile session of 3 calls of each ts job.
  UNIT_SYNTH=1: random weights instead of the stores (timing / simulator); UNIT_SIM=1: nki.simulate on the CPU
  (dev box; implies UNIT_SYNTH; sparse jobs only); UNIT_TRACE=1: host-only trace of the job's kernel, nothing runs. Stores: HY4_GK_STORE_TS (TS store), HY4_GK_STORE (row-FP8 store), HY4_GK_CHECKPOINT.
Exit code 1 when a check fails."""
import hashlib
import os
import sys
import time
import types

ARGV = sys.argv[1:]
sys.argv = sys.argv[:1]
SIM = os.environ.get("UNIT_SIM") == "1"
TRACE = os.environ.get("UNIT_TRACE") == "1"
SYNTH = SIM or TRACE or os.environ.get("UNIT_SYNTH") == "1"
import ml_dtypes  # noqa: E402
import numpy as np  # noqa: E402
import nki  # noqa: E402
import nki.isa as nisa  # noqa: E402
import nki.language as nl  # noqa: E402

from hy4kern import moe_sparse as MS  # noqa: E402

if os.environ.get("UNIT_MS"):  # timing jobs with another form of the kernel file (a path): A/B on one core
    import importlib.util

    _spec = importlib.util.spec_from_file_location("moe_sparse_alt", os.environ["UNIT_MS"])
    MS = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(MS)

H, E, T, P, HH, SW, GS, DS, DU = MS.H, MS.E, MS.T, MS.P, MS.HH, MS.SW, MS.GS, MS.DS, MS.DU
W = HH + 4 + E
RANK = int(os.environ.get("UNIT_RANK", "0"))
E4 = ml_dtypes.float8_e4m3
BF16 = ml_dtypes.bfloat16
LIMIT = 10.0
JOB = None
GU_ROWS_L, DN_ROWS_L = E * 2 * P, E * 2 * SW


def _own_lane(packed_ep):
    """This program's dispatched FP8 rows and row scales, as moe.py prepares them."""
    from hy4kern import moe as M

    hidden = M._load_program0_hidden_shard_lnc2(gathered=packed_ep.view(nl.float8_e4m3)[0:T, 0:H], pipe_id=2)
    stand = M._fp8_dispatch_act_lnc2(hidden, packed_ep, H, T, nl.bfloat16)
    return stand


def _own_lane_plain(packed_ep):
    """The same tiles without the kernel library (simulator runs): xq [P, 24, T] FP8, s [T, 1]."""
    prg = nl.program_id(0)
    K = HH // P
    hid = nl.ndarray((P, T, K), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    nisa.dma_copy(dst=hid, src=packed_ep.view(nl.float8_e4m3).ap(pattern=[[K, P], [2 * W, T], [1, K]], offset=prg * HH))
    xq = nl.ndarray((P, K, T), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    nisa.tensor_copy(dst=xq, src=hid.permute((0, 2, 1)))
    s = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=s, src=packed_ep.view(nl.float32)[0:T, H // 4 + prg:H // 4 + prg + 1])
    return xq, s


def k_sparse(packed_ep, tgu, tdn, tsc, ctab, live):
    if not SIM:
        from hy4kern.nk import reset_trace_names

        reset_trace_names()
    L0, K, N, dbg_on = JOB
    prg = nl.program_id(0)
    KT = K + K // DS
    c = MS.begin(ctab, live)
    touched = nl.ndarray((N, 4), dtype=nl.float32, buffer=nl.shared_hbm, name="o_touched")
    out = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="o_rows")
    acc = nl.ndarray((T, HH), dtype=nl.bfloat16, buffer=nl.sbuf)
    sel = None
    for n in range(N):
        L = L0 + n
        ranked = MS.select_rank(K, packed_ep[0:T, HH + 4:W], c, touched[n:n + 1, 0:4])
        if SIM:
            xq, s_col = _own_lane_plain(packed_ep)
        else:
            from hy4kern import moe as M

            stand = _own_lane(packed_ep)
            _, xq, s_col = M._w8a8_mod._cache[id(stand)]
            M._w8a8_mod.REQUIRED.discard(id(stand))
        peer = MS.peer_lane(packed_ep, H, T)
        sel = MS.select_tiles(K, ranked, c, (L % MS.LSPLIT) * GU_ROWS_L, (L % MS.LSPLIT_DN) * DN_ROWS_L)
        if os.environ.get("UNIT_NOREGION") == "1":  # timing only: the layer without its overflow region
            sel["ovf"] = None
        rows = MS.routed_rows(K, xq, s_col, peer, tgu.view(MS.F8), tdn.view(MS.F8), tsc, L, sel, LIMIT)
        if n == 0:
            nisa.tensor_copy(dst=acc, src=rows)
        else:
            nisa.tensor_tensor(dst=acc, data1=acc, data2=rows, op=nl.add)
    nisa.dma_copy(dst=out[0:T, prg * HH:(prg + 1) * HH], src=acc)
    res = [out, touched]
    if dbg_on:
        dbg = nl.ndarray((P, 2 * KT), dtype=nl.uint32, buffer=nl.shared_hbm, name="o_dbg")
        nisa.dma_copy(dst=dbg[0:P, prg * KT:prg * KT + K], src=sel["gu"])
        nisa.dma_copy(dst=dbg[0:P, prg * KT + K:prg * KT + KT], src=sel["dn"])
        res.append(dbg)
    for t in res:
        nisa.core_barrier(data=t, cores=(0, 1))
    return tuple(res)


def k_dense(packed_ep, gu, gus, dn, dns, expert_index, rank_id):
    from hy4kern import moe as M
    from hy4kern.nk import reset_trace_names

    reset_trace_names()
    (N,) = JOB
    prg = nl.program_id(0)
    out = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="o_rows")
    acc = nl.ndarray((T, HH), dtype=nl.bfloat16, buffer=nl.sbuf)
    for n in range(N):
        g8 = gu.view(nl.float8_e4m3)[n]
        pf = M._prefetch_first_expert(g8, H, M._PREFETCH_CHUNKS)
        aff = M._replicate_program0_columns_lnc2(src=packed_ep, column=HH + 4, columns=E, name="aff_ep", pipe_id=0)
        stand = _own_lane(packed_ep)
        M._gate_up_proj.arm_prefetch(pf)
        rows = M._row_moe_tkg_lnc2(
            hidden_sb=stand, expert_gate_up_weights=g8, expert_gate_up_weights_scale=gus[n],
            expert_down_weights=dn.view(nl.float8_e4m3)[n], expert_down_weights_scale=dns[n], expert_affinities=aff,
            expert_index=expert_index, rank_id=rank_id, mask_unselected_experts=False, down_column_tiling=True,
            output_in_sbuf=True, swiglu_limit=LIMIT)
        if n == 0:
            nisa.tensor_copy(dst=acc, src=rows)
        else:
            nisa.tensor_tensor(dst=acc, data1=acc, data2=rows, op=nl.add)
    nisa.dma_copy(dst=out[0:T, prg * HH:(prg + 1) * HH], src=acc)
    nisa.core_barrier(data=out, cores=(0, 1))
    return out


def inputs(nslot, pool, seed):
    """Synthetic dispatched rows: (packed [T, W] bf16 words, x [T, H] dequantized, aff [T, E], live [T])."""
    rng = np.random.default_rng(seed)
    rows = rng.standard_normal((T, H)).astype(np.float32)
    sc = np.maximum(np.abs(rows.reshape(T, 2, HH)).max(-1), 1e-12) / 240.0  # [T, 2] lane scales
    codes = (rows.reshape(T, 2, HH) / sc[:, :, None]).astype(E4)
    x = (codes.astype(np.float32) * sc[:, :, None]).reshape(T, H)
    live = np.zeros(T, bool)
    for s in range(nslot):
        live[8 * s:8 * s + 7] = True
    aff = np.zeros((T, E), np.float32)
    pl = rng.choice(E, pool, replace=False)
    for t in range(T):
        ee = rng.choice(pl if live[t] else E, 8, replace=False)
        w = rng.random(8) + 0.05
        aff[t, ee] = 2.827 * w / w.sum()
    aff = aff.astype(BF16)
    pk = np.zeros((T, W), np.uint16)
    pk[:, :HH] = codes.reshape(T, H).view(np.uint8).view(np.uint16)
    pk[:, HH:HH + 4] = sc.astype(np.float32).view(np.uint16)
    pk[:, HH + 4:] = aff.view(np.uint16)
    return pk.view(BF16), x, aff.astype(np.float32), live


def synth_store(nl_gu, nl_dn, seed=7):
    rng = np.random.default_rng(seed)

    def codes(shape):
        v = np.clip(rng.standard_normal(shape, dtype=np.float32) * 40.0, -240, 240)
        return v.astype(E4).view(np.uint8)

    tsc = np.ones((MS.NL, 4), np.float32)
    tsc[:, 0:3] = 6.0e-4
    return {"tgu": codes((nl_gu * GU_ROWS_L, MS.PB)), "tdn": codes((nl_dn * DN_ROWS_L, HH)), "tsc": tsc}


def store_slices(st, L, e):
    """This rank's (gate, up [32, H], down [H, 32]) fp64 of expert e from the store bytes (gate/up tensor and down
    tensor of the layer; local layer indices)."""
    lg, ld = L % MS.LSPLIT, L % MS.LSPLIT_DN
    g, u, d = np.zeros((SW, H)), np.zeros((SW, H)), np.zeros((H, SW))
    for prg in range(2):
        r0 = ((lg * E + e) * 2 + prg) * P
        cell = np.asarray(st["tgu"][r0:r0 + P]).view(E4).astype(np.float64).reshape(P, MS.KC, MS.RS)
        g[:, prg * HH:(prg + 1) * HH] = cell[:, :, 0:SW].transpose(2, 0, 1).reshape(SW, HH)
        u[:, prg * HH:(prg + 1) * HH] = cell[:, :, SW:2 * SW].transpose(2, 0, 1).reshape(SW, HH)
        q0 = ((ld * E + e) * 2 + prg) * SW
        d[prg * HH:(prg + 1) * HH] = np.asarray(st["tdn"][q0:q0 + SW]).view(E4).astype(np.float64).T
    return g * float(st["tsc"][L, 0]), u * float(st["tsc"][L, 1]), d * float(st["tsc"][L, 2])


def _mlp(x, a, g, u, d):
    gg = np.minimum(x @ g.T, LIMIT)
    uu = np.clip(x @ u.T, -LIMIT, LIMIT)
    return (gg / (1.0 + np.exp(-gg)) * uu * a[:, None]) @ d.T


def _ckpt_expert(job):
    import torch

    from hy4store import store_moe_ts as ST

    L, e, x, a = job
    torch.set_num_threads(2)
    ck = ST._Ckpt(os.environ.get("HY4_GK_CHECKPOINT", "/mnt/nvme/models/Hy4-FP8-text"))
    sl = slice(RANK * SW, (RANK + 1) * SW)
    w = [ST.dequant(*ck.expert(L, e, pj)).numpy().astype(np.float64) for pj in ST.PROJ]
    return _mlp(x, a, w[0][sl], w[1][sl], w[2][:, sl])


def cm(w):
    return np.ascontiguousarray(w.reshape(-1).reshape(w.shape[1], w.shape[0]).T)


def check_tiles(dbg, ids, L, K):
    """The device's offset tiles against the host rule (column-major flattening of each gather's tile)."""
    KT = K + K // DS
    q = np.arange(P)
    ok = True
    lg, ld = L % MS.LSPLIT, L % MS.LSPLIT_DN
    for prg in range(2):
        want = (2 * (ids[None, :] + lg * E) + prg) * P + q[:, None]
        g = np.concatenate([cm(want[:, j:j + GS]) for j in range(0, K, GS)], axis=1)
        ok &= np.array_equal(dbg[:, prg * KT:prg * KT + K], g.astype(np.uint32))
        slot = ids.reshape(K // DS, DS)
        wd = (2 * (slot[:, np.minimum(q // SW, DS - 1)].T + ld * E) + prg) * SW + (q % SW)[:, None]
        d = np.concatenate([cm(wd[:, c:c + DU]) for c in range(0, K // DS, DU)], axis=1)
        ok &= np.array_equal(dbg[:, prg * KT + K:prg * KT + KT], d.astype(np.uint32))
    return bool(ok)


class _Traced(Exception):
    pass


class Runner:
    """Compile and call one kernel on the device (torch-neuronx) or in the NKI simulator."""

    def __init__(self, fn, name):
        self.name = name
        if SIM:
            self.fn = nki.simulate(nki.jit(types.FunctionType(fn.__code__, globals(), name)))
            return
        if TRACE:  # host-only trace (no device, no compile): catches trace-time errors
            from nki.compiler import driver as drv
            from nki.framework.compiled import StandaloneKernel

            def _stop(*a, **k):
                raise _Traced()

            if os.environ.get("UNIT_COMPILE") != "1":  # UNIT_COMPILE=1: also run neuronx-cc (still nothing executes)
                drv.compile_mlir_to_bir = _stop
            kern = nki.jit(types.FunctionType(fn.__code__, globals(), name))
            self.fn = kern._to_subclass(StandaloneKernel, artifacts_dir=os.environ.get("UNIT_TRACE_DIR", "/tmp/unit_trace"),
                                        _executor=_stop)
            return
        import torch

        from sglang_neuron.backend.stack import wrap_nki

        kern = wrap_nki(types.FunctionType(fn.__code__, globals(), name))[2]
        self.fn = torch.compile(lambda *a: kern(*a), backend="neuron", fullgraph=True, dynamic=False)

    def dev(self, a):
        if SIM or TRACE:
            return np.ascontiguousarray(a)
        import torch

        a = np.ascontiguousarray(a)
        t = torch.from_numpy(a.view(np.uint16)).view(torch.bfloat16) if a.dtype == BF16 else torch.from_numpy(a)
        return t.to("neuron")

    def __call__(self, *args):
        o = self.fn(*args)
        o = o if isinstance(o, (tuple, list)) else (o,)
        if SIM:
            return [np.asarray(v) for v in o]
        import torch
        import torch_neuronx

        torch_neuronx.synchronize()
        return [v.cpu().float().numpy() if v.dtype == torch.bfloat16 else v.cpu().numpy() for v in o]

    def bench(self, *args):
        import torch_neuronx

        reps, calls = int(os.environ.get("UNIT_REPS", "3")), int(os.environ.get("UNIT_CALLS", "20"))
        ts = []
        for _ in range(reps):
            torch_neuronx.synchronize()
            t0 = time.perf_counter()
            for _ in range(calls):
                self.fn(*args)
            torch_neuronx.synchronize()
            ts.append((time.perf_counter() - t0) / calls)
        # UNIT_STAT=median: for runs with other cores of the chip busy (the best repetition is the least loaded one)
        return (float(np.median(ts)) if os.environ.get("UNIT_STAT") == "median" else min(ts)) * 1e3


def load_ts(gu_file, dn_file):
    if SYNTH:
        n = int(os.environ.get("UNIT_SYNTH_LAYERS", "2"))
        return synth_store(n, n)
    from hy4store import store_moe_ts as ST

    st = ST.load_rank(os.environ.get("HY4_GK_STORE_TS", "/mnt/nvme/hy4pub/hy4gk/store78ts"), RANK)
    return {"tgu": st[f"tgu{gu_file}"], "tdn": st[f"tdn{dn_file}"], "tsc": st["tsc"]}


def job_sparse(kind, f, n):
    global JOB
    if kind == "unit":
        L, K, N = f[0], f[1], 1
        nslot = f[2] if len(f) > 2 else 16
        pool = f[3] if len(f) > 3 else max(8, K - 16)
    else:
        L, K, N = 0, f[0], f[1]
        nslot = f[2] if len(f) > 2 else 16
        pool = f[3] if len(f) > 3 else max(8, min(K - 16, 240))
    JOB = (L, K, N, kind == "unit")
    st = load_ts(L // MS.LSPLIT, L // MS.LSPLIT_DN)
    pk, x, aff, live = inputs(nslot, pool, 100 + n)
    run = Runner(k_sparse, f"moe_sparse_{kind}_L{L}_S{K}_N{N}")
    args = [run.dev(a) for a in (pk, st["tgu"], st["tdn"], st["tsc"], MS.const_table(),
                                 live.astype(np.float32).reshape(T, 1))]
    t0 = time.time()
    o = run(*args)
    first = time.time() - t0
    out, tq = o[0], o[1]
    key = aff[live].sum(0)
    nt = int((key > 0).sum())
    trips = max(0, -(-(nt - K) // getattr(MS, "TS", GS)))
    cnt_ok = all(tuple(int(v) for v in row) == (nt, trips, nt, trips) for row in tq)
    if kind == "ts":
        ms = run.bench(*args)
        if os.environ.get("UNIT_PROF"):  # a device profile (session) of 3 calls -> UNIT_PROF/<job name>/
            import importlib.util

            os.environ.setdefault("HY4_PROF_MODE", "session")
            sp = importlib.util.spec_from_file_location("nrt_prof", os.environ.get(
                "UNIT_NRT_PROF", "/mnt/nvme/hy4pub/hy4gk/dfly/hy4gk_dfly/nrt_prof.py"))
            prof = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(prof)
            import torch_neuronx

            out_dir = os.path.join(os.environ["UNIT_PROF"], run.name)
            os.makedirs(out_dir, exist_ok=True)
            torch_neuronx.synchronize()
            prof.begin(out_dir)
            for _ in range(3):
                run.fn(*args)
            torch_neuronx.synchronize()
            prof.stop()
            print(f"PROFILE {run.name} -> {out_dir}", flush=True)
        print(f"TS S{K} N{N} slots {nslot} touched {nt} trips {trips} counts_ok {cnt_ok}: {ms:.4f} ms a call "
              f"(first call {first:.0f} s) nan {int(np.isnan(out).sum())}", flush=True)
        return cnt_ok, ("ts", K, N, ms)
    out2 = run(*args)[0]
    rep = np.array_equal(out, out2)
    if not rep:
        dd = out != out2
        print(f"REPEAT_DIFF {int(dd.sum())} values in rows {np.flatnonzero(dd.any(1)).tolist()[:40]} (live {int(dd[live].sum())}) "
              f"cols {int(dd.any(0)[:HH].sum())}/{int(dd.any(0)[HH:].sum())} max abs {float(np.abs(out - out2).max()):.3e}", flush=True)
    ids = MS.host_slots(aff, live, K)
    tiles = check_tiles(o[2].view(np.uint32), ids, L, K)
    used = [int(e) for e in MS.host_slots(aff, live, max(K, nt)) if aff[:, e].any()]
    x64 = x.astype(np.float64)
    ref = np.zeros((T, H))
    for e in used:
        ref += _mlp(x64, aff[:, e].astype(np.float64), *store_slices(st, L, e))

    def cmp(r):
        cos = float((out * r).sum() / max(1e-30, np.linalg.norm(out) * np.linalg.norm(r)))
        lcos = float((out[live] * r[live]).sum() / max(1e-30, np.linalg.norm(out[live]) * np.linalg.norm(r[live])))
        rel = float(np.abs(out[live] - r[live]).max() / max(1e-30, np.abs(r[live]).max()))
        return cos, lcos, rel

    cos, lcos, rel = cmp(ref)
    ck = ""
    if not SYNTH and os.environ.get("UNIT_CKPT", "1") == "1":
        import multiprocessing as mp

        # (spawned, not forked: a forked child of a process that has used the device runtime / torch threads hangs)
        with mp.get_context("spawn").Pool(24) as p:
            cref = sum(p.imap(_ckpt_expert, [(L, e, x64, aff[:, e].astype(np.float64)) for e in used], chunksize=1))
        c2, l2, r2 = cmp(np.asarray(cref))
        ck = f" | vs CHECKPOINT: cos {c2:.6f} (live rows {l2:.6f}) max rel err {r2:.2e}"
    ok = tiles and cnt_ok and lcos > 0.9999 and (rep or SIM)  # (the simulator is not bitwise repeatable)
    print(f"UNIT L{L} S{K} slots {nslot} touched {nt} trips {trips} device counts {tq.tolist()} counts_ok {cnt_ok} "
          f"tiles==host rule {tiles} | vs store bytes: cos {cos:.6f} (live rows {lcos:.6f}) max rel err (live) "
          f"{rel:.2e} |ref| {np.abs(ref).max():.3f}{ck} nan {int(np.isnan(out).sum())} repeat_bitwise {rep} md5_live "
          f"{hashlib.md5(np.ascontiguousarray(out[live]).tobytes()).hexdigest()[:12]} -> {'OK' if ok else 'FAIL'}",
          flush=True)
    return ok, None


def job_dense(f, n):
    global JOB
    N = f[0]
    JOB = (N,)
    pk, x, aff, live = inputs(16, 240, 100 + n)
    if SYNTH:
        rng = np.random.default_rng(3)
        gu = np.clip(rng.standard_normal((N, 4, H, 2, 2048), dtype=np.float32) * 40, -240, 240).astype(E4).view(np.uint8)
        dn = np.clip(rng.standard_normal((N, 4, 2048, H), dtype=np.float32) * 40, -240, 240).astype(E4).view(np.uint8)
        gus, dns = np.full((N, 4, 2, 2048), 6e-4, np.float32), np.full((N, 4, H), 6e-4, np.float32)
    else:
        d = os.path.join(os.environ.get("HY4_GK_STORE", "/mnt/nvme/hy4pub/hy4gk/store78row"), f"rank{RANK:02d}")
        ld = lambda nm: np.ascontiguousarray(np.load(os.path.join(d, nm + ".npy"), mmap_mode="r")[0:N])  # noqa: E731
        gu, gus = ld("routed_gate_up_weights_all"), ld("routed_gate_up_weights_scale_all")
        dn, dns = ld("routed_down_weights_all"), ld("routed_down_weights_scale_all")
    run = Runner(k_dense, f"moe_dense_N{N}")
    args = [run.dev(a) for a in (pk, gu, gus, dn, dns, np.zeros((2, 8), np.int32), np.array([[RANK]], np.uint32))]
    t0 = time.time()
    out = run(*args)[0]
    first = time.time() - t0
    ms = run.bench(*args)
    print(f"DENSE N{N}: {ms:.4f} ms a call (first call {first:.0f} s) nan {int(np.isnan(out).sum())} "
          f"|out| {np.abs(out).max():.3f}", flush=True)
    return True, ("dense", 0, N, ms)


def main():
    fail, times = 0, []
    for n, job in enumerate(ARGV):
        kind, *f = job.split(":")
        f = [int(v) for v in f]
        try:
            ok, tm = job_dense(f, n) if kind == "dense" else job_sparse(kind, f, n)
        except _Traced:
            print(f"TRACE_OK {job}", flush=True)
            ok, tm = True, None
        except Exception as ex:  # noqa: BLE001
            import traceback

            traceback.print_exc(limit=-12)
            print(f"JOB_FAIL {job}: {str(ex)[:600]}", flush=True)
            ok, tm = False, None
        fail += not ok
        if tm:
            times.append(tm)
        if not SIM and not TRACE:
            import torch

            torch._dynamo.reset()
    by = {}
    for kind, K, N, ms in times:
        by.setdefault((kind, K), []).append((N, ms))
    for (kind, K), v in sorted(by.items()):
        v.sort()
        if len(v) >= 2:
            slope = (v[-1][1] - v[0][1]) / (v[-1][0] - v[0][0])
            print(f"SLOPE {kind} S{K}: {slope * 1e3:.1f} us a layer (N {v[0][0]} -> {v[-1][0]}: "
                  f"{v[0][1]:.4f} -> {v[-1][1]:.4f} ms)", flush=True)
    print("UNIT_DONE fail", fail, flush=True)
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
