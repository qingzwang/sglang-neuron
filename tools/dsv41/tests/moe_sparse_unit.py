"""moe_sparse_unit.py: the touched-only routed-expert kernel (dsv41gk.moe_sparse) on ONE logical core against the
checkpoint, with the real TP-sliced store of one rank (store_moe_ts) - no collectives, no GK.

usage (node environment of the decode role; NEURON_RT_VISIBLE_CORES = the core to use):
  python moe_sparse_unit.py <layer>:<size>[:<active slots>[:<expert pool>]] ...     env UNIT_RANK (default 0)
Per job: synthetic dispatched FP8 rows; live rows = rows 0..5 of the active slots, each routed to 6 experts of a pool
(pool size sets the touched count: above <size> = overflow), junk routes on the other rows. Checks: the device's
offset tiles and slot order against the host rule (moe_sparse.host_slots), the touched count, and this rank's partial
[128, 5120] against a numpy reference computed from the CHECKPOINT's FP4 weights (slice columns of the selected
experts) on the same FP8 rows: prints cosine and max relative error (not bitwise: h is rounded to bf16 before the down
projection, fp32 accumulation order). Exit code 1 when a check fails."""
import hashlib, os, sys, types
from multiprocessing import Pool
ARGV = sys.argv[1:]
sys.argv = sys.argv[:1]
import numpy as np, torch, torch_neuronx  # noqa
import ml_dtypes
import nki.isa as nisa, nki.language as nl
from sglang_neuron.backend.stack import wrap_nki
from dsv41gk import moe as M, moe_sparse as MS, store_moe as SM, store_moe_ts as ST, paths
from dsv41gk.nk import reset_trace_names

H, E, T, P, HH, SW, GS, DS, DU = MS.H, MS.E, MS.T, MS.P, MS.HH, MS.SW, MS.GS, MS.DS, MS.DU
W = HH + 4 + E
RANK = int(os.environ.get("UNIT_RANK", "0"))
E4 = ml_dtypes.float8_e4m3
JOB = None
tt = lambda a: torch.from_numpy(np.ascontiguousarray(a))


def k_unit(packed_ep, tgu, tdn, tsc, ctab, live):
    reset_trace_names()
    L, K = JOB
    prg = nl.program_id(0)
    KT = K + K // DS
    c = MS.begin(ctab, live)
    touched = nl.ndarray((1, 4), dtype=nl.float32, buffer=nl.shared_hbm, name="o_touched")
    Ll = L % MS.LSPLIT
    sel = MS.select(K, packed_ep[0:T, HH + 4:W], c, Ll * E * 2 * P, L * E * 2 * SW, touched)
    stand = M._fp8_dispatch_act_pe_lnc2(packed_ep, H, T, nl.bfloat16)
    _, xq, s_col = M._w8a8_mod._cache[id(stand)]
    M._w8a8_mod.REQUIRED.discard(id(stand))
    peer = MS.peer_lane(packed_ep, H, T)  # whole slots a physical core: the peer lane's rows
    rows = MS.routed_rows(K, xq, s_col, peer, tgu.view(MS.F8), tdn.view(MS.F8), tsc, L, sel, 10.0)
    out = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="o_rows")
    dbg = nl.ndarray((P, 2 * KT), dtype=nl.uint32, buffer=nl.shared_hbm, name="o_dbg")
    nisa.dma_copy(dst=out[0:T, prg * HH:(prg + 1) * HH], src=rows)
    nisa.dma_copy(dst=dbg[0:P, prg * KT:prg * KT + K], src=sel["gu"])
    nisa.dma_copy(dst=dbg[0:P, prg * KT + K:prg * KT + KT], src=sel["dn"])
    for t in (touched, dbg, out):
        nisa.core_barrier(data=t, cores=(0, 1))
    return out, dbg, touched


def inputs(nslot, pool, seed):
    rng = np.random.default_rng(seed)
    rows = rng.standard_normal((T, H)).astype(np.float32)
    sc = np.maximum(np.abs(rows.reshape(T, 2, HH)).max(-1), 1e-12) / 240.0          # [T, 2] lane scales
    codes = (rows.reshape(T, 2, HH) / sc[:, :, None]).astype(E4)
    x = (codes.astype(np.float32) * sc[:, :, None]).reshape(T, H)
    live = np.zeros(T, bool)
    for s in range(nslot):
        live[8 * s:8 * s + 6] = True
    aff = np.zeros((T, E), np.float32)
    pl = rng.choice(E, pool, replace=False)
    for t in range(T):
        ee = rng.choice(pl if live[t] else E, 6, replace=False)
        w = rng.random(6) + 0.05
        aff[t, ee] = 1.5 * w / w.sum()
    aff = aff.astype(ml_dtypes.bfloat16)
    pk = np.zeros((T, W), np.uint16)
    pk[:, :HH] = codes.reshape(T, H).view(np.uint8).view(np.uint16)
    pk[:, HH:HH + 4] = sc.astype(np.float32).view(np.uint16)
    pk[:, HH + 4:] = aff.view(np.uint16)
    return tt(pk).view(torch.bfloat16), x, aff.astype(np.float32), live


def _ref_expert(job):
    L, e, x, a = job
    sl = slice(RANK * SW, (RANK + 1) * SW)
    p = f"layers.{L}.ffn.experts.{e}."
    w = {wn: SM.fp4_dequant(SM.get(p + wn + ".weight"), SM.get(p + wn + ".scale")) for wn in ("w1", "w3", "w2")}
    g = np.minimum(x.astype(np.float64) @ w["w1"][sl].T.astype(np.float64), 10.0)
    u = np.clip(x.astype(np.float64) @ w["w3"][sl].T.astype(np.float64), -10.0, 10.0)
    h = g / (1.0 + np.exp(-g)) * u * a[:, None].astype(np.float64)
    return h @ w["w2"][:, sl].T.astype(np.float64)


def cm(w):
    return np.ascontiguousarray(w.reshape(-1).reshape(w.shape[1], w.shape[0]).T)


def check_tiles(dbg, ids, L, K):
    KT = K + K // DS
    q = np.arange(P)
    ok = True
    Ll = L % MS.LSPLIT
    for prg in range(2):
        want = (2 * (ids[None, :] + Ll * E) + prg) * P + q[:, None]
        g = np.concatenate([cm(want[:, j:j + GS]) for j in range(0, K, GS)], axis=1)
        ok &= np.array_equal(dbg[:, prg * KT:prg * KT + K], g.astype(np.uint32))
        slot = ids.reshape(K // DS, DS)
        wd = (2 * (slot[:, np.minimum(q // SW, DS - 1)].T + L * E) + prg) * SW + (q % SW)[:, None]
        wd[DS * SW:] = ((2 * L * E + prg) * SW + q % SW)[DS * SW:, None]
        d = np.concatenate([cm(wd[:, c:c + DU]) for c in range(0, K // DS, DU)], axis=1)
        ok &= np.array_equal(dbg[:, prg * KT + K:prg * KT + KT], d.astype(np.uint32))
    return bool(ok)


def main():
    global JOB
    st = ST.load_rank(paths.store() + "/moe_ts", RANK)
    ctab = tt(MS.const_table()).to("neuron")
    tsc = tt(st["tsc"]).to("neuron")
    tdn = tt(st["tdn"]).to("neuron")
    tgu = {}
    fail = 0
    for n, job in enumerate(ARGV):
        f = [int(v) for v in job.split(":")]
        L, K = f[0], f[1]
        nslot = f[2] if len(f) > 2 else 16
        pool = f[3] if len(f) > 3 else max(6, K - 12)
        JOB = (L, K)
        h = "tgu0" if L < MS.LSPLIT else "tgu1"
        if h not in tgu:
            tgu[h] = tt(st[h]).to("neuron")
        pk, x, aff, live = inputs(nslot, pool, 100 + n)
        lv = tt(live.astype(np.float32).reshape(T, 1))
        kern = wrap_nki(types.FunctionType(k_unit.__code__, globals(), f"moe_sparse_unit_L{L}_S{K}"))[2]
        if os.environ.get("UNIT_EAGER"):
            fn = kern
        else:
            fn = torch.compile(lambda *a: kern(*a), backend="neuron", fullgraph=True, dynamic=False)
        dev = [pk.to("neuron"), tgu[h], tdn, tsc, ctab, lv.to("neuron")]
        o = fn(*dev)
        torch_neuronx.synchronize()
        out = o[0].cpu().float().numpy()
        dbg = o[1].cpu().numpy().view(np.uint32)
        tq = o[2].cpu().numpy().reshape(-1)
        touched = float(tq[0])
        # (touched, trips) per program: both programs agree, trips = ceil((touched - K) / 6)
        print(f"UNIT_EXACT L{L} S{K} counts {tq.tolist()} trips_ok {int(tq[1]) == max(0, -(-(int(tq[0]) - K) // GS)) and tq[0] == tq[2] and tq[1] == tq[3]}", flush=True)
        rep = all(np.array_equal(out, fn(*dev)[0].cpu().float().numpy()) for _ in range(2))
        ids = MS.host_slots(aff, live, K)
        key = aff[live].sum(0)
        nt = int((key > 0).sum())
        tiles = check_tiles(dbg, ids, L, K)
        with Pool(24) as p:
            ref = sum(p.imap(_ref_expert, [(L, int(e), x, aff[:, e]) for e in MS.host_slots(aff, live, max(K, nt))
                                           if aff[:, e].any()], chunksize=1))
        ref = np.asarray(ref, np.float64) if not np.isscalar(ref) else np.zeros((T, H))
        cos = float((out * ref).sum() / max(1e-30, np.linalg.norm(out) * np.linalg.norm(ref)))
        rel = float(np.abs(out - ref).max() / max(1e-30, np.abs(ref).max()))
        lcos = float((out[live] * ref[live]).sum() / max(1e-30, np.linalg.norm(out[live]) * np.linalg.norm(ref[live])))
        ok = tiles and touched == nt and cos > 0.9995 and rep
        fail += not ok
        print(f"UNIT L{L} S{K} slots {nslot} touched {nt} (device {touched:.0f}; overflow {max(0, nt - K)}): tiles==host rule {tiles} "
              f"cos {cos:.6f} (live rows {lcos:.6f}) max rel err {rel:.2e} |ref| {np.abs(ref).max():.3f} nan {int(np.isnan(out).sum())} "
              f"repeat_bitwise {rep} md5 {hashlib.md5(out.tobytes()).hexdigest()[:12]} md5_live {hashlib.md5(np.ascontiguousarray(out[live]).tobytes()).hexdigest()[:12]} -> {'OK' if ok else 'FAIL'}", flush=True)
        torch._dynamo.reset()
    print("UNIT_DONE fail", fail, flush=True)
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
