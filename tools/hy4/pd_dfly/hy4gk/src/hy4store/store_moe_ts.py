"""store_moe_ts.py: the TP-sliced routed-expert store of the touched-only MoE kernel (hy4kern/moe_sparse.py,
HY4_GK_MOE_SPARSE=1). Adapted from the DSv4.1 decode v2 store (sglang_neuron/models/dsv41/dsv41gk/store_moe_ts.py of
the branch dsv41-trn2-pd-decode-v2) to Hy4's shapes and FP8 format.

Every rank r holds, of ALL 256 routed experts of each of the 77 MoE layers (model layers 1 .. 77; store layer
Ls = model layer - 1), its 1/64 column slice of the intermediate dimension (columns i in [32 r, 32 r + 32) of
I = 2048), laid out as the kernel's indirect gathers read it. Per rank (numpy ``.npy`` under rank<rr>/):

  tgu0 .. tgu2   [n * 256 * 2 * 128, 1536] uint8   26 store layers a tensor (26 / 26 / 25), row
                                                   ((Ll * 256 + e) * 2 + prg) * 128 + p, Ll = Ls % 26: 24 chunks c of
                                                   64 bytes [gate 32 | up 32] = gate / up [32 r + i, h] at
                                                   h = prg * 3072 + 24 p + c (the dispatch's hidden layout)
  tdn0, tdn1     [n * 256 * 2 * 32, 3072] uint8    39 store layers a tensor (39 / 38), row
                                                   ((Ll * 256 + e) * 2 + prg) * 32 + q: down [prg * 3072 + ., 32 r + q]
and, for the store,
  tsc.npy        [77, 4] fp32                      the layer's gate, up, down scales (and a spare 1.0)

(an indirect gather addresses rows of ONE tensor below 4 GB: 2.6 GB a gate/up tensor, 2.0 GB a down tensor.)

Scales. The kernel sums all slots of a layer in one fp32 accumulation per projection, so a layer and projection has
ONE scale: amax / 240 over its 256 experts (Trn2's E4M3 ends at 240). The checkpoint's block FP8 (128 x 128 blocks,
fp32 block scales) is dequantized in fp32 and requantized to E4M3 at that scale: a second rounding of each value,
as today's row-FP8 store (gkt/to_rowfp8.py) has. E4M3 is a floating-point format: a coarser scale costs nothing
down to amax / 15360 (the end of the normal range). Typically 0.03-0.3 % of a layer's values lie below it; in
model layer 1, whose experts are partly near-zero, 10 % (up to 43 % of one expert): they keep an absolute error below
amax 2^-18, 1e-4 of the typical weight, against the 2.65 % relative error every requantized value has. ``--check`` measures the error against the checkpoint next to today's row-FP8 store's and next
to a per-intermediate-column scale's (not used: it would need a per-slot scale gather and gains nothing).

Built on the node from the checkpoint; weights and everything derived from them stay there. 11.6 GB a rank, 744 GB.
CLI: python -m hy4store.store_moe_ts --checkpoint <dir> --out <dir> [--layers ...] [--workers N]
     python -m hy4store.store_moe_ts --checkpoint <dir> --out <dir> --check [--row-store <store78row>]
"""

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

H, E, I, RANKS = 6144, 256, 2048, 64
SW = I // RANKS  # 32 slice columns a rank
P, KC = 128, H // 2 // 128  # partitions; 24 chunks a partition of one program's H half
RS = 2 * SW  # 64 bytes a (partition, chunk): gate | up (a multiple of 16: the double_row stride rule)
PB = KC * RS  # 1536 gate/up bytes a partition
HH = H // 2
NL, L0 = 77, 1  # MoE layers; the first MoE model layer
LSPLIT, LSPLIT_DN = 26, 39  # store layers a gate/up tensor / a down tensor
GU_ROWS_L, DN_ROWS_L = E * 2 * P, E * 2 * SW  # rows a layer
FP8_MAX = 240.0
PROJ = ("gate_proj", "up_proj", "down_proj")
META = "store_moe_ts.json"


def gu_files():
    return [(f"tgu{k}", min(LSPLIT, NL - k * LSPLIT)) for k in range((NL + LSPLIT - 1) // LSPLIT)]


def dn_files():
    return [(f"tdn{k}", min(LSPLIT_DN, NL - k * LSPLIT_DN)) for k in range((NL + LSPLIT_DN - 1) // LSPLIT_DN)]


def _shapes():
    out = {n: (nl_ * GU_ROWS_L, PB) for n, nl_ in gu_files()}
    out.update({n: (nl_ * DN_ROWS_L, HH) for n, nl_ in dn_files()})
    return out


class _Ckpt:
    """Lazy safetensors reads by key."""

    def __init__(self, path):
        self.path = Path(path)
        self.index = json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]
        self._files = {}

    def get(self, key):
        from safetensors import safe_open

        name = self.index[key]
        h = self._files.get(name)
        if h is None:
            h = self._files[name] = safe_open(str(self.path / name), "pt")
        return h.get_tensor(key)

    def expert(self, Ls: int, e: int, proj: str):
        """(float8_e4m3fn [out, in], fp32 [out / 128, in / 128] block scales) of one projection."""
        k = f"model.layers.{Ls + L0}.mlp.experts.{e}.{proj}.weight"
        return self.get(k), self.get(k + "_scale")


def dequant(w, s):
    """Block FP8 -> fp32 values (torch)."""
    import torch

    return w.to(torch.float32) * s.to(torch.float32).repeat_interleave(128, 0).repeat_interleave(128, 1)


def requant(v, scale: float) -> np.ndarray:
    """fp32 values -> Trn2 E4M3 bytes at ``scale`` (round to nearest; E4M3FN and Trn2's E4M3 share the codes up
    to 240)."""
    import torch

    q = (v / scale).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).numpy()


def slice_gate_up(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    """gate / up bytes [I, H] of one expert -> [64 ranks, 2 prg, 128 p, 1536] (the tgu rows of every rank)."""
    out = np.empty((RANKS, 2, P, KC, RS), dtype=np.uint8)
    for k, w in enumerate((g, u)):  # [I, H] -> [rank, i, prg, p, c] -> [rank, prg, p, c, i]
        out[..., k * SW:(k + 1) * SW] = w.reshape(RANKS, SW, 2, P, KC).transpose(0, 2, 3, 4, 1)
    return out.reshape(RANKS, 2, P, PB)


def slice_down(d: np.ndarray) -> np.ndarray:
    """down bytes [H, I] of one expert -> [64 ranks, 2 prg, 32 q, 3072]."""
    return np.ascontiguousarray(d.reshape(2, HH, RANKS, SW).transpose(2, 0, 3, 1))


def _create(job):
    out_dir, rank = job
    d = Path(out_dir) / f"rank{rank:02d}"
    d.mkdir(parents=True, exist_ok=True)
    for n, shp in _shapes().items():
        if not (d / f"{n}.npy").exists():
            m = np.lib.format.open_memmap(d / f"{n}.npy", mode="w+", dtype=np.uint8, shape=shp)
            del m
    return rank


def _build_layer(job):
    import torch

    ckpt_dir, out_dir, Ls = job
    torch.set_num_threads(2)
    t0 = time.time()
    ck = _Ckpt(ckpt_dir)
    raw = [[ck.expert(Ls, e, pj) for pj in PROJ] for e in range(E)]
    amax = [0.0, 0.0, 0.0]
    for ex in raw:  # the layer's largest |value| a projection: block max |code| x block scale
        for k, (w, s) in enumerate(ex):
            o, i = w.shape
            bm = w.to(torch.float32).abs_().reshape(o // 128, 128, i // 128, 128).amax(dim=(1, 3))
            amax[k] = max(amax[k], float((bm * s.to(torch.float32)).max()))
    sc = [a / FP8_MAX if a > 0 else 1.0 for a in amax]
    gu = np.empty((RANKS, E, 2, P, PB), dtype=np.uint8)
    dn = np.empty((RANKS, E, 2, SW, HH), dtype=np.uint8)
    small = [0, 0, 0]  # nonzero checkpoint values requantized below the normal range (|code| < 2^-6)
    for e, ex in enumerate(raw):
        q = []
        for k, (w, s) in enumerate(ex):
            v = dequant(w, s)
            small[k] += int(((v.abs() < sc[k] * 2.0 ** -6) & (v != 0)).sum())
            q.append(requant(v, sc[k]))
        gu[:, e] = slice_gate_up(q[0], q[1])
        dn[:, e] = slice_down(q[2])
        raw[e] = None
    gf, gl = Ls // LSPLIT, Ls % LSPLIT
    df, dl = Ls // LSPLIT_DN, Ls % LSPLIT_DN
    for r in range(RANKS):
        d = Path(out_dir) / f"rank{r:02d}"
        t = np.load(d / f"tgu{gf}.npy", mmap_mode="r+")
        t[gl * GU_ROWS_L:(gl + 1) * GU_ROWS_L] = gu[r].reshape(GU_ROWS_L, PB)
        t.flush()
        t = np.load(d / f"tdn{df}.npy", mmap_mode="r+")
        t[dl * DN_ROWS_L:(dl + 1) * DN_ROWS_L] = dn[r].reshape(DN_ROWS_L, HH)
        t.flush()
        del t
    n = E * I * H
    return Ls, {"scale": sc, "amax": amax, "below_normal": [s_ / n for s_ in small], "seconds": time.time() - t0}


def load_rank(store: str, rank: int) -> dict:
    """{tgu0.., tdn0.., tsc} of one rank (memmaps)."""
    d = Path(store) / f"rank{rank:02d}"
    out = {n: np.load(d / f"{n}.npy", mmap_mode="r") for n in _shapes()}
    out["tsc"] = np.load(Path(store) / "tsc.npy")
    return out


def assemble(store: str, Ls: int, e: int):
    """(gate, up [I, H], down [H, I]) fp32 of one expert from the 64 ranks' rows: the inverse of the slicing, by
    explicit index (independent of slice_gate_up / slice_down)."""
    tsc = np.load(Path(store) / "tsc.npy")
    import ml_dtypes

    g, u, d = (np.zeros((I, H), np.float32), np.zeros((I, H), np.float32), np.zeros((H, I), np.float32))
    gf, gl = Ls // LSPLIT, Ls % LSPLIT
    df, dl = Ls // LSPLIT_DN, Ls % LSPLIT_DN
    for r in range(RANKS):
        dd = Path(store) / f"rank{r:02d}"
        tg = np.load(dd / f"tgu{gf}.npy", mmap_mode="r")
        td = np.load(dd / f"tdn{df}.npy", mmap_mode="r")
        for prg in range(2):
            r0 = ((gl * E + e) * 2 + prg) * P
            cell = np.asarray(tg[r0:r0 + P]).view(ml_dtypes.float8_e4m3).astype(np.float32).reshape(P, KC, RS)
            for p in range(P):
                h0 = prg * HH + KC * p
                g[SW * r:SW * r + SW, h0:h0 + KC] = cell[p, :, 0:SW].T
                u[SW * r:SW * r + SW, h0:h0 + KC] = cell[p, :, SW:2 * SW].T
            q0 = ((dl * E + e) * 2 + prg) * SW
            rows = np.asarray(td[q0:q0 + SW]).view(ml_dtypes.float8_e4m3).astype(np.float32)
            d[prg * HH:(prg + 1) * HH, SW * r:SW * r + SW] = rows.T
    return g * tsc[Ls, 0], u * tsc[Ls, 1], d * tsc[Ls, 2]


def _mlp(x, g, u, d, limit=10.0):
    a = np.minimum(x @ g.T, limit)
    b = np.clip(x @ u.T, -limit, limit)
    return (a / (1.0 + np.exp(-a)) * b) @ d.T


def _err(a, ref):
    a, ref = a.astype(np.float64), ref.astype(np.float64)
    return (float(np.linalg.norm(a - ref) / max(np.linalg.norm(ref), 1e-30)),
            float((a * ref).sum() / max(np.linalg.norm(a) * np.linalg.norm(ref), 1e-30)))


def _check_one(job):
    """One expert: checkpoint values against (a) the TS store's reassembled slices, (b) today's row-FP8 store,
    (c) a per-intermediate-column scale for down (the alternative that was not built), on random rows."""
    import ml_dtypes
    import torch

    ckpt_dir, store, row_store, Ls, e = job
    torch.set_num_threads(4)
    ck = _Ckpt(ckpt_dir)
    ref = [dequant(*ck.expert(Ls, e, pj)).numpy().astype(np.float64) for pj in PROJ]
    x = np.random.default_rng(1000 * Ls + e).standard_normal((32, H))
    y = _mlp(x, *ref)
    out = {"layer": Ls + L0, "expert": e}
    ts = [w.astype(np.float64) for w in assemble(store, Ls, e)]
    out["ts_w"] = [_err(a, b)[0] for a, b in zip(ts, ref)]
    out["ts_y"] = _err(_mlp(x, *ts), y)
    if row_store:  # today's store: rank e // 4 holds experts 4 r .. 4 r + 3 whole, on the model-layer axis
        E4 = ml_dtypes.float8_e4m3
        d = Path(row_store) / f"rank{e // 4:02d}"
        m = Ls + L0
        gu = np.load(d / "routed_gate_up_weights_all.npy", mmap_mode="r")[m, e % 4]  # [H, 2, I]
        gus = np.load(d / "routed_gate_up_weights_scale_all.npy", mmap_mode="r")[m, e % 4]  # [2, I]
        dw = np.load(d / "routed_down_weights_all.npy", mmap_mode="r")[m, e % 4]  # [I, H]
        dws = np.load(d / "routed_down_weights_scale_all.npy", mmap_mode="r")[m, e % 4]  # [H]
        guf = np.asarray(gu).view(E4).astype(np.float64) * np.asarray(gus)[None]
        row = [guf[:, 0, :].T, guf[:, 1, :].T, (np.asarray(dw).view(E4).astype(np.float64) * np.asarray(dws)[None]).T]
        out["row_w"] = [_err(a, b)[0] for a, b in zip(row, ref)]
        out["row_y"] = _err(_mlp(x, *row), y)
    # (c) down requantized with one scale per (expert, intermediate column); gate / up as the TS store has them
    dref = torch.from_numpy(ref[2]).to(torch.float32)
    cs = dref.abs().amax(dim=0, keepdim=True) / FP8_MAX
    cs = torch.where(cs > 0, cs, torch.ones_like(cs))
    dq = (dref / cs).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(torch.float32) * cs
    out["col_w"] = _err(dq.numpy(), ref[2])[0]
    out["col_y"] = _err(_mlp(x, ts[0], ts[1], dq.numpy().astype(np.float64)), y)
    return out


def check(ckpt_dir, store, row_store, layers, experts, workers):
    jobs = [(ckpt_dir, store, row_store, Ls, e) for Ls in layers for e in experts]
    res = []
    with Pool(workers) as p:
        for r in p.imap_unordered(_check_one, jobs):
            res.append(r)
            row = (f" | row-FP8 store: w {'/'.join(f'{v:.4f}' for v in r['row_w'])} y {r['row_y'][0]:.4f} cos "
                   f"{r['row_y'][1]:.6f}") if "row_w" in r else ""
            print(f"CHECK L{r['layer']} e{r['expert']}: TS w rel err gate/up/down "
                  f"{'/'.join(f'{v:.4f}' for v in r['ts_w'])} y rel {r['ts_y'][0]:.4f} cos {r['ts_y'][1]:.6f}{row}"
                  f" | down per-column scale: w {r['col_w']:.4f} y {r['col_y'][0]:.4f}", flush=True)
    m = lambda f: float(np.mean([f(r) for r in res]))  # noqa: E731
    mx = lambda f: float(np.max([f(r) for r in res]))  # noqa: E731
    print(f"CHECK_SUMMARY {len(res)} experts: TS store output rel err mean {m(lambda r: r['ts_y'][0]):.4f} max "
          f"{mx(lambda r: r['ts_y'][0]):.4f}, cos min {min(r['ts_y'][1] for r in res):.6f}; weight rel err mean "
          f"gate {m(lambda r: r['ts_w'][0]):.4f} up {m(lambda r: r['ts_w'][1]):.4f} down {m(lambda r: r['ts_w'][2]):.4f}")
    if res and "row_w" in res[0]:
        print(f"CHECK_SUMMARY today's row-FP8 store: output rel err mean {m(lambda r: r['row_y'][0]):.4f} max "
              f"{mx(lambda r: r['row_y'][0]):.4f}, cos min {min(r['row_y'][1] for r in res):.6f}; weight rel err mean "
              f"gate {m(lambda r: r['row_w'][0]):.4f} up {m(lambda r: r['row_w'][1]):.4f} down "
              f"{m(lambda r: r['row_w'][2]):.4f}")
    print(f"CHECK_SUMMARY down with a per-intermediate-column scale (not built): output rel err mean "
          f"{m(lambda r: r['col_y'][0]):.4f}, down weight rel err mean {m(lambda r: r['col_w']):.4f}")
    # pass: every expert's output within the FP8 requantization error (cos >= 0.998) and, with the row store given,
    # not worse than today's store by more than 15 %
    bad = [r for r in res if r["ts_y"][1] < 0.998 or ("row_y" in r and r["ts_y"][0] > 1.15 * r["row_y"][0])]
    print("STORE_TS_CHECK", "FAIL" if bad else "OK", flush=True)
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="store layers (model layer - 1)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--row-store", default="")
    ap.add_argument("--experts", type=int, nargs="+", default=[0, 19, 73, 130, 255])
    a = ap.parse_args()
    if a.check:
        ok = check(a.checkpoint, a.out, a.row_store, a.layers or [0, 20, 41, 60, 76], a.experts, a.workers)
        raise SystemExit(0 if ok else 1)
    layers = a.layers if a.layers is not None else list(range(NL))
    os.makedirs(a.out, exist_ok=True)
    with Pool(min(64, 4 * a.workers)) as p:
        list(p.imap_unordered(_create, [(a.out, r) for r in range(RANKS)]))
    meta_f = Path(a.out) / META
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {"layers": {}}
    todo = [Ls for Ls in layers if str(Ls) not in meta["layers"]]
    with Pool(a.workers) as p:
        for Ls, m in p.imap_unordered(_build_layer, [(a.checkpoint, a.out, Ls) for Ls in todo]):
            meta["layers"][str(Ls)] = m
            meta_f.write_text(json.dumps(meta, indent=1))
            print(f"done store layer {Ls} (model layer {Ls + L0}): scales {['%.3e' % s for s in m['scale']]} "
                  f"below the normal range {['%.5f' % s for s in m['below_normal']]} {m['seconds']:.0f} s", flush=True)
    missing = [Ls for Ls in range(NL) if str(Ls) not in meta["layers"]]
    meta.update(H=H, E=E, I=I, ranks=RANKS, slice=SW, row_gu=PB, row_dn=HH, layers_a_gu_tensor=LSPLIT,
                layers_a_dn_tensor=LSPLIT_DN, first_model_layer=L0, checkpoint=str(a.checkpoint),
                missing_layers=missing, complete=not missing,
                fmt="block fp8 -> trn2 e4m3 at one scale (amax / 240) a layer and projection")
    meta_f.write_text(json.dumps(meta, indent=1))
    if not missing:
        tsc = np.ones((NL, 4), dtype=np.float32)
        for Ls in range(NL):
            tsc[Ls, 0:3] = meta["layers"][str(Ls)]["scale"]
        np.save(Path(a.out) / "tsc.npy", tsc)
        print("STORE_TS_DONE", flush=True)
    else:
        print(f"STORE_TS_PARTIAL missing layers {missing}", flush=True)


if __name__ == "__main__":
    main()
