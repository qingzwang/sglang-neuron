"""store_moe_ts.py: the TP-sliced routed-expert store of the touched-only MoE kernel (moe_sparse.py, DSV41_MOE_SPARSE=1).

Every rank r holds, of ALL 384 routed experts of a layer, its 1/64 column slice of the intermediate dimension
(columns i in [36 r, 36 r + 36) of I = 2304), laid out as the kernel's gathers read it. Per rank (numpy ``.npy``):

  tgu0   [20 * 384 * 2 * 128, 1600] uint8   layers 0-19, row ((L * 384 + e) * 2 + prg) * 128 + p: the gate/up bytes
  tgu1   [20 * 384 * 2 * 128, 1600] uint8   layers 20-39 (L - 20). A row = 20 chunks c of 80 bytes
                                            [gate 36 | up 36 | 8 zero]: W1 / W3 [i, h] at h = prg * 2560 + 20 p + c
                                            (the dispatch's hidden layout; 80: the double_row stride rule)
  tdn    [40 * 384 * 2 * 36, 2560] uint8    row ((L * 384 + e) * 2 + prg) * 36 + q: W2 [prg * 2560 + ., 36 r + q],
                                            program prg's half of the output columns (contiguous: one gather a chunk)
  tsc    [40, 4] fp32                       the layer's gate, up, down scales (and a spare 1.0)

(two gate/up tensors: an indirect gather addresses rows of ONE tensor below 4 GB.)

Scales: ONE power-of-two scale a layer and projection, 2^(M - 5) with M the layer's largest block exponent (over all
384 experts): every FP4 value is then code * 2^(s - M + 5), exactly an E4M3 number as long as the layer's exponent
spread M - s is at most 13 (E4M3 subnormals end at 2^-9). The builder converts with that scale and compares every
value bit for bit; a layer that is not exact RAISES (no fallback): the kernel's single PSUM accumulation over the
slots of a layer needs one scale. The spread of every layer is written to store_moe_ts.json.

Built on the node from the checkpoint (weights and everything derived stay there). ~9.1 GB a rank, 583 GB a node.
CLI: python -m dsv41gk.store_moe_ts <out_dir> [--layers 0 .. 39] [--workers N]
"""

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from dsv41gk import store_moe as SM

H, E, I, RANKS = SM.H, SM.E, SM.I, SM.RANKS
SW = I // RANKS  # 36 slice columns a rank
P, KC = 128, H // 2 // 128  # partitions, chunks a partition of one program's H half
RS = (2 * SW + 15) // 16 * 16  # 80 bytes a (partition, chunk): gate | up | pad
PB = KC * RS  # 1600 gate/up bytes a partition
HH = H // 2
NL, LSPLIT = 40, 20  # layers; layers a gate/up tensor
GU_ROWS_L, DN_ROWS_L = E * 2 * P, E * 2 * SW  # rows a layer
SPREAD_MAX = 13


def _files(out_dir, rank):
    d = Path(out_dir) / f"rank{rank:02d}"
    return d, {"tgu0": (LSPLIT * GU_ROWS_L, PB), "tgu1": ((NL - LSPLIT) * GU_ROWS_L, PB), "tdn": (NL * DN_ROWS_L, HH)}


def _create(job):
    out_dir, rank = job
    d, shapes = _files(out_dir, rank)
    d.mkdir(parents=True, exist_ok=True)
    for n, shp in shapes.items():
        if not (d / f"{n}.npy").exists():
            m = np.lib.format.open_memmap(d / f"{n}.npy", mode="w+", dtype=np.uint8, shape=shp)
            del m
    return rank


def _exps(L, wn):
    """Largest / smallest block exponent of projection wn over the layer's experts."""
    hi, lo = -10 ** 9, 10 ** 9
    for e in range(E):
        ex = SM._e8m0_exp(SM.get(f"layers.{L}.ffn.experts.{e}.{wn}.scale"))
        hi, lo = max(hi, int(ex.max())), min(lo, int(ex.min()))
    return hi, lo


def layer_scale_fp8(w, s, m: int, name: str) -> np.ndarray:
    """FP4 [out, in/2] + ue8m0 [out, in/32] -> E4M3 bytes [out, in] at the scale 2^(m - 5), exactly (raises if not)."""
    codes = SM.fp4_codes(w)
    shift = np.repeat(SM._e8m0_exp(s) - m + 5, 32, axis=1)
    v = np.ldexp(codes, shift)
    q = v.astype(SM.E4)
    bad = int(np.count_nonzero(q.astype(np.float32) != v))
    if bad or np.abs(v).max() > SM.FP8_MAX:
        raise ValueError(f"{name}: FP4 -> layer-scale FP8 not exact ({bad} values differ, max {np.abs(v).max()}, "
                         f"min shift {shift.min()}): the layer's block-exponent spread is above {SPREAD_MAX}")
    return q.view(np.uint8)


def slice_gate_up(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    """gate / up bytes [I, H] of one expert -> [64 ranks, 2 prg, 128 p, 20 c, 80] (the tgu rows of every rank)."""
    out = np.zeros((RANKS, 2, P, KC, RS), dtype=np.uint8)
    for k, w in enumerate((g, u)):  # [I, H] -> [rank, i, prg, p, c] -> [rank, prg, p, c, i]
        out[..., k * SW:(k + 1) * SW] = w.reshape(RANKS, SW, 2, P, KC).transpose(0, 2, 3, 4, 1)
    return out.reshape(RANKS, 2, P, PB)


def slice_down(d: np.ndarray) -> np.ndarray:
    """down bytes [H, I] (w2) of one expert -> [64 ranks, 2 prg, 36 q, 2560]."""
    return np.ascontiguousarray(d.reshape(2, HH, RANKS, SW).transpose(2, 0, 3, 1))


def _build_layer(job):
    out_dir, L = job
    m = {wn: _exps(L, wn) for wn in ("w1", "w3", "w2")}
    for wn, (hi, lo) in m.items():
        if hi - lo > SPREAD_MAX:
            raise ValueError(f"layer {L} {wn}: block-exponent spread {hi - lo} > {SPREAD_MAX}: no single layer scale")
    gu = np.empty((RANKS, E, 2, P, PB), dtype=np.uint8)
    dn = np.empty((RANKS, E, 2, SW, HH), dtype=np.uint8)
    for e in range(E):
        p = f"layers.{L}.ffn.experts.{e}."
        q = [layer_scale_fp8(SM.get(p + wn + ".weight"), SM.get(p + wn + ".scale"), m[wn][0], p + wn)
             for wn in ("w1", "w3", "w2")]
        gu[:, e] = slice_gate_up(q[0], q[1])
        dn[:, e] = slice_down(q[2])
    for r in range(RANKS):
        d, _ = _files(out_dir, r)
        t = np.load(d / ("tgu0.npy" if L < LSPLIT else "tgu1.npy"), mmap_mode="r+")
        l0 = (L if L < LSPLIT else L - LSPLIT) * GU_ROWS_L
        t[l0:l0 + GU_ROWS_L] = gu[r].reshape(GU_ROWS_L, PB)
        t.flush()
        t = np.load(d / "tdn.npy", mmap_mode="r+")
        t[L * DN_ROWS_L:(L + 1) * DN_ROWS_L] = dn[r].reshape(DN_ROWS_L, HH)
        t.flush()
        del t
    return L, {wn: [hi, lo] for wn, (hi, lo) in m.items()}


def load_rank(store: str, rank: int) -> dict:
    """{tgu0, tgu1, tdn, tsc} of one rank (memmaps)."""
    d = Path(store) / f"rank{rank:02d}"
    out = {n: np.load(d / f"{n}.npy", mmap_mode="r") for n in ("tgu0", "tgu1", "tdn")}
    out["tsc"] = np.load(Path(store) / "tsc.npy")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--layers", type=int, nargs="+", default=list(range(NL)))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    with Pool(min(64, 4 * a.workers)) as p:
        list(p.imap_unordered(_create, [(a.out_dir, r) for r in range(RANKS)]))
    meta_f = Path(a.out_dir) / "store_moe_ts.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {"exp": {}}
    with Pool(a.workers) as p:
        for L, m in p.imap_unordered(_build_layer, [(a.out_dir, L) for L in a.layers]):
            meta["exp"][str(L)] = m
            print(f"done L{L}: block exponents [max, min] {m} (spread "
                  f"{max(v[0] - v[1] for v in m.values())} <= {SPREAD_MAX}; FP4 -> layer-scale FP8 exact)", flush=True)
    missing = [L for L in range(NL) if str(L) not in meta["exp"]]
    meta.update(H=H, E=E, I=I, ranks=RANKS, slice=SW, row_gu=PB, row_dn=HH, layers_a_gu_tensor=LSPLIT,
                missing_layers=missing, fmt="fp4 -> e4m3 at one power-of-two scale a layer and projection, exact")
    meta_f.write_text(json.dumps(meta, indent=1))
    if not missing:
        tsc = np.ones((NL, 4), dtype=np.float32)
        for L in range(NL):
            for k, wn in enumerate(("w1", "w3", "w2")):
                tsc[L, k] = np.ldexp(np.float32(1.0), meta["exp"][str(L)][wn][0] - 5)
        np.save(Path(a.out_dir) / "tsc.npy", tsc)
        print("worst spread", max(v[0] - v[1] for m in meta["exp"].values() for v in m.values()), flush=True)
        print("STORE_TS_DONE", flush=True)
    else:
        print(f"STORE_TS_PARTIAL missing layers {missing}", flush=True)


if __name__ == "__main__":
    main()

