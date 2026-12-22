"""agg_conv_win.py [--cap N] [--win N]: one-core check of the aggregated server's windowed admit conversion (cut A,
dsv41gk/kvstage.agg_window): kv_stage holds stage_layout(win), the records of a window [w0, w0 + win) of positions,
and kv_convert_win converts a hand-off window by window. Against kv_convert_all on the full stage_layout(cap) with
the same random FP8 records (nothing weight-derived), for hand-offs of one, two and three windows, unaligned starts
and the context end: the four bf16 caches must be byte-equal (differing elements 0 0 0 0). Lines CONVTEST ..., ends
CONVTEST done. Measured (cap 131,072, win 49,152, these cases): byte-equal. The serving shapes (cap 1M, win
737,280) compile the same kernel with other constants; --cap 1048576 --win 737280 runs them (minutes of compile).
Run: tests/run_onecore.sh agg_conv "tests/agg_conv_win.py" (one NeuronCore, a throwaway compile cache)."""
import argparse

import ml_dtypes  # noqa: F401
import numpy as np
import torch
import torch_neuronx  # noqa: F401

ap = argparse.ArgumentParser()
ap.add_argument("--cap", type=int, default=131072)
ap.add_argument("--win", type=int, default=49152)
a = ap.parse_args()
dev = torch.device("neuron")
rng = np.random.default_rng(0)


def codes(shape):
    c = rng.integers(0, 256, size=shape, dtype=np.uint8)
    c[(c & 0x78) == 0x78] &= 0xF7  # no exponent 1111 (IEEE e4m3 inf / NaN)
    return c


def sc(shape):
    return np.exp2(rng.integers(-12, -5, size=shape)).astype(np.float32)


from sglang_neuron.backend.stack import wrap_nki
from dsv41gk.kvstage import stage_layout
from dsv41gk.loaders import make_shim
CAP, WIN = a.cap, a.win
names = ["kv_stage", "comp_r1", "comp_r2", "idxk_r1", "idxk_r2", "lohi"]
kall = wrap_nki(make_shim("dsv41gk.kv_convert:kv_convert_all", names, dict(cap=CAP), {}), alias_outputs_in_place=True)[2]
kwin = wrap_nki(make_shim("dsv41gk.kv_convert:kv_convert_win", names, dict(cap=CAP, win=WIN), {}),
                alias_outputs_in_place=True)[2]
fa = torch.compile(lambda *x: kall(*x), backend="neuron", fullgraph=True, dynamic=False)
fw = torch.compile(lambda *x: kwin(*x), backend="neuron", fullgraph=True, dynamic=False)
LF, LW = stage_layout(CAP), stage_layout(WIN)
full = np.zeros(LF["_total"][0], np.uint8)
for n, (off, ib, items) in LF.items():
    if n == "_total":
        continue
    b = full[off:off + ib * items].reshape(items, ib)
    if n.startswith("cmp"):  # 8 / 4 records of 576 B: 512 codes + 32 bf16 power-of-two scales
        r = b.reshape(-1, 576)
        r[:, :512] = codes((r.shape[0], 512))
        r[:, 512:] = torch.from_numpy(sc((r.shape[0], 32))).to(torch.bfloat16).view(torch.uint8).numpy().reshape(-1, 64)
    else:  # pair tiles: 128 kb codes, kb fp32 scales
        kb = ib // 132
        b[:, :128 * kb] = codes((items, 128 * kb))
        b[:, 128 * kb:] = sc((items, kb)).view(np.uint8)
DIV = {"cmp1": 8, "idx1": 32}


def caches():
    return [torch.zeros(CAP + 1, 512, dtype=torch.bfloat16), torch.zeros(3, CAP // 2 + 1, 512, dtype=torch.bfloat16),
            torch.zeros(CAP, 128, dtype=torch.bfloat16), torch.zeros(3, CAP // 2, 128, dtype=torch.bfloat16)]


if CAP == 131072 and WIN == 49152:  # the measured cases: 3 windows, 1, 2 (unaligned end), 2 up to the context end
    cases = [(20000, 120000), (0, 49152), (16384, 65537), (98306, 131071)]
else:
    cases = [(20000, min(CAP - 1, 2 * WIN + 3000)), (0, WIN), (16384, WIN + 16385), (CAP - WIN - 30000, CAP - 1)]
for a, P in cases:
    ref = [t.to(dev) for t in caches()]
    fa(torch.from_numpy(full).to(dev), *ref, torch.tensor([[a, P, a // 2, P // 2]], dtype=torch.int32).to(dev))
    got = [t.to(dev) for t in caches()]
    R0, nw = a // 16384 * 16384, 0
    stg = torch.zeros(LW["_total"][0], dtype=torch.uint8).to(dev)
    for w0 in range(R0, P, WIN):
        w1 = min(P, w0 + WIN)
        win = np.zeros(LW["_total"][0], np.uint8)
        for n, (off, ib, items) in LW.items():
            if n == "_total":
                continue
            d = DIV.get(n, 8 if n.startswith("cmp") else 32)
            fo = LF[n][0] + (w0 // d) * ib
            m = min(items, LF[n][2] - w0 // d)  # a window past the context end holds fewer items
            win[off:off + ib * m] = full[fo:fo + ib * m]
        stg.copy_(torch.from_numpy(win))
        lo = max(a & ~1, w0)
        fw(stg, *got, torch.tensor([[lo, w1, lo // 2, w1 // 2, w0, w0 // 2, w0 // 32, 0]], dtype=torch.int32).to(dev))
        nw += 1
    torch.neuron.synchronize()
    bad = [int((x.cpu().view(torch.int16) != y.cpu().view(torch.int16)).sum()) for x, y in zip(ref, got)]
    nz = [int((x.cpu().view(torch.int16) != 0).sum()) for x in ref]
    print(f"CONVTEST kv_convert_win cap {CAP} win {WIN} rows [{a}, {P}) windows {nw}: differing elements "
          f"comp1/comp2/idx1/idx2 {bad} (nonzero in ref {nz})", flush=True)
print("CONVTEST done", flush=True)
