"""agg_fp8_kernels.py [--rows R]: one-core check of the aggregated server's FP8 prefill kernels (dsv41pf/kernels) against
the release's bf16 kernels on the same values (random e4m3 codes, power-of-two column scales, random activations:
nothing weight-derived). The scale is exact, so the expected difference is 0 or fp32 summation-order noise:
  linear8      wq_b from the decode GK's k-major FP8 copy (linear_fp8_kernel) vs linear_kernel (K 1280, N 8192)
  o_path8      wo_a / wo_b from the GK's FP8 copies (o_path_fp8_kernel) vs o_path_kernel
  shared_mlp8  the shared expert as row-major FP8 (shared_mlp_fp8_kernel) vs shared_mlp_kernel
  front8       wq_a / wkv as FP8 (attn_front_fp8_kernel) vs attn_front_kernel (outputs qr, kv)
  eg linear8   the Engram projection [6144, 25600] as k-major FP8 (linear_fp8_kernel) vs linear_kernel
plus the time a call of each pair (20 calls). Lines FP8TEST ..., ends FP8TEST done.
Measured (SDK 2.34, rows 512 for the first three, 256 for front8 / eg): linear8, shared_mlp8, front8, eg linear8 0
differing outputs; o_path8 101 of 2.62M outputs one bf16 ulp apart (the two K halves summed in another order).
Run: tests/run_onecore.sh agg_fp8 "tests/agg_fp8_kernels.py" (one NeuronCore, a throwaway compile cache).
--rows: rows a call for linear8 / o_path8 / shared_mlp8 (512); front8 / eg use min(rows, 256): attn_front names its
weight DMAs per k chunk inside the row loop and traces at most 128 rows a program (256 = the rows a rank at a 16K
chunk, what serving uses)."""
import argparse
import time

import ml_dtypes
import numpy as np
import torch
import torch_neuronx  # noqa: F401

from dsv41pf.kernels import attn_fp8_fns, attn_front_fn, linear_fns, o_path_fn

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=512)
a = ap.parse_args()
dev = torch.device("neuron")
rng = np.random.default_rng(0)


def codes(shape):
    c = rng.integers(0, 256, size=shape, dtype=np.uint8)
    c[(c & 0x78) == 0x78] &= 0xF7  # no exponent 1111 (IEEE e4m3 inf / NaN)
    return c


def sc(shape):
    return np.exp2(rng.integers(-12, -5, size=shape)).astype(np.float32)


def dq(c, s):
    return torch.from_numpy(c.view(ml_dtypes.float8_e4m3).astype(np.float32) * s).to(torch.bfloat16)


def kmajor_to_kn(c, s):
    """codes [2, 128, KT, Nh] + scales [2, Nh] -> per half bf16 [K, Nh] values."""
    v = c.view(ml_dtypes.float8_e4m3).astype(np.float32) * s[:, None, None, :]
    H, P, KT, Nh = c.shape
    return [torch.from_numpy(v[h].transpose(1, 0, 2).reshape(KT * P, Nh)).to(torch.bfloat16) for h in range(H)]


def cmp(tag, ref, got):
    ref, got = ref.cpu().float(), got.cpu().float()
    d = (ref - got).abs()
    rel = d / ref.abs().clamp(min=1e-30)
    print(f"FP8TEST {tag}: max|diff| {d.max().item():.3e} differing {(d > 0).sum().item()} of {d.numel()} "
          f"max rel {rel.max().item():.3e} max|y| {ref.abs().max().item():.3e}", flush=True)


def comp(fn):
    return torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)


def timing(name, fn, args):
    fn(*args)
    torch.neuron.synchronize()
    t0 = time.time()
    for _ in range(20):
        fn(*args)
    torch.neuron.synchronize()
    print(f"FP8TEST time {name} {1e3 * (time.time() - t0) / 20:.3f} ms a call", flush=True)


M = a.rows
MF = min(M, 256)
lin, mlp = linear_fns()
op = o_path_fn()
af = attn_front_fn()
f8 = attn_fp8_fns()
T = lambda *t: [torch.from_numpy(u).to(dev) if isinstance(u, np.ndarray) else u.to(dev) for u in t]  # noqa: E731
# linear8: wq_b K 1280, N 8192
wq, ws = codes((2, 128, 10, 4096)), sc((2, 4096))
wb16 = torch.cat(kmajor_to_kn(wq, ws), 1)
x = (torch.randn(M, 1280) * 0.5).to(torch.bfloat16)
g1 = comp(lambda p, w: lin(p, w, True))
g2 = comp(lambda p, q, s: f8["linear8"](p, q, s, True))
cmp(f"linear8 rows {M}", g1(*T(x, wb16)), g2(*T(x, wq, ws)))
# o_path8: wo_a [2 groups, 4096, 1024], wo_b [2048, 5120]
wa, was = codes((2, 128, 32, 1024)), sc((2, 1024))
wbq, wbs = codes((2, 128, 8, 5120)), sc((2, 5120))
woa = torch.stack(kmajor_to_kn(wa, was))
wob = torch.cat(kmajor_to_kn(wbq, wbs), 0)
o = (torch.randn(M, 8192) * 0.5).to(torch.bfloat16)
h1 = comp(lambda p, q, r: op(p, q, r))
h2 = comp(lambda p, q, qs, r, rs: f8["o_path8"](p, q, qs, r, rs))
cmp(f"o_path8 rows {M}", h1(*T(o, woa, wob)), h2(*T(o, wa, was, wbq, wbs)))
# shared_mlp8: w1 / w3 [5120, 576], w2 [576, 5120], row-major codes + column scales
c1, c3, c2 = codes((5120, 576)), codes((5120, 576)), codes((576, 5120))
s1, s3, s2 = sc((1, 576)), sc((1, 576)), sc((1, 5120))
xs = (torch.randn(M, 5120) * 0.5).to(torch.bfloat16)
m1 = comp(lambda p, q, r, s: mlp(p, q, r, s, 10.0))
m2 = comp(lambda p, *w: f8["shared_mlp8"](p, *w, 10.0))
cmp(f"shared_mlp8 rows {M}", m1(*T(xs, dq(c1, s1), dq(c3, s3), dq(c2, s2))), m2(*T(xs, c1, s1, c3, s3, c2, s2)))
# front8: x [MF, 5120], wq_a [5120, 1280], wkv [5120, 512]
cq, cqs, ck, cks = codes((5120, 1280)), sc((1, 1280)), codes((5120, 512)), sc((1, 512))
xf = (torch.randn(MF, 5120) * 0.5).to(torch.bfloat16)
qn, kn = torch.rand(1280) + 0.5, torch.rand(512) + 0.5
ang = torch.rand(MF, 32) * 6.28
cos, sin = ang.cos(), ang.sin()
f1 = comp(lambda *p: af(*p))
f2 = comp(lambda *p: f8["front8"](*p))
fa, fb = T(xf, dq(cq, cqs), dq(ck, cks), qn, kn, cos, sin), T(xf, cq, cqs, ck, cks, qn, kn, cos, sin)
r1, r2 = f1(*fa), f2(*fb)
cmp(f"front8 qr rows {MF}", r1[0], r2[0])
cmp(f"front8 kv rows {MF}", r1[1], r2[1])
# eg linear8: emb [MF, 6144] @ [6144, 25600], k-major codes [2, 128, 48, 12800]
ce, ces = codes((6144, 25600)), sc((1, 25600))
km = np.ascontiguousarray(ce.reshape(48, 128, 2, 12800).transpose(2, 1, 0, 3))
kms = np.ascontiguousarray(ces.reshape(2, 12800))
emb = (torch.randn(MF, 6144) * 0.5).to(torch.bfloat16)
cmp(f"eg linear8 rows {MF}", g1(*T(emb, dq(ce, ces))), g2(*T(emb, km, kms)))
for name, fn, args in (("linear bf16", g1, T(x, wb16)), ("linear8", g2, T(x, wq, ws)),
                       ("o_path bf16", h1, T(o, woa, wob)), ("o_path8", h2, T(o, wa, was, wbq, wbs)),
                       ("front bf16", f1, fa), ("front8", f2, fb),
                       ("eg bf16", g1, T(emb, dq(ce, ces))), ("eg linear8", g2, T(emb, km, kms))):
    timing(name, fn, args)
print("FP8TEST done", flush=True)
