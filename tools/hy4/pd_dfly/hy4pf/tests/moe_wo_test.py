"""Standalone check of the weights-outer routed-expert kernel (hy4pf/glm_kernels/moe_cte_weights_outer.py) at the TP x
CP rank's shape (16 local experts, I_TP 512, H 6144) on one NeuronCore: compile, time, and compare with torch.

  NEURON_RT_VISIBLE_CORES=0 python tests/moe_wo_test.py --tokens 16384 --wdtype bf16
"""
import argparse
import os
import time

os.environ.setdefault("UNSAFE_FP8FNCAST", "1")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, default=16384)
ap.add_argument("--wdtype", default="bf16")
ap.add_argument("--limit", type=float, default=0.0)
ap.add_argument("--iters", type=int, default=10)
ap.add_argument("--map-only", type=int, default=0)
ap.add_argument("--nki-map", type=int, default=0)
args = ap.parse_args()

import torch_neuronx  # noqa: E402,F401
from torch_neuronx.nki_hop import wrap_nki  # noqa: E402

from hy4pf.glm_kernels import moe_cte_weights_outer as K  # noqa: E402
from sglang_neuron.models.hy4.prefill_cp import moe_map  # noqa: E402

blockwise_mapping = moe_map.blockwise_mapping_nki if args.nki_map else moe_map.blockwise_mapping

T, H, E, I, B = args.tokens, 6144, 16, 512, 256
g = torch.Generator().manual_seed(0)
x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
# top-8 of 256 global experts; this rank holds 0..15
logits = torch.randn(T, 256, generator=g)
top = logits.topk(8, -1).indices
w = torch.rand(T, 8, generator=g) + 0.1
aff = torch.zeros(T, 256).scatter(1, top, w)[:, :E].contiguous()
wdt = torch.bfloat16 if args.wdtype == "bf16" else torch.float8_e4m3fn
gu = (torch.randn(E, H, 2, I, generator=g) * 0.02)
dn = (torch.randn(E, I, H, generator=g) * 0.02)
gu_s = torch.ones(E, 1, 2 * I)
dn_s = torch.ones(E, 1, H)
if args.wdtype == "block":
    # the CP layer's weights-outer layout: block-FP8 [E H, 2 I] / [E I, H] with 128 x 128 scales, dequantized in-graph
    gu = (gu * 64).reshape(E * H, 2 * I).to(torch.float8_e4m3fn)
    dn = (dn * 64).reshape(E * I, H).to(torch.float8_e4m3fn)
    gu_s = torch.full((E * H // 128, 2 * I // 128), 1 / 64)
    dn_s = torch.full((E * I // 128, H // 128), 1 / 64)
elif wdt == torch.float8_e4m3fn:
    gu = (gu * 64).to(wdt)
    dn = (dn * 64).to(wdt)
    gu_s, dn_s = gu_s / 64, dn_s / 64
else:
    gu, dn = gu.to(wdt), dn.to(wdt)

dev = torch.device("neuron", 0)
kernel = wrap_nki(K.moe_fp8_weights_outer_kernel)


def run(x, aff, gu, dn, gu_s, dn_s):
    if args.wdtype == "block":
        from sglang_neuron.models.hy4.prefill_cp.layer import _dequant_block

        gu = _dequant_block(gu, gu_s).view(E, H, 2, I)
        dn = _dequant_block(dn, dn_s).view(E, I, H)
        gu_s, dn_s = torch.ones(E, 1, 2 * I, device=x.device), torch.ones(E, 1, H, device=x.device)
    tpti, b2e, cond = blockwise_mapping(aff, B, top_k=8)
    return kernel[2](hidden_states=x, expert_affinities_masked=aff.to(torch.bfloat16).reshape(-1, 1),
                     gate_up_proj_weight=gu, down_proj_weight=dn, token_position_to_id=tpti, block_to_expert=b2e,
                     conditions=cond, gate_up_proj_scale=gu_s, down_proj_scale=dn_s, block_size=B,
                     limit=args.limit)


def run_map(x, aff, gu, dn, gu_s, dn_s):
    tpti, b2e, cond = blockwise_mapping(aff, B, top_k=8)
    return x[:128] * tpti[:1].to(x.dtype) + b2e[:1].to(x.dtype) + cond[:1].to(x.dtype)


f = torch.compile(run_map if args.map_only else run, backend="neuron", fullgraph=True, dynamic=False)
ins = [t.to(dev) for t in (x, aff, gu, dn, gu_s, dn_s)]
t0 = time.time()
out = f(*ins).cpu()
print(f"first call {time.time() - t0:.1f} s", flush=True)
ts = []
for _ in range(args.iters):
    t0 = time.perf_counter()
    f(*ins)[:1, :8].cpu()  # sync on a slice: the 200 MB output stays on the device
    ts.append((time.perf_counter() - t0) * 1e3)
print(f"wall ms: min {min(ts):.2f} median {sorted(ts)[len(ts) // 2]:.2f}", flush=True)
if args.map_only:
    raise SystemExit(0)
# torch reference on a sample of tokens
idx = torch.arange(0, T, max(1, T // 512))
ref = torch.zeros(len(idx), H)
xs = x[idx].float()
for e in range(E):
    a = aff[idx, e]
    if not bool((a > 0).any()):
        continue
    if args.wdtype == "block":
        g4 = (gu.float() / 64).view(E, H, 2, I)
        wg, wu = g4[e, :, 0], g4[e, :, 1]
    else:
        wg = gu[e, :, 0].float() * gu_s[e, 0, :I]
        wu = gu[e, :, 1].float() * gu_s[e, 0, I:]
    gt, up = xs @ wg, xs @ wu
    if args.limit:
        gt, up = gt.clamp(max=args.limit), up.clamp(-args.limit, args.limit)
    h = (F.silu(gt) * up).to(torch.bfloat16).float()
    de = (dn.float() / 64).view(E, I, H)[e] if args.wdtype == "block" else dn[e].float() * dn_s[e, 0]
    ref += (h @ de) * a[:, None]
o = out[idx].float()
cos = float(F.cosine_similarity(o.flatten(), ref.flatten(), dim=0))
print(f"vs torch: cos {cos:.6f} max|d| {float((o - ref).abs().max()):.4g} ref max {float(ref.abs().max()):.4g}")
