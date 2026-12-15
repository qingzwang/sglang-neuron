"""The routed-expert block lists on one core vs the host torch form, at a skewed routing: compact (decode_compact)
and nki (find_nonzero_indices + indexed_flatten)."""
import os
import sys
import torch
import torch_neuronx  # noqa: F401
from sglang_neuron.models.hy4.prefill_cp import moe_map as MM

T, E, B = int(sys.argv[1]), 16, 256
g = torch.Generator().manual_seed(1)
# skewed: expert 0 takes ~40% of the tokens, the rest spread
aff = torch.zeros(T, E)
hot = torch.rand(T, generator=g) < float(sys.argv[2])
aff[hot, 0] = 0.5
for j in range(1, E):
    aff[torch.rand(T, generator=g) < 0.03, j] = 0.3
dev = torch.device("neuron", 0)


def expert_lists(tpti, b2e, cond):
    tpti, b2e, cond = tpti.cpu().view(-1, B), b2e.cpu(), cond.cpu()
    out = {}
    for b in range(tpti.shape[0]):
        if cond[b]:
            out.setdefault(int(b2e[b]), []).extend(int(x) for x in tpti[b] if x >= 0)
    return out


ref = expert_lists(*MM.blockwise_mapping(aff, B, top_k=8))
want = {e: (aff[:, e] > 0).nonzero().squeeze(1).tolist() for e in range(E)}
print("host vs truth:", all(sorted(ref.get(e, [])) == want[e] for e in range(E)), "counts", [len(want[e]) for e in range(4)])
for name, fn in (("compact", MM.blockwise_mapping), ("nki", MM.blockwise_mapping_nki)):
    f = torch.compile(lambda a: fn(a, B, top_k=8), backend="neuron", fullgraph=True, dynamic=False)
    got = expert_lists(*f(aff.to(dev)))
    bad = [e for e in range(E) if got.get(e, []) != want[e]]
    sets = [e for e in bad if sorted(got.get(e, [])) == want[e]]
    if bad:
        e = bad[0]
        print(name, f"expert {e}: same set {e in sets}; first got {got[e][:6]} want {want[e][:6]}; "
              f"missing {len(set(want[e]) - set(got[e]))} extra {len(set(got[e]) - set(want[e]))}")
    print(name, "exact" if not bad else f"WRONG experts {bad}: got {[len(got.get(e, [])) for e in bad]} want "
          f"{[len(want[e]) for e in bad]}", flush=True)
