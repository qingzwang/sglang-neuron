"""moe_sizes.py: the program variants of the touched-only routed experts (HY4_GK_MOE_SPARSE=1) and their per-layer
compiled slot counts. Adapted from DSv4.1's dsv41gk/moe_sizes.py (branch dsv41-trn2-pd-decode-v2).

A variant is one decode program: 77 slot counts S_l (multiples of 8), one a MoE layer (model layers 1 .. 77), chosen
for a load. The decode runtime picks the variant of a step from the number of LIVE request slots of that step (the
same on all 64 ranks: every rank sees the same batch). A layer costs its static S_l slots whatever is touched, plus
the overflow region's trips (8 slots a trip) for the touched experts beyond S_l (moe_sparse.py): no expert is
dropped, whatever the sizes; every table gives the same outputs up to the fp32 summation order, only the speed changes.

HY4_GK_MOE_SIZES (default "agx"): a JSON table set (a path), or a bare name = sizes/<name>.json of this package, or
"full" (one variant, every expert in every layer: the never-overflow reference), or an integer N (one variant, N
slots in every layer). "agx": three variants for <= 4 / 8 / 16 live slots, mean 104.5 / 148.8 / 183.3 slots a layer,
fitted on a served AgentX c16 run by tools/moe_sizes_fit.py (even numbers of 8-slot groups only):
  {"variants": [{"name": "s4", "max_slots": 4, "sizes": [77 ints]}, ...]}     (ascending max_slots)
A set whose largest max_slots is below 16 gets a "full" variant for the steps above it."""
import json
import os

E, GS, NL, SLOTS = 256, 8, 77, 16
DEFAULT = "agx"


def variants(spec: str | None = None) -> list:
    """[(name, max live slots, (77 sizes))] ascending; the last holds 16 live slots."""
    f = (spec if spec is not None else os.environ.get("HY4_GK_MOE_SIZES")) or DEFAULT
    if f == "full":
        return [("full", SLOTS, (E,) * NL)]
    if f.isdigit():
        return [(f"n{int(f)}", SLOTS, (int(f),) * NL)]
    if "/" not in f and not f.endswith(".json"):  # a table set shipped with the package: sizes/<name>.json
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sizes", f + ".json")
    with open(f) as fh:
        v = [(str(x["name"]), int(x["max_slots"]), tuple(int(s) for s in x["sizes"])) for x in json.load(fh)["variants"]]
    v = sorted(v, key=lambda x: (x[1], sum(x[2])))
    for name, _, s in v:
        if len(s) != NL or any(k % GS or not 0 < k <= E for k in s):
            raise ValueError(f"HY4_GK_MOE_SIZES variant {name}: {NL} sizes, multiples of {GS} in (0, {E}]")
    if not v or v[-1][1] < SLOTS:
        v.append(("full", SLOTS, (E,) * NL))
    return v


def pick(vs: list, live_slots: int) -> int:
    """Index of the smallest variant that holds live_slots."""
    for i, (_, r, _) in enumerate(vs):
        if live_slots <= r:
            return i
    return len(vs) - 1
