"""moe_sizes.py: the program variants of the touched-only routed experts (DSV41_MOE_SPARSE, default 1) and their
per-layer compiled slot counts.

A variant is one target program: 40 slot counts S_l (multiples of 6), chosen for a load. The decode worker picks the
variant of a call from the number of LIVE rows (rows of decoding requests: 6 a request in steady decode), the same
on all 64 ranks. A layer costs its static S_l slots whatever is touched, plus the overflow region's trips (6 slots a
trip) for the touched experts beyond S_l (moe_sparse.py): no expert is dropped, whatever the sizes.

DSV41_MOE_SIZES (default "agx"): a JSON table set (path), or a bare name = sizes/<name>.json of this package:
  {"variants": [{"name": "e4", "max_rows": 24, "sizes": [40 ints]}, ...]}     (ascending max_rows)
The default set "agx": variants e4 / e8 / e16 for <= 24 / <= 48 / <= 128 live rows (4 / 8 / 16 decoding requests),
mean 72.3 / 109.0 / 147.2 slots a layer, per layer the minimum of the expected cost (static slots against region trips)
over the touched counts of 487,256 served AgentX launches (c8 / c16 / c24). The earlier set "exact" (mean 79.8 / 124.0 /
182.6, fitted on one-node gate text, which also runs prompt rows through the decode program) is kept for comparison.
Every set gives the same outputs: only the speed changes. A set whose largest max_rows is below 128 gets a "full" variant (every expert in every layer)
for the calls above it."""
import json
import os

E, GS, NL = 384, 6, 40


def variants() -> list:
    """[(name, max live rows, (40 sizes))] ascending; the last holds 128 live rows."""
    f = os.environ.get("DSV41_MOE_SIZES") or "agx"
    if "/" not in f and not f.endswith(".json"):  # a table set shipped with the package: sizes/<name>.json
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sizes", f + ".json")
    v = [(str(x["name"]), int(x["max_rows"]), tuple(int(s) for s in x["sizes"])) for x in json.load(open(f))["variants"]]
    v = sorted(v, key=lambda x: (x[1], sum(x[2])))
    for name, r, s in v:
        if len(s) != NL or any(k % GS or not 0 < k <= E for k in s):
            raise ValueError(f"DSV41_MOE_SIZES variant {name}: {NL} sizes, multiples of {GS} in (0, {E}]")
    if not v or v[-1][1] < 128:
        v.append(("full", 128, (E,) * NL))
    return v


def pick(vs: list, live_rows: int) -> int:
    """Index of the smallest variant that holds live_rows."""
    for i, (_, r, _) in enumerate(vs):
        if live_rows <= r:
            return i
    return len(vs) - 1
