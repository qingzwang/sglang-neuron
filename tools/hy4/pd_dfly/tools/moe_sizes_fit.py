"""moe_sizes_fit.py: fit the size tables of the touched-only routed experts (hy4kern/moe_sizes.py) on measured
routing counts. The rule is DSv4.1's (its study section 49; decode_study/sagx/node/fit_agx.py), with Hy4's constants.

Input: per decode step the number of live request slots and, per MoE layer, the number of experts some live row
routes to ("touched"):
  *.npz   the reduced touch log (arrays T [steps, 77], live [steps, 16])
  other   the decode's HY4_GK_MOE_TOUCHED_LOG text ("<step> <variant> <live slots> <77 counts>" a line)

A variant covers the steps with at most ``max_slots`` live slots (--bounds, ascending, the last 16). Per variant and
layer the size S (a multiple of 8) minimises the expected cost of the layer over the variant's steps:

    cost(S) = c_slot S + [S < 256] (c_skip + P(T > S) c_take) + c_trip E[ceil(max(T - S, 0) / 8)] + [S / 8 odd] c_odd

c_slot: a static slot; c_trip: one overflow trip of 8 slots; c_skip: a region that is not entered (a layer compiled
at 256 has none); c_take: the extra of entering it; c_odd: an odd number of 8-slot groups (its first group runs
split by input lane with a pair exchange of the fp32 gate / up). Defaults = the one-rank bench of the port:
1.0 / 39.8 / 20 / 7 / 22 us.

usage: moe_sizes_fit.py --out sizes.json [--bounds 4,8,16] [--names s4,s8,s16] [--skip N] <input> ...
Prints, per variant: the share of steps, mean touched, mean size, the share of layer-calls that enter the region and
the expected us a layer; and the step-weighted expectation against one "full" (256) variant."""
import argparse
import json

import numpy as np

E, GS, NL = 256, 8, 77


def load(path, skip):
    if path.endswith(".npz"):
        z = np.load(path)
        return z["T"].astype(np.int32)[skip:], z["live"].sum(1).astype(np.int32)[skip:]
    live, T = [], []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) == 3 + NL:
                live.append(int(p[2]))
                T.append([int(x) for x in p[3:]])
    return np.asarray(T, np.int32)[skip:], np.asarray(live, np.int32)[skip:]


def layer_cost(t, c):
    """Expected cost (us) of one layer at every size 8 .. 256 for the touched counts t [n]."""
    sizes = np.arange(GS, E + 1, GS)
    over = np.maximum(t[:, None] - sizes[None, :], 0)
    trips = -(-over // c.get("trip_slots", GS))
    cost = (c["slot"] * sizes + c["trip"] * trips.mean(0) + np.where(sizes < E, c["skip"] + c["take"] * (over > 0).mean(0), 0.0)
            + np.where((sizes // GS) % 2 == 1, c["odd"], 0.0))
    return sizes, cost, (over > 0).mean(0), trips.mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--bounds", default="4,8,16")
    ap.add_argument("--names", default="")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--c-slot", type=float, default=1.0)
    ap.add_argument("--c-trip", type=float, default=39.8)
    ap.add_argument("--c-skip", type=float, default=20.0)
    ap.add_argument("--c-take", type=float, default=7.0)
    ap.add_argument("--c-odd", type=float, default=22.0)
    ap.add_argument("--trip-slots", type=int, default=GS, help="slots an overflow trip evaluates (the kernel's: 8)")
    ap.add_argument("--dense", type=float, default=0.0, help="us a layer of the dense path, for the comparison line")
    a = ap.parse_args()
    c = {"slot": a.c_slot, "trip": a.c_trip, "skip": a.c_skip, "take": a.c_take, "odd": a.c_odd, "trip_slots": a.trip_slots}
    parts = [load(p, a.skip) for p in a.inputs]
    T = np.concatenate([p[0] for p in parts])
    live = np.concatenate([p[1] for p in parts])
    keep = live > 0
    T, live = T[keep], live[keep]
    bounds = [int(b) for b in a.bounds.split(",")]
    names = a.names.split(",") if a.names else [f"s{b}" for b in bounds]
    out, lo, total = [], 0, 0.0
    print(f"{len(live)} steps, mean live slots {live.mean():.2f}, mean touched {T.mean():.1f}; constants {c}")
    for name, hi in zip(names, bounds):
        m = (live > lo) & (live <= hi)
        n = int(m.sum())
        if n == 0:  # no step of this class in the data: the next class's sizes would be a guess - take every expert
            sizes, exp, ent = [E] * NL, c["slot"] * E, 0.0
            mt = float("nan")
        else:
            sizes, costs, ents = [], [], []
            for layer in range(NL):
                sz, cost, pent, _ = layer_cost(T[m, layer], c)
                k = int(np.argmin(cost))
                sizes.append(int(sz[k]))
                costs.append(float(cost[k]))
                ents.append(float(pent[k]) if sz[k] < E else 0.0)
            exp, ent, mt = float(np.mean(costs)), float(np.mean(ents)), float(T[m].mean())
        share = n / len(live)
        total += share * exp
        print(f"variant {name} (live {lo + 1}..{hi}): {share * 100:.1f} % of steps, mean touched {mt:.1f}, mean size "
              f"{np.mean(sizes):.1f} (min {min(sizes)} max {max(sizes)}), region entered {ent * 100:.1f} % of "
              f"layer-calls, expected {exp:.1f} us a layer")
        out.append({"name": name, "max_slots": hi, "sizes": sizes})
        lo = hi
    full = c["slot"] * E
    print(f"step-weighted expected cost {total:.1f} us a layer; one full variant {full:.1f}"
          + (f"; dense {a.dense:.1f} -> {(total - a.dense) * NL / 1e3:+.2f} ms a step" if a.dense else ""))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"variants": out, "fit": {"inputs": a.inputs, "steps": int(len(live)), "constants": c,
                                                  "expected_us_a_layer": total}}, f)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
