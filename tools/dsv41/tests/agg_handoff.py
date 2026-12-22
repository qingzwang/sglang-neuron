"""agg_handoff.py [--ctx N] [--win auto|0|N] [--cases P:R,...]: 64-rank check of the aggregated server's local hand-off
program (dsv41serve.agg.HandOff, dsv41serve/agg_kernel.py) without the engines (one trn2 node, all 64 ranks):

  tests_cp/run_devbox.sh agg_ho "tests/agg_handoff.py"                      # serving geometry: ctx 1M, window auto
  tests_cp/run_devbox.sh agg_ho256 "tests/agg_handoff.py --ctx 262144 --win 0"   # the full stage_layout (no window)

Random bf16 records in small prefill stores (nothing weight-derived), kv_stage as the serving loader sizes it
(dsv41gk.kvstage.agg_window: --win auto = the largest 16K multiple that fits the prefill's gathered-context buffers,
737,280 at 1M; 0 = the release's full stage_layout(ctx)). For every (P, R) case and a random block table: the hand-off
is staged window by window as AggEngine._admit stages it, and after each window HandOff.verify checks it: every
rank's own P3 items of the window (dsv41serve.xfer_p3.plan) byte-equal in its kv_stage, and kv_stage over the window
identical on all 64 ranks (a mismatch raises). Ends with HOTEST done. Measured (ctx 256K, full layout, 6 cases): 0
mismatches, 1-6 pieces in 6-39 ms; ctx 1M, window auto (9 cases incl. two 2-window hand-offs of 828,027): verified, 1-51
pieces in 3-198 ms; on the served hand-offs (DSV41_AGG_HO_CHECK, 1M, windowed): 0 mismatches."""
import argparse
import os
import time
import types

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ctx", type=int, default=1048576)
ap.add_argument("--win", default="auto", help="kv_stage window: auto | 0 (full layout) | positions (a 16K multiple)")
ap.add_argument("--cases", default="", help="P:R,... (R a multiple of 512 below P); default: a set for the geometry")
a = ap.parse_args()
os.environ["DSV41_AGG"] = "1"  # agg_window reads these (HandOff and the loader size kv_stage the same way)
os.environ["DSV41_AGG_STAGE_WIN"] = a.win

from dsv41pf.dist import Dist  # noqa: E402

D = Dist()
from dsv41cp import layout as L  # noqa: E402
from dsv41gk.kvstage import agg_window, stage_layout  # noqa: E402
from dsv41serve import agg as A  # noqa: E402

ctx = a.ctx
aw = agg_window(ctx)
win = aw[0] if aw else ctx
if a.cases:
    cases = [tuple(int(x) for x in c.split(":")) for c in a.cases.split(",")]
else:
    cases = [(1000, 0), (40000, 0), (70001, 16896), (100352, 99840), (16384, 0), (131071, 32768)]
    if aw and win < ctx:  # split hand-offs: two windows, from 0 and from a reused prefix; one window near the end
        cases += [(win + 90747, 0), (win + 90747, 16896), (win + 62848, win - 7680)]
cases = [(P, R) for P, R in cases if P + 8 < ctx]
pages = -(-max(P for P, _ in cases) // 512) + 8
g = torch.Generator().manual_seed(1000 + D.rank)
shp = L.store_shapes(pages)
stores = {}
for n in A.REGIONS:
    r, w = shp[n]
    x = torch.randint(0, 1 << 14, (r, w), generator=g, dtype=torch.int16)  # finite bf16 bit patterns
    stores[n] = x.view(torch.bfloat16).to(D.dev)
# built on the host and moved, as the serving loader does (runtime_core.load): a device-side zeros of the 1M buffer
# (1.31 G uint8) is a compiled _to_copy that neuronx-cc rejects ("illegal reinterpretable shape")
kv = torch.zeros(stage_layout(ctx)["_total"][0] if aw is None else aw[1], dtype=torch.uint8).to(D.dev)
core = types.SimpleNamespace(cap=ctx, resident={"kv_stage": kv}, slot_id=D.rank // 4, stage_win=aw)
pf = types.SimpleNamespace(eng=types.SimpleNamespace(stores=stores, pages=pages), rank=D.rank,
                           group=D.dist.group.WORLD)
ho = A.HandOff(core, pf)
D.log(f"HOTEST ctx {ctx} window {win if aw else 'none (full layout)'} kv_stage {kv.numel() / 2**30:.3f} GiB, "
      f"{pages} store pages, {len(cases)} cases")
t0 = time.time()
ho.warm()
D.log(f"HOTEST warm {time.time() - t0:.1f}s")
rng = np.random.default_rng(7)
for P, R in cases:
    npg = -(-P // 512)
    bt = rng.permutation(np.arange(1, pages))[:npg].astype(np.int32)  # the same on every rank (same seed)
    wins = ho.windows(P, R)
    n, dt = 0, 0.0
    for w0, w1 in wins:  # as AggEngine._admit: each window staged, then (here) checked before the next overwrites it
        torch.neuron.synchronize()
        t0 = time.time()
        n += ho.stage(w1, R, bt, w0)
        torch.neuron.synchronize()
        dt += time.time() - t0
        ho.verify(w1, R, bt)
    D.log(f"HOTEST P {P} R {R}: {len(wins)} window(s) {n} pieces {dt * 1e3:.1f} ms, verified")
D.barrier()
D.log("HOTEST done")
