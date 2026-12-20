"""step_log.py <HY4_GK_STEP_LOG file> [t0 t1]: the decode step period by the number of live request slots, from rank 0's
per-launch log ("<step> <unix time> <live slots> <variant>"). The period of a step = the time to the next launch;
gaps above 0.3 s (no request) are left out. Optional unix-time window."""
import sys

import numpy as np

a = np.loadtxt(sys.argv[1], ndmin=2)
if len(sys.argv) > 3:
    a = a[(a[:, 1] >= float(sys.argv[2])) & (a[:, 1] <= float(sys.argv[3]))]
dt = np.diff(a[:, 1]) * 1e3
ok = (np.diff(a[:, 0]) == 1) & (dt < 300.0)
live, dt = a[:-1, 2][ok].astype(int), dt[ok]
print(f"steps {len(a)}, periods used {len(dt)}, mean live slots {live.mean():.2f}; all: mean {dt.mean():.2f} p50 "
      f"{np.percentile(dt, 50):.2f} p90 {np.percentile(dt, 90):.2f} p99 {np.percentile(dt, 99):.2f} ms")
print("| live slots | steps | share | period mean | p50 | p90 |")
print("|---|---|---|---|---|---|")
for n in sorted(set(live.tolist())):
    d = dt[live == n]
    print(f"| {n} | {len(d)} | {100.0 * len(d) / len(dt):.1f} % | {d.mean():.2f} | {np.percentile(d, 50):.2f} | {np.percentile(d, 90):.2f} |")
