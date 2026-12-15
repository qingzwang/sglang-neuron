"""freq_compare.py A.json B.json: two-sample chi-square of the sampled token frequencies (per prompt, positions 0..3),
spec vs non-spec at the same temperature (client_check.py sample)."""
import collections, json, sys
import numpy as np
from scipy.stats import chi2_contingency

a, b = (json.load(open(f)) for f in sys.argv[1:3])
for p in sorted({r["prompt"] for r in a}):
    for k in range(4):
        ca = collections.Counter(r["ids"][k] for r in a if r["prompt"] == p and r["ids"] and len(r["ids"]) > k)
        cb = collections.Counter(r["ids"][k] for r in b if r["prompt"] == p and r["ids"] and len(r["ids"]) > k)
        keys = [t for t, _ in (ca + cb).most_common()]
        big = [t for t in keys if ca[t] + cb[t] >= 5]
        rows = [[ca[t] for t in big] + [sum(ca[t] for t in keys if t not in big)],
                [cb[t] for t in big] + [sum(cb[t] for t in keys if t not in big)]]
        rows = np.array(rows)
        rows = rows[:, rows.sum(0) > 0]
        pv = chi2_contingency(rows)[1] if rows.shape[1] > 1 else 1.0
        print(f"{p[:30]!r} pos {k}: n {sum(ca.values())}/{sum(cb.values())}, distinct {len(keys)}, chi2 p = {pv:.3f}")
