"""streams_cmp.py <dir A> <file A> <dir B> <file B>: per-layer cosine of two HY4_GK_STREAMS_DUMP records (row 0's four
residual streams at every layer's exit, [78, 4, 6144]). The two records must be the first step of the SAME prompt (the
decode log's "streams dump: request k of slot s, position p" names them). NOT first0_slot0.npy: that is the server's own
warm-up request (position 4), which runs on a fake bootstrap without any transferred KV - garbage input, different in
every process. Floor: two requests of one prompt in one build are bitwise equal or differ like two builds do (the
prefill's KV of a prompt is not bitwise reproducible; deep layers amplify it), see IMPL_LOG."""
import os
import sys

import numpy as np

a_dir, fa, b_dir, fb = sys.argv[1:5]
a = np.load(os.path.join(a_dir, fa)).astype(np.float64)
b = np.load(os.path.join(b_dir, fb)).astype(np.float64)
L = a.shape[0]
cos = [float((a[l] * b[l]).sum() / max(1e-30, np.linalg.norm(a[l]) * np.linalg.norm(b[l]))) for l in range(L)]
rel = [float(np.linalg.norm(a[l] - b[l]) / max(1e-30, np.linalg.norm(a[l]))) for l in range(L)]
print(f"{a_dir}/{fa} vs {b_dir}/{fb}: layers {L}, cos min {min(cos):.6f} (layer {int(np.argmin(cos))}), mean {np.mean(cos):.6f}, "
      f"last layer {cos[-1]:.6f}; rel diff max {max(rel):.4f}; bitwise equal {bool(np.array_equal(a, b))}")
print("cos by layer:", " ".join(f"{c:.5f}" for c in cos))
