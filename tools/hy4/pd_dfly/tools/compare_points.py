"""compare_points.py <reference dir or jsons...> -- <run dir or jsons...>: AgentX point summaries side by side.

Each side is a list of InferenceX aggregate jsons (hy4_*_conc<N>.json) or directories searched for them. Prints, per
concurrency: successful requests, output tok/s (all chips), TTFT / ITL / e2e mean and p90, and the run / reference ratio."""
import glob, json, os, re, sys

def load(items):
    out = {}
    for it in items:
        files = [it] if it.endswith(".json") else glob.glob(os.path.join(it, "**", "hy4_*_conc*.json"), recursive=True)
        for f in files:
            d = json.load(open(f))
            if "request_metrics" in d:
                out[int(d["conc"])] = d
    return out

def row(d):
    r = d["request_metrics"]; L = r["latency"]; g = d["num_gpus"]
    return {"ok": d["num_requests_successful"], "out_tps": r["throughput"]["per_gpu"]["output_tput_tps"] * g,
            "ttft_mean": L["ttft"]["mean"], "ttft_p90": L["ttft"]["p90"], "itl_mean": L["itl"]["mean"] * 1e3,
            "itl_p90": L["itl"]["p90"] * 1e3, "e2el_mean": L["e2el"]["mean"], "e2el_p90": L["e2el"]["p90"]}

i = sys.argv.index("--"); ref, run = load(sys.argv[1:i]), load(sys.argv[i + 1:])
keys = ["ok", "out_tps", "ttft_mean", "ttft_p90", "itl_mean", "itl_p90", "e2el_mean", "e2el_p90"]
print("| conc | metric | reference | run | run/ref |\n|---|---|---|---|---|")
for c in sorted(set(ref) | set(run)):
    a, b = (row(ref[c]) if c in ref else None), (row(run[c]) if c in run else None)
    for k in keys:
        x = f"{a[k]:.4g}" if a else "-"; y = f"{b[k]:.4g}" if b else "-"
        q = f"{b[k] / a[k]:.3f}" if a and b and a[k] else "-"
        print(f"| {c} | {k} | {x} | {y} | {q} |")
