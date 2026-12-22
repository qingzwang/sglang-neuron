"""slim_sm.py <server_metrics_export.json> <out.json>: the export reduced to the SGLang metric families the InferenceX
SGLang adapter and the agentx-bench tools read (the other families: per-rank histograms of 64 ranks). Writes a new
file; the input is not changed."""
import json
import sys

KEEP = {"sglang:cache_hit_rate", "sglang:cached_tokens", "sglang:generation_tokens", "sglang:hicache_host_total_tokens",
        "sglang:hicache_host_used_tokens", "sglang:max_total_num_tokens", "sglang:num_requests_total",
        "sglang:prompt_tokens", "sglang:realtime_tokens", "sglang:token_usage"}
src, dst = sys.argv[1], sys.argv[2]
d = json.load(open(src))
for key in ("metrics", "warmup_metrics"):
    if isinstance(d.get(key), dict):
        before = len(d[key])
        d[key] = {k: v for k, v in d[key].items() if k in KEEP}
        print(key, before, "->", len(d[key]), sorted(d[key]))
json.dump(d, open(dst, "w"))
