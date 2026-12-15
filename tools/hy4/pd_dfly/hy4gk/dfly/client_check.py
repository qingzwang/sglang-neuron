"""client_check.py PORT OUT [greedy|sample N T]: greedy outputs of the six dfly_check prompts (128 tokens, ids), or N
samples a prompt at temperature T (16 tokens) for a frequency comparison; saves JSON."""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

port, out, mode = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "greedy"
prompts = ["The capital of France is", "def fibonacci(n):\n", "Write a short poem about the sea.",
           "1, 2, 3, 4, 5, 6, 7, 8,", "Explain quantum computing in one paragraph.",
           "The quick brown fox jumps over the lazy dog. The quick brown fox"]


def gen(p, sp):
    body = json.dumps({"text": p, "sampling_params": sp, "return_logprob": False}).encode()
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/generate", body,
                                                                {"Content-Type": "application/json"}), timeout=3600))
    m = r.get("meta_info", {})
    return {"prompt": p, "text": r["text"], "ids": r.get("output_ids"), "time": time.time() - t0,
            "tokens": m.get("completion_tokens"), "spec": {k: v for k, v in m.items() if "spec" in k}}


if mode == "greedy":
    res = [gen(p, {"temperature": 0, "max_new_tokens": int(sys.argv[4]) if len(sys.argv) > 4 else 128}) for p in prompts]
    for r in res:
        print(f"{r['time']:6.2f}s tok={r['tokens']} {r['spec']} {r['text'][:70]!r}", flush=True)
else:
    n, temp = int(sys.argv[4]), float(sys.argv[5])
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(lambda i: gen(prompts[i % 2], {"temperature": temp, "max_new_tokens": 16}), range(n)))
    print("done", len(res), flush=True)
json.dump(res, open(out, "w"), indent=1)
