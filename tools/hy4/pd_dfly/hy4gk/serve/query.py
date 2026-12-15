"""query.py <port> <ids.json> <n> [temperature top_k top_p]: one /generate request; prints the output ids."""
import json, sys, time, urllib.request, urllib.error
host = __import__("os").environ.get("QHOST", "http://127.0.0.1"); port, ids, n = sys.argv[1], json.load(open(sys.argv[2])), int(sys.argv[3])
sp = {"temperature": 0, "max_new_tokens": n, "ignore_eos": True}
if len(sys.argv) > 4:
    sp.update(temperature=float(sys.argv[4]), top_k=int(sys.argv[5]), top_p=float(sys.argv[6]))
t = time.time()
try:
    r = json.loads(urllib.request.urlopen(urllib.request.Request(f"{host}:{port}/generate",
        json.dumps({"input_ids": ids, "sampling_params": sp}).encode(), {"Content-Type": "application/json"}),
        timeout=1800).read())
except urllib.error.HTTPError as e:
    print(e.read()[:1000]); raise SystemExit(1)
print("ids:", r.get("output_ids"), f"({time.time() - t:.1f}s)")
