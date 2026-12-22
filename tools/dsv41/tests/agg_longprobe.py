"""agg_longprobe.py --url URL [--tokens 830000] [--records N] [--picks i,j,...] [--out FILE]: a synthetic long-context
retrieval probe of the aggregated server (a hand-off longer than kv_stage's window, 737,280 positions at 1M, is
staged and converted window by window). The prompt is N numbered records with random codes (seeded, no data from
anywhere); the model is asked for the codes of an early, a middle and a late record (default picks 3, n/4, n/2, n-5),
so a wrong conversion of an early window shows as a wrong early answer. Calibrates the tokens a record on a
2,000-record prompt first (usage.prompt_tokens), then sends one prompt of about --tokens tokens (greedy, 48 tokens).
Prints LONGPROBE lines and LONGPROBE_DONE. Start the server with real acceptance (pd/fresh_agg.sh, AL=0).
Measured (P 828,027 = 2 windows): first and last record right, the two middle ones wrong; then P 695,677 of the same
records on the SAME slot (rows_from 695,296: decoding over the rows the first window wrote) 4 / 4 right, P 196,679
3 / 3: the window conversion is right (byte-equal in agg_conv_win.py); the 828K misses are the model at that length
with 54K near-identical records. Compare against the same probe on the 1P1D pair if in doubt."""
import argparse, http.client, json, random, string, time

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:30000")
ap.add_argument("--tokens", type=int, default=830000)
ap.add_argument("--out", default=None)
ap.add_argument("--records", type=int, default=0, help="records of the long prompt (0: from --tokens)")
ap.add_argument("--picks", default="", help="comma separated record numbers to ask (default: 3, n/4, n/2, n-5)")
a = ap.parse_args()
host, port = a.url.split("//")[1].split(":")
rng = random.Random(7)
COL = ["amber", "teal", "violet", "olive", "coral", "slate", "ivory", "crimson"]


def records(n):
    out = []
    for i in range(1, n + 1):
        code = "".join(rng.choice(string.ascii_uppercase) for _ in range(3)) + "-" + str(rng.randint(1000, 9999))
        out.append((i, code, rng.choice(COL)))
    return out


def ask(recs, picks):
    text = "\n".join(f"Record {i:06d}: code {c}, colour {k}." for i, c, k in recs)
    q = ", ".join(f"record {p:06d}" for p in picks)
    msg = (f"Below is a list of records.\n\n{text}\n\nAnswer with only the codes, comma separated, in this order: "
           f"the codes of {q}.")
    body = {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "messages": [{"role": "user", "content": msg}],
            "max_tokens": 48, "temperature": 0, "stream": False}
    t0 = time.time()
    c = http.client.HTTPConnection(host, int(port), timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    j = json.loads(c.getresponse().read())
    c.close()
    return j["choices"][0]["message"]["content"] or "", j["usage"]["prompt_tokens"], time.time() - t0


r0 = records(2000)
out, pt, dt = ask(r0, [5, 1000, 1990])
per = pt / 2000
want = [r0[4][1], r0[999][1], r0[1989][1]]
print(f"LONGPROBE calib 2000 records P {pt} ({per:.2f} tokens a record) {dt:.1f}s: {out!r} want {want} "
      f"ok {[w in out for w in want]}", flush=True)
n = a.records or int(a.tokens / per)
recs = records(n)  # records 1..n are the same for every n (one seeded stream after the calibration's)
picks = [int(x) for x in a.picks.split(",")] if a.picks else [3, n // 4, n // 2, n - 5]
out, pt, dt = ask(recs, picks)
want = [recs[p - 1][1] for p in picks]
ok = [w in out for w in want]
print(f"LONGPROBE long {n} records P {pt} {dt:.1f}s: {out!r} want {want} ok {ok}", flush=True)
if a.out:
    json.dump({"P": pt, "records": n, "picks": picks, "want": want, "out": out, "ok": ok, "s": dt}, open(a.out, "w"))
print(f"LONGPROBE_DONE {sum(ok)}/{len(ok)}", flush=True)
