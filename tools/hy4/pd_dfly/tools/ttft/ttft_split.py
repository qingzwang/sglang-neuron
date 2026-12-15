"""split.py <prefill stamps> <balancer trace>: per-request TTFT segments of a Hy4 PD AgentX hour.
bal+net+parse+render+tm = front end (balancer receipt -> dispatched to the scheduler); poll = dispatched -> scheduler
receipt; queue = receipt -> first forward launched; engine = first launch -> last forward's result processed (its
forwards and whatever ran between them); ret = last result -> first chunk at the balancer (KV hand-off, decode admit,
first decode step, stream)."""
import bisect, json, statistics as st, sys
stamps, calls, res = {}, [], {}
for l in open(sys.argv[1], errors="replace"):
    if "TTFT_STAMPS " in l:
        d = json.loads(l.split("TTFT_STAMPS ", 1)[1]); stamps[d["rid"]] = d
    elif l.startswith("TTFT_CALL "):
        calls.append(json.loads(l[10:]))
    elif l.startswith("TTFT_RES "):
        d = json.loads(l[9:])
        for r in d["rids"]: res.setdefault(r, []).append(d)
bal = {}
for l in open(sys.argv[2]):
    b = json.loads(l)
    if b.get("status") == "ok" and b.get("first_chunk_ms") is not None and b.get("p_sent_ms") is not None: bal[b["room"]] = b
by = {}
for c in calls:
    for r in c["reqs"]: by.setdefault(r["rid"], []).append((c, r))
rows = []
for rid, s in stamps.items():
    b = bal.get(s["room"]); cs = by.get(rid); rs = res.get(rid)
    if not (b and cs and rs and s.get("recv")): continue
    rb = b["recv_ns"] / 1e9; recv = cs[0][1]["recv"]; t_first = cs[0][0]["t0"]; t_last = max(x["t1"] for x in rs)
    if not recv: continue
    seg = {"front": s["dispatch_done"] - rb, "poll": recv - s["dispatch_done"], "queue": t_first - recv,
           "engine": t_last - t_first, "ret": rb + b["first_chunk_ms"] / 1e3 - t_last}
    own = sum(max(x["t1"] for x in rs if x["t0"] >= c["t0"] - 1e-3 and True) * 0 for c, _ in cs)  # placeholder (unused)
    # own forward time: each launch to the first result of this rid processed after it
    r_sorted = sorted(rs, key=lambda x: x["t1"]); own = 0.0
    for c, _ in cs:
        nxt = next((x for x in r_sorted if x["t1"] >= c["t0"]), None)
        if nxt: own += nxt["t1"] - c["t0"]
    rows.append(dict(ntok=s["ntok"], n=len(cs), seg=seg, tot=b["first_chunk_ms"] / 1e3, own=own, w0=recv, w1=t_first, rid=rid))
print("joined", len(rows), "of", len(stamps), "requests; forwards", len(calls))
def q(v, p): v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))]
def table(rs, name):
    tot = [r["tot"] for r in rs]
    print(f"\n{name}: n {len(rs)}; balancer receipt -> first chunk mean {st.mean(tot):.3f} p50 {q(tot,.5):.3f} p90 {q(tot,.9):.3f} s; forwards/request {st.mean(r['n'] for r in rs):.2f}")
    for k in ("front", "poll", "queue", "engine", "ret"):
        v = [r["seg"][k] for r in rs]
        print(f"  {k:7s} mean {st.mean(v)*1e3:8.1f} ms ({100*st.mean(v)/st.mean(tot):5.1f}%)  p50 {q(v,.5)*1e3:8.1f}  p90 {q(v,.9)*1e3:8.1f}  p99 {q(v,.99)*1e3:8.1f}")
    v = [r["own"] for r in rs]; print(f"  (own forwards inside engine: mean {st.mean(v)*1e3:.1f} ms, p50 {q(v,.5)*1e3:.1f}, p90 {q(v,.9)*1e3:.1f})")
table(rows, "all")
table([r for r in rows if r["n"] == 1], "one forward")
table([r for r in rows if r["n"] > 1], "several forwards")
# forward durations (launch -> its result processed) and what the scheduler did while requests waited
ivs = []
for c in calls:
    rid = c["reqs"][0]["rid"]; nxt = next((x for x in sorted(res.get(rid, []), key=lambda x: x["t1"]) if x["t1"] >= c["t0"]), None)
    if nxt: ivs.append((c["t0"], nxt["t1"], rid))
d = [b - a for a, b, _ in ivs]
print(f"\nforward (launch -> result processed): n {len(d)} mean {st.mean(d)*1e3:.0f} ms p50 {q(d,.5)*1e3:.0f} p90 {q(d,.9)*1e3:.0f} p99 {q(d,.99)*1e3:.0f} max {max(d)*1e3:.0f}")
wait = busy = 0.0
for r in rows:
    w0, w1 = r["w0"], r["w1"]; wait += max(0, w1 - w0)
    for a, b, rid in ivs:
        if rid != r["rid"]:
            o = min(b, w1) - max(a, w0)
            if o > 0: busy += o
print(f"while requests waited in queue ({wait:.0f} s summed): {100*busy/wait:.1f}% inside other requests' forwards")
span = max(b for _, b, _ in ivs) - min(a for a, _, _ in ivs)
print(f"prefill scheduler busy in forwards: {100*sum(d)/span:.1f}% of {span:.0f} s")
