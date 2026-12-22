"""agg_point_stats.py: server-side numbers of one aggregated AgentX point (agx_run_agg.sh runs it on the node).

  agg_point_stats.py --window <client profile_export.jsonl>
      prints "<t0> <t1>": the client's profiling phase (first request start, last request end; unix s)
  agg_point_stats.py <server log> <replay calls.jsonl> <t0> <t1> [<client profile_export.jsonl>]
      over [t0, t1]: prefill engine busy time (final calls from the prefill's 'timing' lines + non-final chunk calls
      from the replay calls log), the hand-off costs (stage / small regions / admit), the GK decode steps (from the
      64-step summary lines), and with the client export a TTFT split per request matched by rid. AGGPOINT lines.
Note: with --prefill-decode-interval N the "non-final chunk" time (the gap after a non-final call) also counts the N
decode rounds that follow it."""
import json, sys
if sys.argv[1:2] == ["--window"]:
    s, e = [], []
    for l in open(sys.argv[2]):
        m = json.loads(l)["metadata"]
        if m.get("benchmark_phase") == "profiling":
            s.append(m["request_start_ns"]); e.append(m.get("request_end_ns") or m["request_start_ns"])
    print(f"{min(s) / 1e9:.0f} {max(e) / 1e9:.0f}")
    sys.exit(0)
import datetime as dt, re, statistics as S
log, calls, t0, t1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
ts = lambda s: dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()
pt = re.compile(r"^\[(\S+ \S+) TP0 EP0\] DSv41 prefill \(cp\) timing: (\S+) P (\d+) S (\d+) n (\d+) host_hit (\d+) pre ([\d.]+) call ([\d.]+) post ([\d.]+)")
ph = re.compile(r"^\[(\S+ \S+) TP0 EP0\] DSv41 agg \(rank 0\): (\S+) -> slot \d+ P (\d+) rows_from (\d+) first \d+: hand-off (\d+) piece\(s\) ([\d.]+) ms, small ([\d.]+) ms, admit ([\d.]+) ms")
pg = re.compile(r"^\[(\S+ \S+) TP0 EP0\] DSv41 GK: 64 decode steps, mean ([\d.]+) ms a step .*?([\d.]+) slots, AL ([\d.]+)")
fin, ho, gk = {}, {}, []
for l in open(log, errors="replace"):
    m = pt.match(l)
    if m and t0 <= ts(m.group(1)) <= t1:
        fin[m.group(2)] = (ts(m.group(1)), int(m.group(3)), int(m.group(5)), float(m.group(8)))
        continue
    m = ph.match(l)
    if m and t0 <= ts(m.group(1)) <= t1:
        ho[m.group(2)] = (int(m.group(3)), int(m.group(5)), float(m.group(6)), float(m.group(7)), float(m.group(8)))
        continue
    m = pg.match(l)
    if m and t0 <= ts(m.group(1)) <= t1:
        gk.append((float(m.group(2)), float(m.group(3)), float(m.group(4))))
cs = sorted((json.loads(l) for l in open(calls)), key=lambda d: d["t"])
cs = [d for d in cs if t0 - 60 <= d["t"] <= t1 + 60]
first = {}
for d in cs:
    first.setdefault(d["rid"], d["t"])
nf = 0.0
for a, b in zip(cs, cs[1:]):
    if not a["is_last"] and b["t"] - a["t"] < 10 and t0 <= a["t"] <= t1:
        nf += b["t"] - a["t"]
W = t1 - t0
fs = sum(v[3] for v in fin.values())
hs = sum(v[2] + v[3] + v[4] for v in ho.values()) / 1e3
q = lambda v, p: sorted(v)[int(p * (len(v) - 1))] if v else float("nan")
print(f"AGGPOINT window {W:.0f} s: finals {len(fin)} call sum {fs:.0f} s (p50 / p90 {q([v[3] for v in fin.values()], .5):.3f} / "
      f"{q([v[3] for v in fin.values()], .9):.3f}); non-final chunk calls {nf:.0f} s; hand-offs {len(ho)} {hs:.0f} s "
      f"(stage / small / admit mean {S.mean(v[2] for v in ho.values()):.1f} / {S.mean(v[3] for v in ho.values()):.1f} / "
      f"{S.mean(v[4] for v in ho.values()):.1f} ms)")
print(f"AGGPOINT prefill busy fraction {(fs + nf + hs) / W:.3f} (finals {fs / W:.3f}, chunks {nf / W:.3f}, hand-off {hs / W:.3f})")
if gk:
    print(f"AGGPOINT GK: {64 * len(gk)} decode steps in the window, period mean {S.mean(g[0] for g in gk):.1f} ms "
          f"(p50 {q([g[0] for g in gk], .5):.1f}), slots mean {S.mean(g[1] for g in gk):.2f}, AL {S.mean(g[2] for g in gk):.2f}; "
          f"decode time {64 * sum(g[0] for g in gk) / 1e3:.0f} s = {64 * sum(g[0] for g in gk) / 1e3 / W:.3f} of the window")
if len(sys.argv) > 5:
    rows = []
    for l in open(sys.argv[5]):
        r = json.loads(l); m = r["metadata"]
        if m.get("benchmark_phase") != "profiling":
            continue
        rid = m["x_request_id"].replace("-", "")
        if rid not in first or rid not in fin:
            continue
        a = m["request_start_ns"] / 1e9
        tt = r["metrics"]["time_to_first_token"]["value"] / 1e3
        f = fin[rid]
        wait = first[rid] - a
        h = ho.get(rid)
        hms = (h[2] + h[3] + h[4]) / 1e3 if h else 0.0
        rows.append((tt, wait, f[3], hms))
    if rows:
        n = len(rows)
        print(f"AGGPOINT TTFT matched {n}: client mean {S.mean(r[0] for r in rows):.3f} s = wait to first engine call "
              f"{S.mean(r[1] for r in rows):.3f} + engine (chunks + final) {S.mean(r[0] - r[1] - r[3] for r in rows):.3f} "
              f"(of which the final call {S.mean(r[2] for r in rows):.3f}) + hand-off {S.mean(r[3] for r in rows):.3f}; "
              f"p50 / p90 client {q([r[0] for r in rows], .5):.3f} / {q([r[0] for r in rows], .9):.3f}, wait "
              f"{q([r[1] for r in rows], .5):.3f} / {q([r[1] for r in rows], .9):.3f}")
    else:
        print("AGGPOINT TTFT: no request matched by rid")
