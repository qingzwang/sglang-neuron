"""64-rank stress of the final call (follow-up turns): a few sessions' prefixes are built once, then back-to-back final
calls [S, S + n) with S a page-aligned point near the session's end and n random (one 2048 / 4096 sub-chunk + the tail
+ head each), alternating sessions so P (live pieces, tail segment counts) changes call to call. A log line per LOGN
calls; a hang shows as no new line.  N=4000 torchrun --nproc-per-node 64 tests_cp/stress_tail.py"""
import os
import random
import sys
import time
import traceback

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
os.environ["DSV41CP_STUB"] = "0"
from dsv41pf.dist import Dist  # noqa: E402

D = Dist()
torch = D.torch
try:
    import numpy as np
    from transformers import AutoTokenizer

    from dsv41cp import layout as L
    from dsv41cp.engine import PrefillEngineCP

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL_DIR"])
    base = tok.encode(open(os.path.join(os.environ["DSV41_TESTDATA"], "long.txt")).read(), add_special_tokens=False)
    N = int(os.environ.get("N", "4000")); LOGN = int(os.environ.get("LOGN", "50"))
    LENS = [int(x) for x in os.environ.get("LENS", "60000,130000,210000").split(",")]
    eng = PrefillEngineCP(dist=D, n_layers=40, log=D.log)
    eng.build_stores(1 << 22)
    G = L.GRANULE
    rng = random.Random(int(os.environ.get("SEED", "2")))
    free = list(range(1, eng.pages)); rng.shuffle(free)
    sess = []
    for P0 in LENS:
        ids = []
        while len(ids) < P0 + 8192:
            s = rng.randint(0, len(base) - 2); ids += base[s:s + P0 + 8192 - len(ids)]
        pages = np.asarray([free.pop() for _ in range(-(-(P0 + 8192) // G))], np.int32)
        S, key = 0, f"b{P0}"
        while S < P0:  # the prefix, cold
            n = min(16384, P0 - S)
            eng.prefill_step(ids[S:S + n], None, pages, S, S + n >= P0, key=key, ids_full=ids[:S + n])
            S += n
        eng.release(key)
        sess.append((P0, ids, pages))
    D.log(f"STRESS prefixes built {LENS}")
    t0 = time.time()
    if os.environ.get("TAILONLY", "0") == "1":  # tail + head only: replay captured tail calls (no encoder chunk)
        from dsv41cp import tail as T
        caps, real = [], T.run_tail

        def cap_tail(*a, **k):
            caps.append((a, k)); return real(*a, **k)
        T.run_tail = cap_tail
        for j in range(int(os.environ.get("NCAP", "12"))):  # finals at varied P to capture
            P0, ids, pages = sess[j % len(sess)]
            S = (P0 - rng.randint(0, 6000)) // G * G; n = rng.randint(1, 4000)
            eng.prefill_step(ids[S:S + n], None, pages, S, True, key=f"c{j}", ids_full=ids[:S + n]); eng.release(f"c{j}")
        T.run_tail = real
        b, cb, cp, pc = eng.base, eng.cbuf, eng.ctx_pages, eng.pieces
        D.log(f"STRESS captured {len(caps)} tails")
        for i in range(N):
            a, k = caps[rng.randrange(len(caps))]
            stt = a[8]
            sgt = {kk: stt[kk] for kk in ("lat_ctx", "idx_ctx", "live_pieces", "vcs")}
            b._run(f"cp_tgat_{cp}_{pc}", lambda st_, c1, i1, ob, kb: T.gather_context(
                eng.comm, eng._kern_into(ob, kb), c1, i1, st_, cp, pc, tag="tg")[0][:1],
                sgt, eng.stores["cmp1"], eng.stores["idx1"], cb["comp1"], cb["keys1"])
            res = real(*a, **k)
            b._sync(res["x_last"])  # every rank: without it ranks != 0 queued all N tails in seconds and exited (st5 / st7)
            if eng.rank == 0:
                first = int(b.head.logits(res["x_last"].reshape(-1).cpu().to(torch.bfloat16)).argmax())
            if (i + 1) % LOGN == 0:
                D.log(f"STRESS {i + 1} tails {time.time() - t0:.0f}s first {first if eng.rank == 0 else ''}")
        D.barrier()
        D.log(f"STRESS_DONE {N} tails {time.time() - t0:.0f}s"); sys.stdout.flush(); os._exit(0)
    for i in range(N):
        P0, ids, pages = sess[rng.randrange(len(sess))]
        S = (P0 - rng.randint(0, 6000)) // G * G
        n = rng.randint(1, min(6000, P0 + 8192 - S))
        out = eng.prefill_step(ids[S:S + n], None, pages, S, True, key=f"f{i}", ids_full=ids[:S + n])
        eng.release(f"f{i}")
        if (i + 1) % LOGN == 0:
            D.log(f"STRESS {i + 1} finals {time.time() - t0:.0f}s last P {S + n} first {out.get('first_token')}")
    eng.base._sync(eng.cbuf["keys1"] if eng.cbuf else next(iter(eng.stores.values()))); D.barrier()  # all device work done on every rank before any exits
    D.log(f"STRESS_DONE {N} finals {time.time() - t0:.0f}s")
except Exception:
    traceback.print_exc(); sys.stdout.flush(); os._exit(1)
os._exit(0)
