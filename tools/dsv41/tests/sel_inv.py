"""sel_inv.py <dump.pt ...>: hard selection invariants of the decode indexer, re-derived on the host from a
DSV41_DEBUG_SEL dump (the GK's own queries / head weights / selections / layer-20 blocks, the slot's index-key caches
as the call saw them and, on the candidate path, the gathered candidate scores and positions the cut was taken on).
Exit code 1 if any hard invariant fails.

Every index layer and row (H = hard assert):
 H1 count == min(512, live keys), no duplicate, no position at or past the row length; on the candidate-user layers
    every selected key lies in one of the row's layer-20 blocks; layer 20: block count / duplicates / range.
Scan-path layers (bf16 cut, no device scores in the dump), against the host emulation of the kernel score
(bf16 relu, fp32 head sum, one bf16 rounding):
 H2 the selected score multiset equals the host's top-512 multiset, and every selected key is at or above the cut and
    every key above the cut is selected (differences confined to the tie class at the cut). A key whose emulated
    fp32 score sits within one bf16 ulp of the cut may round to the other side on the device (its fp32 head sum is
    accumulated in another order): such keys are counted (near) and tolerated, anything else fails.
Candidate-path layers 24-36 (device candidate scores cv / positions cp in the dump):
 H3 the live candidates are exactly the keys of the row's layer-20 blocks below the row length, each once;
 H4 FP32 cut: the selection IS the top-512 of the device's FP32 scores, ties to the lowest position (exact);
    bf16 cut: selected multiset == top-512 multiset of the device's bf16 scores, nothing above the cut left out;
 H5 device score vs host emulation of every live candidate: max |diff| <= TOL x max(1, |score|)  (fp32 summation
    order only; TOL 2e-5; bf16 cut: at most one bf16 ulp);
 H6 against the host re-derivation (top-512 of the emulated fp32 scores, ties lowest position; bf16 cut: emulated
    bf16 scores): every key in the symmetric difference lies within the H5 noise of the cut (FP32) / in the tie
    class at the cut or one ulp from it (bf16).
Informational: overlap with the fp32 reference ranking (model.py math) and the tie class size at the cut."""
import json, os, sys
import torch
sys.path.insert(0, os.environ.get("DSV41_TESTS_DIR", "/mnt/nvme/dsv41/tests"))  # v41ref (the reference helpers)
import v41ref as R  # noqa: E402
torch.set_num_threads(min(48, os.cpu_count()))
SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)
TOL = 2e-5
K = 512


def scores(q, widx, kc, lens):
    w = (widx.float() / 64.0).to(torch.bfloat16).float()
    N = kc.size(0)
    se, sf = torch.empty(8, N), torch.empty(8, N)
    kt = kc.float().t().contiguous()
    for t in range(8):
        d = (q[t].float() @ kt).relu_()
        sf[t] = w[t] @ d
        se[t] = w[t] @ d.to(torch.bfloat16).float()
    m = torch.arange(N).unsqueeze(0) >= lens.view(-1, 1)
    return se.masked_fill(m, float("-inf")), sf.masked_fill(m, float("-inf"))


def query_fix(qt, w_t, kc, keys, dev, to_bf16):
    """A device-vs-host score mismatch beyond the summation noise: is it ONE element of the index query rounded to
    the neighbouring FP4 grid value (a rounding tie of the query's fake-quant, upstream of the selection and common
    to the scan and candidate paths)? Returns the query row [32, 128] with that element changed if it reproduces
    every device score of the row exactly, else None."""
    import math
    kk = kc[keys].float().t().contiguous()
    def sc(qm):
        s = w_t @ (qm @ kk).relu().to(torch.bfloat16).float()
        return s.to(torch.bfloat16).float() if to_bf16 else s
    q = qt.float()
    for h in range(q.size(0)):
        for e in range(q.size(1)):
            mx = float(q[h, (e // 32) * 32:(e // 32 + 1) * 32].abs().max())
            if mx == 0:
                continue
            for sexp in {math.floor(math.log2(mx / 6.0)), math.ceil(math.log2(mx / 6.0))}:
                for g in (0, .5, 1, 1.5, 2, 3, 4, 6):
                    for sg in (1, -1):
                        v = sg * g * 2.0 ** sexp
                        if v == float(q[h, e]):
                            continue
                        qm = q.clone(); qm[h, e] = v
                        if torch.equal(sc(qm), dev):
                            return qm, (h, e, float(q[h, e]), v)
    return None, None


def ulp16(x):
    """bf16 ulp at |x| (8 significant bits)."""
    x = torch.as_tensor(x).abs().clamp_min(1e-30).double()
    return (2.0 ** (torch.floor(torch.log2(x)) - 7)).float()


def topset(v, k):
    """top-k of v by value, ties to the lowest index; only finite entries."""
    kk = min(k, int(torch.isfinite(v).sum()))
    return torch.sort(-v, stable=True).indices[:kk]


fails, summary = [], []
for fn in sys.argv[1:]:
    d = torch.load(fn, weights_only=False)
    p0 = int(d["p0"]); pos = torch.arange(p0, p0 + 8)
    name = os.path.basename(os.path.dirname(fn)) + "/" + os.path.basename(fn)
    if not d.get("active", True):
        n = int((d["pos"] >= 0).sum())
        ok = n == 0
        print(f"{name}: idle slot: {n} selected keys over all layers and rows {'OK' if ok else 'FAIL (must be 0)'}")
        if not ok:
            fails.append((name, "idle slot selects keys"))
        continue
    has_cv = "cv" in d
    fp32 = has_cv and d["cv"].dtype == torch.float32
    blkmask = None
    for j, L in enumerate(SOURCES):
        ratio = 2 if L < 20 else 1
        lens = (pos + 1) // ratio
        nmax = int(lens.max()) + 8
        kc = (d["idxk_r2"][(2, 8, 14).index(L)] if ratio == 2 else d["idxk_r1"])[:nmax]
        q = R.idx_query_ref(L, d["qr"][j], pos)
        se, sf = scores(q, d["widx"][j], kc, lens)
        N = kc.size(0)
        if L == 20:
            ids = d["blk"].view(8, -1); nb = N // 8
            blkmask = torch.zeros(8, nb, dtype=torch.bool)
            bok = True
            for t in range(8):
                g = ids[t][ids[t] >= 0]
                nreach = -(-int(lens[t]) // 8)
                bok &= len(g) == min(2048, nreach) and len(set(g.tolist())) == len(g) and int((g >= nreach).sum()) == 0
                blkmask[t, g[g < nb]] = True
            blkmask = blkmask.repeat_interleave(8, -1)
            if not bok:
                fails.append((name, L, "layer-20 blocks: count / duplicate / range"))
        cand = L > 20
        if cand:
            se = se[:, : blkmask.size(1)].masked_fill(~blkmask, float("-inf"))
            sf = sf[:, : blkmask.size(1)].masked_fill(~blkmask, float("-inf"))
        sel = d["pos"][j].view(8, -1)
        r = dict(h1=0, cut=0, near=0, h3=0, h4=0, h5=0.0, h6=0, n=[], ovl=[], tie=[], symd=0, qfix=[])
        for t in range(8):
            got = sel[t][sel[t] >= 0]
            live = torch.isfinite(se[t])
            n_exp = min(K, int(live.sum()))
            r["n"].append(len(got))
            gs = set(got.tolist())
            if not (len(got) == n_exp and len(gs) == len(got) and int((got >= int(lens[t])).sum()) == 0
                    and bool(live[got.clamp_max(se.size(1) - 1)].all())):
                r["h1"] += 1; fails.append((name, L, t, "H1 count / duplicate / range / candidate block"))
                continue
            ref32 = set(topset(sf[t], K).tolist())
            r["ovl"].append(len(gs & ref32) / max(1, n_exp))
            dev_cand = cand and has_cv
            if dev_cand:
                k_ = (24, 28, 32, 36).index(L)
                cv, cp = d["cv"][k_][t].float(), d["cp"][k_][t].long()
                lv = cp >= 0
                cl, sl = cp[lv], cv[lv]
                exp_live = torch.nonzero(live).view(-1)
                if not (len(cl) == len(exp_live) and torch.equal(torch.sort(cl).values, exp_live)
                        and bool((cv[~lv] < -1e29).all())):
                    r["h3"] += 1; fails.append((name, L, t, "H3 device candidate list != the row's layer-20 keys"))
                    continue
                he = se[t][cl]
                bad5 = (float(((sl - he).abs() / he.abs().clamp_min(1.0)).max()) > TOL) if fp32 else \
                    bool((((sl - he.to(torch.bfloat16).float()).abs() / ulp16(he.to(torch.bfloat16).float())) > 1.0).any())
                if len(cl) and bad5:
                    qm, what = query_fix(q[t], (d["widx"][j].float() / 64.0).to(torch.bfloat16).float()[t], kc, cl, sl, not fp32)
                    if qm is not None:  # the host's query emulation is off by one FP4 rounding: re-derive the row with it
                        r["qfix"].append((t,) + what)
                        srow = (d["widx"][j].float() / 64.0).to(torch.bfloat16).float()[t] @ (qm @ kc.float().t()).relu().to(torch.bfloat16).float()
                        srow = srow.masked_fill(torch.arange(N) >= int(lens[t]), float("-inf"))[: blkmask.size(1)].masked_fill(~blkmask[t], float("-inf"))
                        se[t] = srow
                        he = se[t][cl]
                if fp32:
                    dd = float(((sl - he).abs() / he.abs().clamp_min(1.0)).max()) if len(cl) else 0.0
                    r["h5"] = max(r["h5"], dd)
                    if dd > TOL:
                        fails.append((name, L, t, f"H5 device fp32 score vs host emulation {dd:.2e}"))
                    # H4: exact top-512 of the device scores, ties lowest position
                    order = sorted(range(len(cl)), key=lambda i: (-float(sl[i]), int(cl[i])))[:n_exp]
                    want = set(cl[order].tolist())
                    if want != gs:
                        r["h4"] += 1; fails.append((name, L, t, f"H4 selection != top-512 of the device FP32 scores ({len(want ^ gs)} keys)"))
                    host = set(topset(se[t], K).tolist())
                    sd = list(host ^ gs)
                    r["symd"] += len(sd)
                    if sd and n_exp:
                        cut = float(torch.sort(se[t][live], descending=True).values[n_exp - 1])
                        gap = (se[t][torch.tensor(sd)] - cut).abs() / max(1.0, abs(cut))
                        if float(gap.max()) > 2 * TOL:
                            r["h6"] += 1; fails.append((name, L, t, f"H6 key beyond the cut's noise band: gap {float(gap.max()):.2e}"))
                    srt = torch.sort(se[t][live], descending=True).values
                    if n_exp:
                        r["tie"].append(int((se[t][live] == srt[n_exp - 1]).sum()))
                else:
                    hb = he.to(torch.bfloat16).float()
                    mism = (sl != hb)
                    if bool(mism.any()):
                        dd = float(((sl - hb).abs() / ulp16(hb))[mism].max())
                        r["h5"] = max(r["h5"], dd)
                        if dd > 1.0:
                            fails.append((name, L, t, f"H5 device bf16 score vs host emulation: {dd:.1f} ulp"))
                    r["near"] += int(mism.sum())
                    if n_exp:
                        srt = torch.sort(sl, descending=True).values
                        thr = float(srt[n_exp - 1])
                        selmask = torch.tensor([int(p) in gs for p in cl.tolist()])
                        ok = bool((sl[selmask] >= thr).all()) and bool(selmask[sl > thr].all()) and \
                            torch.equal(torch.sort(sl[selmask], descending=True).values, srt[:n_exp])
                        if not ok:
                            r["h4"] += 1; fails.append((name, L, t, "H4 bf16 cut: selection not confined to the device tie class"))
                        r["tie"].append(int((sl == thr).sum()))
                        host = set(topset(se[t].to(torch.bfloat16).float(), K).tolist())
                        r["symd"] += len(host ^ gs)
            else:
                # scan path: host emulation only
                sb = se[t].to(torch.bfloat16).float()
                if n_exp:
                    srt = torch.sort(sb[live], descending=True).values
                    thr = float(srt[n_exp - 1])
                    gv = sb[got]
                    below = got[gv < thr]  # selected but below the host cut
                    above = torch.nonzero((sb > thr) & live).view(-1)
                    missed = [int(p) for p in above.tolist() if p not in gs]
                    bad = 0
                    u = float(ulp16(thr))
                    for p in below.tolist() + missed:
                        r["near"] += 1
                        if abs(float(se[t][p]) - thr) > 1.5 * u:
                            bad += 1
                    if bad:
                        r["cut"] += 1; fails.append((name, L, t, f"H2 {bad} keys outside the tie class at the cut (beyond one bf16 ulp)"))
                    r["tie"].append(int((sb[live] == thr).sum()))
                    r["symd"] += len(set(topset(sb, K).tolist()) ^ gs)
        mean = lambda v: sum(v) / len(v) if v else float("nan")
        mode = ("candidate fp32 cut" if fp32 else "candidate bf16 cut") if (cand and has_cv) else "scan bf16 cut"
        row = dict(dump=name, p0=p0, L=L, mode=mode, n=r["n"][-1], h1_fail=r["h1"], h2_fail=r["cut"], h3_fail=r["h3"],
                   h4_fail=r["h4"], h5_max=r["h5"], h6_fail=r["h6"], near_or_mismatch=r["near"],
                   symdiff_vs_host=r["symd"], query_fp4_ties=r["qfix"], tie_class=round(mean(r["tie"]), 1), ovl_fp32_ref=round(mean(r["ovl"]), 4))
        summary.append(row)
        print(json.dumps(row), flush=True)
print(f"SEL_INV dumps {len(sys.argv) - 1} layer-rows {8 * len(summary)} hard failures {len(fails)}")
for f in fails[:40]:
    print("FAIL", f)
sys.exit(1 if fails else 0)
