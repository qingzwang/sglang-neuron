"""DeepSeek-V4.1 decode attention, part C ("core"): sparse attention + grouped LoRA output projection.

Head-split over the chip's 8 lanes: lane l = 2 * (rank in chip) + program owns o_group l = heads 8l .. 8l+7 for all
8 rows of the slot (inference/model.py Attention.forward, kernel.sparse_attn):

    q      = rope(wq_b_l(act_quant(qr)))                      [8 rows, 8 heads, 512]
    keys   = window ring (136 slots, per-row additive mask) + 512 compressed keys per row (indexer positions)
    o      = softmax_sink(q k^T / sqrt(512)) v   (v = k; sink adds exp(sink - max) to the denominator)
    o      = act_quant(rope^-1(o))                             (FP8 block 32)
    lora_l = o_l @ wo_a_l^T                                    [8, 1024] bf16 (group-local, no exchange)
    part_l = act_quant(lora_l) @ wo_b[:, 1024 l : 1024 (l+1)]^T  [8, 5120] fp32 partial
    out    = sum over lanes: program pair swaps column halves, then a row ReduceScatter over the chip
             -> this rank's 2 rows, this program's column half (lane-owned rows in shared HBM)

Compressed keys of a row are gathered key-major by one batched indirect DMA (offsets offs[p, c] = L[c*128 + p]);
the gather flattens its offset tile column-major and walks the destination row-major per partition, so tile
(p', c') holds L[p'*4 + c'] and the validity mask is loaded in that order. Invalid slots (-1) are clamped to row 0
and masked in the score.
"""



import nki.isa as nisa
import nki.language as nl
import nki.collectives as ncc
from nki.collectives import ReplicaGroup

from . import fq

P_MAX = 128
ROWS = 8
# The row loop's (DSV41_ATTN_ROWLANE=0) 8 gathered compressed-key tiles of a layer are slices of ONE tensor instead of
# 8 tiles: 1 entry of the DGE's address table a layer instead of 8 (see moe_sparse.py: past entry ~136 every indirect
# gather is issued 4-7 us late). Same instructions and values otherwise. (The rows-over-lanes core gathers one tile.)
T_SHARD = 2
H = 5120
QL = 1280
HD = 512
RD = 64
NH_LANE = 8
OL = 1024  # o_lora_rank
TOPK = 512
WIN = 136
BIG = 1.0e30
_DMA = {"dge_mode": nisa.dge_mode.none}
_PIPE_OUT = 23
# DSV41_ATTN_ROWLANE (dsv41_gk; needs DSV41_ATTN_NOAQ): the rows-over-lanes sparse core (_rl_pre / _rl_core)
_PIPE_RLQ, _PIPE_RLO = 26, 27
# The source of the core's two chip all-gathers: the rank's two programs swap halves through an SBUF sendrecv and BOTH
# write the same full bytes (the form of the index candidates and the drafter's arg-max).
# debug only (DSV41_DBG_OOB_SKIP=1): the compressed-key gather skips out-of-range offsets instead of faulting, so a
# call with a bad selection completes and its DSV41_DEBUG_SEL dumps can be inspected (never in serving)
_OOB_DBG = {"oob_mode": nisa.oob_mode.skip} if __import__("os").environ.get("DSV41_DBG_OOB_SKIP") == "1" else {}
# debug only (DSV41_ATTN_DBG_PERM=1): the 512 slots of every sparse layer's selection are attended in a fixed
# pseudo-random order (the same on every rank, row and layer) instead of the indexer's order. The selected SET is
# untouched; only the softmax denominator's and P V's summation order changes (the control experiment for a
# selection path that returns the same keys in another order; DSV41_ATTN_DBG_PERM_FROM=24 confines it to the layers
# whose order the candidate path changes). Never in serving.
_DBG_PERM = __import__("os").environ.get("DSV41_ATTN_DBG_PERM", "0") == "1"
_DBG_PERM_FROM = int(__import__("os").environ.get("DSV41_ATTN_DBG_PERM_FROM", "0"))  # ... only from this layer on
DBG_O_OUT = [None]  # debug (the GK's debug_trace): (fp32 [L, 8, 4096], bf16 [L, 8, 4096]) shared HBM for o pre / post FP8
DBG_O_L = [0]  # ... the layer being traced


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _transpose_into(dst_ps, src_sb, rows: int, cols: int):
    """dst_ps [cols, rows] <- src_sb [rows, cols] (cols <= 128) on the PE."""
    nisa.nc_transpose(dst=dst_ps[0:cols, 0:rows], data=src_sb[0:rows, 0:cols])


def _scale_rows(s_hbm: nl.NkiTensor, n: int):
    """DSV41_ATTN_FP8: an output-column scale row [n] fp32 HBM broadcast to the 8 rows [8, n] SBUF."""
    t = _sb((ROWS, n))
    nisa.dma_copy(dst=t, src=s_hbm.ap(pattern=[[0, ROWS], [1, n]]), **_DMA)
    return t


def _evac(dst, ps, sc, cols):
    """PSUM -> SBUF; with FP8 weights times the column scales (powers of two: exact)."""
    if sc is None:
        nisa.tensor_copy(dst=dst, src=ps)
    else:
        nisa.tensor_tensor(dst=dst, data1=ps, data2=sc[0:ROWS, cols], op=nl.multiply)


_HOOK_MM = [None]  # trace time: the last matmul emitted before _q_proj calls its hook (the hook's ordering anchor)


def _q_proj(qr: nl.NkiTensor, wq_b: nl.NkiTensor, cos_q, sin_q, w_pre=None, w_s=None, noaq=False, hook=None,
            w_tile=None):
    """q [8 rows, 8 heads, 512] bf16 SBUF = rope(wq_b(act_quant(qr))). wq_b [128, 10, 4096] bf16 HBM.
    noaq (DSV41_ATTN_NOAQ): wq_b on qr itself. hook (DSV41_ATTN_ROWLANE): a generator of independent work, one
    piece emitted after each matmul group (the core's loads, ordered on the matmuls), the rest after the last."""
    KQ = QL // P_MAX
    xq = qr if noaq else fq.fq_fp8_block(qr, 32)
    pst = nl.ndarray((P_MAX, KQ, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for c in range(KQ):
        nisa.nc_transpose(dst=pst[0:P_MAX, c, 0:ROWS], data=xq[0:ROWS, c * P_MAX:(c + 1) * P_MAX])
    xt = _sb((P_MAX, KQ, ROWS), nl.bfloat16)
    nisa.tensor_copy(dst=xt, src=pst)
    if w_tile is not None:  # DSV41_ATTN_ROWLANE: loaded by the caller (first entry of the core's load queue)
        w = w_tile
    elif w_pre is not None:  # perf: prefetched
        assert w_s is None, "FP8 attention weights: no prefetch path"
        w = w_pre
    else:
        w = _sb((P_MAX, KQ, NH_LANE * HD), nl.float8_e4m3 if w_s is not None else nl.bfloat16)
        nisa.dma_copy(dst=w, src=wq_b, **_DMA)
    sc = _scale_rows(w_s, NH_LANE * HD) if w_s is not None else None
    q = _sb((ROWS, NH_LANE, HD), nl.bfloat16)
    qf = q.reshape((ROWS, NH_LANE * HD))
    for n in range(NH_LANE * HD // 512):
        ps = nl.ndarray((ROWS, 512), dtype=nl.float32, buffer=nl.psum)
        for c in range(KQ):
            mm = nisa.nc_matmul(dst=ps, stationary=xt[0:P_MAX, c, 0:ROWS], moving=w[0:P_MAX, c, n * 512:(n + 1) * 512],
                                accumulate=(c > 0))
        if hook is not None:
            _HOOK_MM[0] = mm
            next(hook, None)
        _evac(qf[0:ROWS, n * 512:(n + 1) * 512], ps, sc, slice(n * 512, (n + 1) * 512))
    if hook is not None:
        for _ in hook:
            pass
    fq.rope_tail(q, cos_q, sin_q, RD)
    return q


def _key_major_to_kt(k_sb, ntiles: int, nkeys_last: int = P_MAX):
    """k_sb [128 keys, ntiles, 512] bf16 -> K^T [128 dims, 4 chunks, ntiles*128 keys] bf16 SBUF."""
    kt = _sb((P_MAX, HD // P_MAX, ntiles * P_MAX), nl.bfloat16)
    for tl in range(ntiles):
        nk = nkeys_last if tl == ntiles - 1 else P_MAX
        ps = nl.ndarray((P_MAX, HD // P_MAX, P_MAX), dtype=nl.bfloat16, buffer=nl.psum)
        for d in range(HD // P_MAX):
            nisa.nc_transpose(dst=ps[0:P_MAX, d, 0:nk], data=k_sb[0:nk, tl, d * P_MAX:(d + 1) * P_MAX])
        nisa.tensor_copy(dst=kt[0:P_MAX, 0:HD // P_MAX, tl * P_MAX:tl * P_MAX + nk], src=ps[0:P_MAX, 0:HD // P_MAX, 0:nk])
    return kt


def _perm_slots(offs):
    """DSV41_ATTN_DBG_PERM: offs [128, 8, 4] int32 SBUF (slot s = 4 p + i of row t at [p, t, i]) -> the same slots in
    the order s -> pi(s), pi = a fixed bijection of 0..511 (affine, xor-shift, affine: mixes partitions and tiles)."""
    nt = TOPK // P_MAX
    st = _sb((P_MAX, nt, ROWS), nl.int32)  # slot-major [p, i, t]
    nisa.tensor_copy(dst=st.reshape((P_MAX, nt * ROWS)).ap(
        pattern=[[nt * ROWS, P_MAX], [1, ROWS], [ROWS, nt]], offset=0), src=offs)
    rows = nl.ndarray((TOPK, ROWS), dtype=nl.int32, buffer=nl.private_hbm)  # row s = 4 p + i: the slot's 8 entries
    nisa.dma_copy(dst=rows.reshape((P_MAX, nt, ROWS)), src=st, **_DMA)
    pi = _sb((P_MAX, nt), nl.int32)
    nisa.iota(dst=pi, pattern=[[1, nt]], offset=0, channel_multiplier=nt)
    nisa.tensor_scalar(dst=pi, data=pi, op0=nl.multiply, operand0=197, op1=nl.add, operand1=101)
    nisa.tensor_scalar(dst=pi, data=pi, op0=nl.bitwise_and, operand0=TOPK - 1)
    sh = _sb((P_MAX, nt), nl.int32)
    nisa.tensor_scalar(dst=sh, data=pi, op0=nl.right_shift, operand0=4)
    nisa.tensor_tensor(dst=pi, data1=pi, data2=sh, op=nl.bitwise_xor)
    nisa.tensor_scalar(dst=pi, data=pi, op0=nl.multiply, operand0=93, op1=nl.add, operand1=7)
    nisa.tensor_scalar(dst=pi, data=pi, op0=nl.bitwise_and, operand0=TOPK - 1)
    pu = _sb((P_MAX, nt), nl.uint32)
    nisa.tensor_copy(dst=pu, src=pi)
    g = _sb((P_MAX, nt, ROWS), nl.int32)
    nisa.dma_copy(dst=g, src=rows.ap(pattern=[[ROWS, TOPK], [1, ROWS]], offset=0, vector_offset=pu, indirect_dim=0))
    out = _sb((P_MAX, ROWS, nt), nl.int32)
    nisa.tensor_copy(dst=out.reshape((P_MAX, ROWS * nt)).ap(
        pattern=[[ROWS * nt, P_MAX], [1, nt], [nt, ROWS]], offset=0), src=g)
    return out


def rl_gather_sinks(sinks: nl.NkiTensor, chip_group: ReplicaGroup):
    """DSV41_ATTN_ROWLANE, once a call: every layer's sinks of the chip's 64 heads. sinks [NL, 2, 8] fp32 HBM (this
    rank's two lanes) -> [NL, 64] fp32 private HBM (head = 16 rank + 8 program + h). Chip all-gather shared HBM ->
    shared HBM between core barriers, uint8-typed (an HBM all-gather of 32-bit words is not bit-exact, indexer); both
    programs write the same source bytes, and the reader is a DMA of this program issued after its own collective."""
    from .nk import unique_name
    NL = sinks.shape[0]
    own = nl.ndarray((NL, 2, 4 * NH_LANE), dtype=nl.uint8, buffer=nl.shared_hbm, name=unique_name("attn_rl_sk"))
    nisa.dma_copy(dst=own.view(nl.float32), src=sinks, **_DMA)
    nisa.core_barrier(data=own, cores=(0, 1))
    nb = NL * 2 * 4 * NH_LANE
    allg = nl.ndarray((4, nb), dtype=nl.uint8, buffer=nl.shared_hbm, name=unique_name("attn_rl_skg"))
    ncc.all_gather(srcs=[own.reshape((1, nb))], dsts=[allg], replica_group=chip_group, collective_dim=0)
    nisa.core_barrier(data=allg, cores=(0, 1))
    av = allg.view(nl.float32).reshape((4, NL, 2 * NH_LANE))
    out = nl.ndarray((NL, 8 * NH_LANE), dtype=nl.float32, buffer=nl.private_hbm)
    for k in range(4):
        nisa.dma_copy(dst=out[0:NL, 2 * NH_LANE * k:2 * NH_LANE * (k + 1)], src=av[k], **_DMA)
    return out


def _rl_pre(lane: int, live: int, after, sinks_rl, win_cache, win_mask, cos_q, sin_q, positions_km):
    """Rows over lanes, the loads of lane t = 2 rank + program (< live), which attends row t with the chip's 64 heads
    on 64 partitions: the row's window mask and RoPE, the 64 sinks, the window keys, the row's selection. Emitted
    inside the q projection (its hook), each load waiting (runtime) for ``after``, a wq_b matmul: the core's static
    loads are issued from one in-order queue in which an entry waits for its SBUF region, so a small load that has
    nothing to wait for can end up in front of the wq_b weights and hold them (measured: 14-17 us a layer)."""
    if lane >= live:
        return None
    t = lane
    R64 = 8 * NH_LANE
    from .attn_front import CACHE_FENCE_ON, CACHE_FENCE

    def ld(dst, src):
        d = nisa.dma_copy(dst=dst, src=src, **_DMA)
        if after is not None:
            d.depends_on(after, kind=nisa.dependency.runtime)
        return d

    sg, L = sinks_rl
    sk = _sb((R64, 1))
    ld(sk, sg.ap(pattern=[[1, R64], [1, 1]], offset=R64 * L))
    wm = _sb((R64, WIN))
    ld(wm, win_mask.ap(pattern=[[0, R64], [1, WIN]], offset=WIN * t))
    ct = _sb((R64, RD // 2)); st = _sb((R64, RD // 2))
    ld(ct, cos_q.ap(pattern=[[0, R64], [1, RD // 2]], offset=RD // 2 * t))
    ld(st, sin_q.ap(pattern=[[0, R64], [1, RD // 2]], offset=RD // 2 * t))
    wk = _sb((P_MAX, 2, HD), nl.bfloat16)
    for rd in (ld(wk[0:P_MAX, 0, 0:HD], win_cache[0:P_MAX, 0:HD]),
               ld(wk[0:WIN - P_MAX, 1, 0:HD], win_cache[P_MAX:WIN, 0:HD])):
        if CACHE_FENCE_ON and CACHE_FENCE.get("win") is not None:
            rd.depends_on(CACHE_FENCE["win"], kind=nisa.dependency.runtime)
    pre = dict(t=t, sk=sk, wm=wm, ct=ct, st=st, wk=wk, kg=None, landed=None, gk=None)
    if positions_km is None:
        return pre
    assert not _DBG_PERM, "DSV41_ATTN_DBG_PERM is not built for DSV41_ATTN_ROWLANE"
    ntile = TOPK // P_MAX
    offs = _sb((P_MAX, ntile), nl.int32)
    ld(offs, positions_km[0:P_MAX, t, 0:ntile])
    pre.update(offs=offs, kg=_sb((P_MAX, ntile, HD), nl.bfloat16))
    return pre


def _rl_gather(pre, qr, comp_cache):
    """The row's ONE key gather, issued under the wq_b matmuls. Ordering of this indirect DMA against the chip
    collectives (none in flight across one):
    - after the front's lane all-gather: the gather waits (runtime) for a GpSimd copy that reads qr, the front's
      output (GpSimd issues the gather's descriptors, in order);
    - before the q all-gather: a GpSimd memset waits for the gather's data, and the writes of the q all-gather's
      source wait for that memset (_rl_core), so the collective is issued after the keys have landed."""
    from .attn_front import CACHE_FENCE_ON, CACHE_FENCE
    ntile = TOPK // P_MAX
    nc0 = comp_cache.shape[0] - 1
    offs, kg = pre["offs"], pre["kg"]
    bad = _sb((P_MAX, ntile))
    nisa.tensor_scalar(dst=bad, data=offs, op0=nl.less, operand0=0)
    offf = _sb((P_MAX, ntile))
    nisa.tensor_copy(dst=offf, src=offs)
    # a missing selection (-1) reads the null row Nc (all zeros), as the row loop
    nisa.scalar_tensor_tensor(dst=offf, data=bad, op0=nl.multiply, operand0=float(nc0 + 1), op1=nl.add, operand1=offf)
    offu = _sb((P_MAX, ntile), nl.uint32)
    nisa.tensor_copy(dst=offu, src=offf)
    badb = _sb((P_MAX, ntile), nl.bfloat16)
    nisa.tensor_copy(dst=badb, src=bad)
    after_front = nisa.tensor_copy(dst=_sb((1, 1), nl.bfloat16), src=qr[0:1, 0:1], engine=nisa.engine.gpsimd)
    gk = nisa.dma_copy(
        dst=kg,
        src=comp_cache.ap(pattern=[[HD, TOPK], [1, HD]], offset=0, vector_offset=offu, indirect_dim=0),
        **_OOB_DBG,
    )
    gk.depends_on(after_front, kind=nisa.dependency.runtime)
    if CACHE_FENCE_ON and CACHE_FENCE.get("comp") is not None:
        gk.depends_on(CACHE_FENCE["comp"], kind=nisa.dependency.runtime)
    landed = nisa.memset(dst=_sb((1, 1)), value=0.0, engine=nisa.engine.gpsimd)
    landed.depends_on(gk, kind=nisa.dependency.runtime)
    pre.update(badb=badb, landed=landed, gk=gk)


def _rl_core(q, pre, lane: int, live: int, chip_group: ReplicaGroup, softmax_scale: float, xq_hook=None, xo_hook=None,
             after_q=None):
    """Rows over lanes (DSV41_ATTN_ROWLANE). q [8 rows, 8 heads, 512] bf16 SBUF (this lane's heads, RoPE'd) ->
    oT [128, 32, 8 rows] bf16 SBUF, the wo_a operand (this lane's heads of every row, inverse-RoPE'd; rows >= live: 0).
    Same arithmetic per (row, head) as the row loop: scores, softmax with sink and null-slot correction, PV, inverse
    RoPE; a partition is a head either way (a one-chip bench: bitwise equal on the 8 lanes).

    Two chip all-gathers, both shared HBM -> shared HBM (uint8-typed), each between two core barriers:
      q: every rank's [live rows, 16 heads, 512]; lane t then loads row t's 64 heads (4 DMAs);
      o: every rank's two rows [2, 64 heads, 512]; the lane then loads its 8 heads of the live rows (one DMA a row).
    Completion: the destination's only readers are DMAs of this program, issued after its second core barrier, which
    follows this program's collective on the destination (data dependency): no engine instruction reads a collective's
    destination (study section 34). Lanes >= live (the pad rows' lanes) run no core: they publish their
    heads of q, issue both collectives and load their heads of o."""
    from .nk import unique_name
    prg = nl.program_id(0)
    assert live % 2 == 0 and 0 < live <= ROWS
    R64, KC4, W4 = 8 * NH_LANE, HD // P_MAX, NH_LANE * HD
    run = pre is not None
    has_comp = run and pre["kg"] is not None
    ntile = TOPK // P_MAX
    nk = WIN + (TOPK if has_comp else 0)
    qf = q.reshape((ROWS, W4))
    # ---- what the lane can do before the 64 heads of its row arrive: K^T of the window and of the gathered keys
    if run:
        wk, kg = pre["wk"], pre["kg"]
        wkt = _key_major_to_kt(wk, 2, WIN - P_MAX)
        if has_comp:
            kgt = _key_major_to_kt(kg, ntile)
            ones = _sb((P_MAX, R64), nl.bfloat16)
            nisa.memset(dst=ones, value=1.0)
            cnt_ps = nl.ndarray((R64, ntile), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=cnt_ps, stationary=ones, moving=pre["badb"])
            ninv = _sb((R64, 1))
            nisa.tensor_reduce(dst=ninv, op=nl.add, data=cnt_ps, axis=1, keepdims=True)
    # ---- q exchange
    nbq = live * 2 * W4 * 2
    qsh = nl.ndarray((live, 2, W4 * 2), dtype=nl.uint8, buffer=nl.shared_hbm, name=unique_name("attn_rl_qs"))
    qsv = qsh.view(nl.bfloat16)
    ws = [nisa.dma_copy(dst=qsv[0:live, prg, 0:W4], src=qf[0:live, 0:W4], **_DMA)]
    qrecv = _sb((live, W4), nl.bfloat16)  # the pair's halves: both programs write the full source
    nisa.sendrecv(src=qf[0:live, 0:W4], dst=qrecv, send_to_rank=1 - prg, recv_from_rank=1 - prg, pipe_id=_PIPE_RLQ)
    ws.append(nisa.dma_copy(dst=qsv[0:live, 1 - prg, 0:W4], src=qrecv, **_DMA))
    if has_comp:  # the collective follows these writes: it is issued after the key gather has landed
        for w_ in ws:
            w_.depends_on(pre["landed"], kind=nisa.dependency.runtime)
    nisa.core_barrier(data=qsh, cores=(0, 1))
    qg = nl.ndarray((4, nbq), dtype=nl.uint8, buffer=nl.shared_hbm, name=unique_name("attn_rl_qg"))
    ncc.all_gather(srcs=[qsh.reshape((1, nbq))], dsts=[qg], replica_group=chip_group, collective_dim=0)
    if xq_hook is not None:
        xq_hook()
    nisa.core_barrier(data=qg, cores=(0, 1))
    if run:
        t = pre["t"]
        q64 = _sb((R64, HD), nl.bfloat16)
        qgv = qg.view(nl.bfloat16).reshape((4 * live, 2 * NH_LANE, HD))
        for k in range(4):  # rank k's [program, head] block of row t: heads 16 k .. 16 k + 15
            ws.append(nisa.dma_copy(dst=q64[2 * NH_LANE * k:2 * NH_LANE * (k + 1), 0:HD], src=qgv[k * live + t], **_DMA))
        qps = nl.ndarray((P_MAX, KC4, R64), dtype=nl.bfloat16, buffer=nl.psum)
        for c in range(KC4):
            nisa.nc_transpose(dst=qps[0:P_MAX, c, 0:R64], data=q64[0:R64, c * P_MAX:(c + 1) * P_MAX])
        qt = _sb((P_MAX, KC4, R64), nl.bfloat16)
        nisa.tensor_copy(dst=qt, src=qps)
        s_ps = nl.ndarray((R64, WIN), dtype=nl.float32, buffer=nl.psum)
        for c in range(KC4):
            nisa.nc_matmul(dst=s_ps, stationary=qt[0:P_MAX, c, 0:R64], moving=wkt[0:P_MAX, c, 0:WIN], accumulate=(c > 0))
        s = _sb((R64, nk))
        nisa.scalar_tensor_tensor(dst=s[0:R64, 0:WIN], data=s_ps, op0=nl.multiply, operand0=softmax_scale, op1=nl.add,
                                  operand1=pre["wm"])
        if has_comp:
            c_ps = nl.ndarray((R64, TOPK), dtype=nl.float32, buffer=nl.psum)
            for c in range(KC4):
                nisa.nc_matmul(dst=c_ps, stationary=qt[0:P_MAX, c, 0:R64], moving=kgt[0:P_MAX, c, 0:TOPK],
                               accumulate=(c > 0))
            nisa.tensor_scalar(dst=s[0:R64, WIN:nk], data=c_ps, op0=nl.multiply, operand0=softmax_scale)
        # softmax with sink (as the row loop's _rest, 64 heads)
        m = _sb((R64, 1))
        nisa.tensor_reduce(dst=m, op=nl.maximum, data=s, axis=1, keepdims=True)
        nisa.tensor_scalar(dst=m, data=m, op0=nl.maximum, operand0=-1e30)
        nm = _sb((R64, 1))
        nisa.tensor_scalar(dst=nm, data=m, op0=nl.multiply, operand0=-1.0)
        p = _sb((R64, nk))
        den = _sb((R64, 1))
        nisa.activation(dst=p, op=nl.exp, data=s, bias=nm, reduce_op=nl.add, reduce_res=den)
        es = _sb((R64, 1))
        nisa.activation(dst=es, op=nl.exp, data=pre["sk"], bias=nm)
        nisa.tensor_tensor(dst=den, data1=den, data2=es, op=nl.add)
        if has_comp:
            e0 = _sb((R64, 1))
            nisa.activation(dst=e0, op=nl.exp, data=nm)
            nisa.tensor_tensor(dst=e0, data1=e0, data2=ninv, op=nl.multiply)
            nisa.tensor_tensor(dst=den, data1=den, data2=e0, op=nl.subtract)
        nisa.reciprocal(dst=den, data=den)
        pb = _sb((R64, nk), nl.bfloat16)
        nisa.tensor_copy(dst=pb, src=p)
        tiles = [(0, P_MAX, wk, 0), (P_MAX, WIN - P_MAX, wk, 1)]
        if has_comp:
            tiles += [(WIN + i * P_MAX, P_MAX, kg, i) for i in range(ntile)]
        pt_ps = nl.ndarray((P_MAX, len(tiles), R64), dtype=nl.bfloat16, buffer=nl.psum)
        for i, (k0, kn, src, ti) in enumerate(tiles):
            nisa.nc_transpose(dst=pt_ps[0:kn, i, 0:R64], data=pb[0:R64, k0:k0 + kn])
        pt = _sb((P_MAX, len(tiles), R64), nl.bfloat16)
        nisa.tensor_copy(dst=pt[0:P_MAX, 0:1, 0:R64], src=pt_ps[0:P_MAX, 0:1, 0:R64])
        nisa.tensor_copy(dst=pt[0:WIN - P_MAX, 1:2, 0:R64], src=pt_ps[0:WIN - P_MAX, 1:2, 0:R64])
        if has_comp:
            nisa.tensor_copy(dst=pt[0:P_MAX, 2:len(tiles), 0:R64], src=pt_ps[0:P_MAX, 2:len(tiles), 0:R64])
        o_ps = nl.ndarray((R64, HD), dtype=nl.float32, buffer=nl.psum)
        for i, (k0, kn, src, ti) in enumerate(tiles):
            nisa.nc_matmul(dst=o_ps, stationary=pt[0:kn, i, 0:R64], moving=src[0:kn, ti, 0:HD], accumulate=(i > 0))
        o64 = _sb((R64, HD), nl.bfloat16)
        nisa.tensor_scalar(dst=o64, data=o_ps, op0=nl.multiply, operand0=den)
        fq.rope_tail(o64, pre["ct"], pre["st"], RD, inverse=True)
    if after_q is not None:  # the last DMA of this lane's q exchange (the caller's wo_b load waits for it)
        after_q["after_q"] = ws[-1]
    # ---- o exchange: partition 8 t' + h of om = row t', this lane's head h
    nbo = 2 * R64 * HD * 2
    osh = nl.ndarray((2, R64, HD * 2), dtype=nl.uint8, buffer=nl.shared_hbm, name=unique_name("attn_rl_os"))
    if run:
        osv = osh.view(nl.bfloat16)
        nisa.dma_copy(dst=osv[prg], src=o64, **_DMA)
        orecv = _sb((R64, HD), nl.bfloat16)
        nisa.sendrecv(src=o64, dst=orecv, send_to_rank=1 - prg, recv_from_rank=1 - prg, pipe_id=_PIPE_RLO)
        nisa.dma_copy(dst=osv[1 - prg], src=orecv, **_DMA)
    nisa.core_barrier(data=osh, cores=(0, 1))
    og = nl.ndarray((4, nbo), dtype=nl.uint8, buffer=nl.shared_hbm, name=unique_name("attn_rl_og"))
    ncc.all_gather(srcs=[osh.reshape((1, nbo))], dsts=[og], replica_group=chip_group, collective_dim=0)
    if xo_hook is not None:
        xo_hook()
    nisa.core_barrier(data=og, cores=(0, 1))
    om = _sb((R64, HD), nl.bfloat16)
    if live < ROWS:  # the pad rows: attention output 0, as the row loop (whole tile: a 16-partition access cannot
        nisa.memset(dst=om, value=0.0)  # start at partition 48; the live rows' loads below overwrite theirs)
    ogv = og.view(nl.bfloat16).reshape((ROWS, R64, HD))
    for t2 in range(live):
        nisa.dma_copy(dst=om[NH_LANE * t2:NH_LANE * (t2 + 1), 0:HD],
                      src=ogv[t2, NH_LANE * lane:NH_LANE * (lane + 1), 0:HD], **_DMA)
    tq = nl.ndarray((P_MAX, KC4, ROWS, NH_LANE), dtype=nl.bfloat16, buffer=nl.psum)
    for c in range(KC4):
        nisa.nc_transpose(dst=tq.reshape((P_MAX, KC4, R64))[0:P_MAX, c, 0:R64], data=om[0:R64, c * P_MAX:(c + 1) * P_MAX])
    oT = _sb((P_MAX, NH_LANE * KC4, ROWS), nl.bfloat16)  # oT[d, h * 4 + c, t] = tq[d, c, t, h]
    nisa.tensor_copy(dst=oT.reshape((P_MAX, NH_LANE * KC4 * ROWS)).ap(
        pattern=[[NH_LANE * KC4 * ROWS, P_MAX], [ROWS, KC4], [1, ROWS], [KC4 * ROWS, NH_LANE]], offset=0), src=tq)
    return oT


def attn_core(
    qr: nl.NkiTensor,  # [8, 1280] bf16 SBUF (front)
    cos_q: nl.NkiTensor, sin_q: nl.NkiTensor,  # [8, 32] fp32 HBM: the rows' RoPE
    wq_b: nl.NkiTensor,  # [2, 128, 10, 4096] bf16 HBM (this rank's two lanes)
    sinks: nl.NkiTensor,  # [2, 8] fp32 HBM (this rank's two lanes' heads)
    win_cache: nl.NkiTensor,  # [136, 512] bf16 HBM
    win_mask: nl.NkiTensor,  # [8, 136] fp32 HBM additive (0 visible, -BIG not)
    wo_a: nl.NkiTensor,  # [2, 128, 32, 1024] bf16 HBM (k = head*512 + d)
    wo_b: nl.NkiTensor,  # [2, 128, 8, 5120] bf16 HBM (k = lora dim of the lane's group)
    out_rows: nl.NkiTensor,  # [2, 5120] bf16 shared HBM (written: this rank's rows, lane-owned halves)
    chip_group: ReplicaGroup,
    softmax_scale: float,
    comp_cache: nl.NkiTensor = None,  # [Nc + 1, 512] bf16 HBM; row Nc is all zeros (the null key)
    positions_km: nl.NkiTensor = None,  # [128, 8, 4] int32 HBM: row t's 512 selected keys key-major (-1 none)
    rs_hook=None,  # perf: callable emitted right after the out ReduceScatter trigger (independent work fills its wait)
    row_hook=None,  # perf: callable emitted after each row's attention (independent background work)
    wq_pre=None,  # perf: this lane's wq_b [128, 10, 4096] already in SBUF (prefetched)
    wq_b_s=None, wo_a_s=None, wo_b_s=None,  # DSV41_ATTN_FP8: [2, N] fp32 output-column scales (weights = e4m3 codes)
    noaq: bool = False,  # DSV41_ATTN_NOAQ: no FP8 activation fake-quant of qr, o, lora (W8A16 on the bf16 values)
    live_rows: int = ROWS,  # DSV41_ATTN_ROW6: rows scored / attended (the rest: o = 0, their keys are never read)
    rowlane=None,  # DSV41_ATTN_ROWLANE: dict(lane, sinks = (rl_gather_sinks' tensor, layer), xq_hook, xo_hook): the
    # rows-over-lanes core (_rl_pre / _rl_core) instead of the row loop
):
    prg = nl.program_id(0)
    KA, KB = NH_LANE * HD // P_MAX, OL // P_MAX  # 32, 8

    def _load_wa(after):
        wa = _sb((P_MAX, KA, OL), nl.float8_e4m3 if wo_a_s is not None else nl.bfloat16)
        nisa.dma_copy(dst=wa, src=wo_a[prg], **_DMA).depends_on(after, kind=nisa.dependency.runtime)
        return wa, (_scale_rows(wo_a_s[prg], OL) if wo_a_s is not None else None)

    def _load_wb(after):
        wb = _sb((P_MAX, KB, H), nl.float8_e4m3 if wo_b_s is not None else nl.bfloat16)
        nisa.dma_copy(dst=wb, src=wo_b[prg], **_DMA).depends_on(after, kind=nisa.dependency.runtime)
        return wb, (_scale_rows(wo_b_s[prg], H) if wo_b_s is not None else None)

    w_early = None  # rows over lanes: (wa, sca, wb, scb) loaded by the hook below
    q_hook = None
    cq = _sb((ROWS, RD // 2)); sq = _sb((ROWS, RD // 2))
    wq_tile = None
    if rowlane is not None:
        # The order of the core's loads is set by dependencies, not by emission (the compiler orders the load queue),
        # so that no weight load holds the wq_b weights or is in flight over the small transfers of the front and of
        # the two exchanges (all share the DMA rings: with wo_a / wo_b streaming, the q sendrecv and source writes took
        # 25 us instead of 3): the wq_b tile first; after the first wq_b matmul group the q RoPE rows, the lane's small
        # loads and the wo_a tile; two groups later the key gather; the wo_b tile after the q exchange's last transfer
        # of this lane (_rl_core: the row's q loads, or the source writes on a lane without a row).
        assert noaq, "DSV41_ATTN_ROWLANE needs DSV41_ATTN_NOAQ (the o act-quant of the 64-head form is not built)"
        if wq_pre is None:
            wq_tile = _sb((P_MAX, QL // P_MAX, NH_LANE * HD), nl.float8_e4m3 if wq_b_s is not None else nl.bfloat16)
            nisa.dma_copy(dst=wq_tile, src=wq_b[prg], **_DMA)
        rl = {}

        def _rl_gen():
            mm0 = _HOOK_MM[0]
            for dst_, src_ in ((cq, cos_q), (sq, sin_q)):
                nisa.dma_copy(dst=dst_, src=src_, **_DMA).depends_on(mm0, kind=nisa.dependency.runtime)
            pre = _rl_pre(rowlane["lane"], live_rows, mm0, rowlane["sinks"], win_cache, win_mask, cos_q, sin_q,
                          positions_km)
            yield
            yield
            if pre is not None and pre["kg"] is not None:
                _rl_gather(pre, qr, comp_cache)
            rl.update(pre=pre, wa=_load_wa(mm0))
            yield

        q_hook = _rl_gen()
    else:
        nisa.dma_copy(dst=cq, src=cos_q, **_DMA)
        nisa.dma_copy(dst=sq, src=sin_q, **_DMA)
    q = _q_proj(qr, wq_b[prg], cq, sq, w_pre=wq_pre, w_s=wq_b_s[prg] if wq_b_s is not None else None, noaq=noaq,
                hook=q_hook, w_tile=wq_tile)
    if rowlane is not None:
        rl_pre = rl["pre"]
    if rowlane is not None:
        oT = _rl_core(q, rl_pre, rowlane["lane"], live_rows, chip_group, softmax_scale,
                      xq_hook=rowlane.get("xq_hook"), xo_hook=rowlane.get("xo_hook"), after_q=rl)
        w_early = rl["wa"] + _load_wb(rl["after_q"])
        if rowlane.get("a_hook") is not None:  # mixer pieces under the wo_a matmuls (the PE's phase)
            rowlane["a_hook"]()
    else:
        # q^T per row: qt[d, t, c, h] = q[t, h, c*128 + d]
        qt = _sb((P_MAX, ROWS, HD // P_MAX, NH_LANE), nl.bfloat16)
        qps = nl.ndarray((P_MAX, NH_LANE, HD // P_MAX, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
        for h in range(NH_LANE):
            for c in range(HD // P_MAX):
                nisa.nc_transpose(dst=qps[0:P_MAX, h, c, 0:ROWS], data=q[0:ROWS, h, c * P_MAX:(c + 1) * P_MAX])
        # one permuted evacuation: qt[d, t, c, h] = qps[d, h, c, t]
        nisa.tensor_copy(dst=qt.reshape((P_MAX, ROWS * (HD // P_MAX) * NH_LANE)).ap(
            pattern=[[ROWS * (HD // P_MAX) * NH_LANE, P_MAX], [1, NH_LANE], [NH_LANE, HD // P_MAX],
                     [(HD // P_MAX) * NH_LANE, ROWS]], offset=0), src=qps)
        sk = _sb((NH_LANE, 1))
        nisa.dma_copy(dst=sk, src=sinks[prg].reshape((NH_LANE, 1)), **_DMA)
        # window keys: key-major [128, 2, 512] (slots 0..127, 128..135) and K^T
        wk = _sb((P_MAX, 2, HD), nl.bfloat16)
        from .attn_front import CACHE_FENCE_ON, CACHE_FENCE
        for rd in (nisa.dma_copy(dst=wk[0:P_MAX, 0, 0:HD], src=win_cache[0:P_MAX, 0:HD], **_DMA),
                   nisa.dma_copy(dst=wk[0:WIN - P_MAX, 1, 0:HD], src=win_cache[P_MAX:WIN, 0:HD], **_DMA)):
            if CACHE_FENCE_ON and CACHE_FENCE.get("win") is not None:
                rd.depends_on(CACHE_FENCE["win"], kind=nisa.dependency.runtime)
        wkt = _key_major_to_kt(wk, 2, WIN - P_MAX)
        # every row's window mask on the 8 head partitions, one DMA
        wmr = _sb((NH_LANE, ROWS, WIN))
        nisa.dma_copy(dst=wmr, src=win_mask.ap(pattern=[[0, NH_LANE], [WIN, ROWS], [1, WIN]], offset=0), **_DMA)
        has_comp = positions_km is not None
        ntile = TOPK // P_MAX
        if has_comp:
            # gather offsets; a missing selection (-1) reads the null row Nc (all zeros: score 0, value 0), whose
            # exp(0 - max) the denominator then subtracts exactly (no score mask needed, any slot order is fine)
            nc0 = comp_cache.shape[0] - 1
            offs = _sb((P_MAX, ROWS, ntile), nl.int32)
            nisa.dma_copy(dst=offs, src=positions_km, **_DMA)
            if _DBG_PERM and DBG_O_L[0] >= _DBG_PERM_FROM:
                offs = _perm_slots(offs)
            bad = _sb((P_MAX, ROWS, ntile))
            nisa.tensor_scalar(dst=bad, data=offs, op0=nl.less, operand0=0)
            offf = _sb((P_MAX, ROWS, ntile))
            nisa.tensor_copy(dst=offf, src=offs)
            # off = off + bad * (nc0 + 1)  (-1 -> nc0)
            nisa.scalar_tensor_tensor(dst=offf, data=bad, op0=nl.multiply, operand0=float(nc0 + 1), op1=nl.add,
                                      operand1=offf)
            offu = _sb((P_MAX, ROWS, ntile), nl.uint32)
            nisa.tensor_copy(dst=offu, src=offf)
            # per row count of null slots, on the 8 head partitions: ones[128, 8]^T @ bad
            ones = _sb((P_MAX, NH_LANE), nl.bfloat16)
            nisa.memset(dst=ones, value=1.0)
            badb = _sb((P_MAX, ROWS * ntile), nl.bfloat16)
            nisa.tensor_copy(dst=badb, src=bad.reshape((P_MAX, ROWS * ntile)))
            cnt_ps = nl.ndarray((NH_LANE, ROWS * ntile), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=cnt_ps, stationary=ones, moving=badb)
            ninv = _sb((NH_LANE, ROWS, 1))
            nisa.tensor_reduce(dst=ninv, op=nl.add, data=cnt_ps.reshape((NH_LANE, ROWS, ntile)), axis=2, keepdims=True)
        o_all = _sb((NH_LANE, ROWS, HD), nl.bfloat16)
        nk = WIN + (TOPK if has_comp else 0)
        kpool = _sb((P_MAX, ROWS * ntile * HD), nl.bfloat16) if has_comp else None  # one key tensor a layer
        def _score(t):
            nk = WIN + (TOPK if has_comp else 0)
            s_ps = nl.ndarray((NH_LANE, WIN), dtype=nl.float32, buffer=nl.psum)
            for c in range(HD // P_MAX):
                nisa.nc_matmul(dst=s_ps, stationary=qt[0:P_MAX, t, c, 0:NH_LANE], moving=wkt[0:P_MAX, c, 0:WIN],
                               accumulate=(c > 0))
            s = _sb((NH_LANE, nk))
            nisa.scalar_tensor_tensor(dst=s[0:NH_LANE, 0:WIN], data=s_ps, op0=nl.multiply, operand0=softmax_scale,
                                      op1=nl.add, operand1=wmr[0:NH_LANE, t, 0:WIN])
            if has_comp:
                if kpool is not None:
                    kg = kpool[0:P_MAX, t * ntile * HD:(t + 1) * ntile * HD].reshape((P_MAX, ntile, HD))
                else:
                    kg = _sb((P_MAX, ntile, HD), nl.bfloat16)
                gk = nisa.dma_copy(
                    dst=kg,
                    src=comp_cache.ap(pattern=[[HD, TOPK], [1, HD]], offset=0, vector_offset=offu[0:P_MAX, t, 0:ntile],
                                      indirect_dim=0),
                    **_OOB_DBG,
                )
                if CACHE_FENCE_ON and CACHE_FENCE.get("comp") is not None:
                    gk.depends_on(CACHE_FENCE["comp"], kind=nisa.dependency.runtime)
                kgt = _key_major_to_kt(kg, ntile)
                c_ps = nl.ndarray((NH_LANE, TOPK), dtype=nl.float32, buffer=nl.psum)
                for c in range(HD // P_MAX):
                    nisa.nc_matmul(dst=c_ps, stationary=qt[0:P_MAX, t, c, 0:NH_LANE], moving=kgt[0:P_MAX, c, 0:TOPK],
                                   accumulate=(c > 0))
                nisa.tensor_scalar(dst=s[0:NH_LANE, WIN:nk], data=c_ps, op0=nl.multiply, operand0=softmax_scale)
            return s, (kg if has_comp else None)

        def _rest(t, s, kg):
            # softmax with sink: m = max(-1e30, max_k s); p = exp(s - m); den = sum p + exp(sink - m) - ninv exp(-m)
            m = _sb((NH_LANE, 1))
            nisa.tensor_reduce(dst=m, op=nl.maximum, data=s, axis=1, keepdims=True)
            nisa.tensor_scalar(dst=m, data=m, op0=nl.maximum, operand0=-1e30)
            nm = _sb((NH_LANE, 1))
            nisa.tensor_scalar(dst=nm, data=m, op0=nl.multiply, operand0=-1.0)
            p = _sb((NH_LANE, nk))
            den = _sb((NH_LANE, 1))
            nisa.activation(dst=p, op=nl.exp, data=s, bias=nm, reduce_op=nl.add, reduce_res=den)
            es = _sb((NH_LANE, 1))
            nisa.activation(dst=es, op=nl.exp, data=sk, bias=nm)
            nisa.tensor_tensor(dst=den, data1=den, data2=es, op=nl.add)
            if has_comp:
                e0 = _sb((NH_LANE, 1))
                nisa.activation(dst=e0, op=nl.exp, data=nm)
                nisa.tensor_tensor(dst=e0, data1=e0, data2=ninv[0:NH_LANE, t, 0:1], op=nl.multiply)
                nisa.tensor_tensor(dst=den, data1=den, data2=e0, op=nl.subtract)
            nisa.reciprocal(dst=den, data=den)
            pb = _sb((NH_LANE, nk), nl.bfloat16)
            nisa.tensor_copy(dst=pb, src=p)
            # PV: transpose P per key tile -> [keys, heads], moving = keys (key-major)
            o_ps = nl.ndarray((NH_LANE, HD), dtype=nl.float32, buffer=nl.psum)
            tiles = [(0, P_MAX, wk, 0), (P_MAX, WIN - P_MAX, wk, 1)]
            if has_comp:
                tiles += [(WIN + i * P_MAX, P_MAX, kg, i) for i in range(ntile)]
            pt_ps = nl.ndarray((P_MAX, len(tiles), NH_LANE), dtype=nl.bfloat16, buffer=nl.psum)
            for i, (k0, kn, src, ti) in enumerate(tiles):
                nisa.nc_transpose(dst=pt_ps[0:kn, i, 0:NH_LANE], data=pb[0:NH_LANE, k0:k0 + kn])
            pt = _sb((P_MAX, len(tiles), NH_LANE), nl.bfloat16)
            nisa.tensor_copy(dst=pt[0:P_MAX, 0:1, 0:NH_LANE], src=pt_ps[0:P_MAX, 0:1, 0:NH_LANE])
            nisa.tensor_copy(dst=pt[0:WIN - P_MAX, 1:2, 0:NH_LANE], src=pt_ps[0:WIN - P_MAX, 1:2, 0:NH_LANE])
            if has_comp:
                nisa.tensor_copy(dst=pt[0:P_MAX, 2:len(tiles), 0:NH_LANE], src=pt_ps[0:P_MAX, 2:len(tiles), 0:NH_LANE])
            for i, (k0, kn, src, ti) in enumerate(tiles):
                nisa.nc_matmul(dst=o_ps, stationary=pt[0:kn, i, 0:NH_LANE], moving=src[0:kn, ti, 0:HD], accumulate=(i > 0))
            nisa.tensor_scalar(dst=o_all[0:NH_LANE, t, 0:HD], data=o_ps, op0=nl.multiply, operand0=den)
            if row_hook is not None:
                row_hook()

        # perf: software pipeline over the rows - row t+1's scores (gather, K^T transposes, QK matmuls) are emitted
        # before row t's softmax / PV, so the in-order PE works on t+1 while Vector / Scalar run t's softmax
        cur = _score(0)
        for t in range(live_rows):
            nxt = _score(t + 1) if t + 1 < live_rows else None
            _rest(t, *cur)
            cur = nxt
        if live_rows < ROWS:
            # the pad rows: no gather, K^T, scores, softmax, PV; their attention output is 0 (they still run the front,
            # the projections and the MoE as rows, and what they write to the caches is beyond every live row's reach)
            nisa.memset(dst=o_all[0:NH_LANE, live_rows:ROWS, 0:HD], value=0.0)
            if row_hook is not None:  # the background pieces the skipped rows carried
                for _ in range(ROWS - live_rows):
                    row_hook()
        # every row at once: inverse RoPE at the row's position (all heads), then FP8 act-quant (block 32)
        ct = _sb((NH_LANE, ROWS, RD // 2)); st = _sb((NH_LANE, ROWS, RD // 2))
        nisa.dma_copy(dst=ct, src=cos_q.ap(pattern=[[0, NH_LANE], [RD // 2, ROWS], [1, RD // 2]], offset=0), **_DMA)
        nisa.dma_copy(dst=st, src=sin_q.ap(pattern=[[0, NH_LANE], [RD // 2, ROWS], [1, RD // 2]], offset=0), **_DMA)
        fq.rope_tail(o_all, ct, st, RD, inverse=True)
        # perf: on 128 partitions (HBM bounce), exact
        if noaq:
            oq = o_all
        else:
            oq = fq.fq_fp8_block_wide(o_all.reshape((NH_LANE, ROWS * HD)), P_MAX, 32).reshape((NH_LANE, ROWS, HD))
        if DBG_O_OUT[0] is not None and prg == 0:
            nisa.dma_copy(dst=DBG_O_OUT[0][0][DBG_O_L[0]], src=o_all.reshape((NH_LANE, ROWS * HD)))
            nisa.dma_copy(dst=DBG_O_OUT[0][1][DBG_O_L[0]], src=oq.reshape((NH_LANE, ROWS * HD)))
        # all rows' outputs, transposed for wo_a: oT[d, c = head*4 + d//128, t]
        oT = _sb((P_MAX, NH_LANE * HD // P_MAX, ROWS), nl.bfloat16)
        tq = nl.ndarray((P_MAX, ROWS, HD // P_MAX, NH_LANE), dtype=nl.bfloat16, buffer=nl.psum)
        for t in range(ROWS):
            for c in range(HD // P_MAX):
                nisa.nc_transpose(dst=tq[0:P_MAX, t, c, 0:NH_LANE], data=oq[0:NH_LANE, t, c * P_MAX:(c + 1) * P_MAX])
        # one permuted evacuation: oT[d, h*4 + c, t] = tq[d, t, c, h]
        NC4 = HD // P_MAX
        nisa.tensor_copy(dst=oT.reshape((P_MAX, NH_LANE * NC4 * ROWS)).ap(
            pattern=[[NH_LANE * NC4 * ROWS, P_MAX], [1, ROWS], [ROWS, NC4], [NC4 * ROWS, NH_LANE]], offset=0), src=tq)
    # wo_a (group-local): lora [8, 1024]
    if w_early is not None:
        wa, sca, wb, scb = w_early
    else:
        wa = _sb((P_MAX, KA, OL), nl.float8_e4m3 if wo_a_s is not None else nl.bfloat16)
        nisa.dma_copy(dst=wa, src=wo_a[prg], **_DMA)
        sca = _scale_rows(wo_a_s[prg], OL) if wo_a_s is not None else None
    lora = _sb((ROWS, OL), nl.bfloat16)
    for n in range(OL // 512):
        ps = nl.ndarray((ROWS, 512), dtype=nl.float32, buffer=nl.psum)
        for c in range(KA):
            nisa.nc_matmul(dst=ps, stationary=oT[0:P_MAX, c, 0:ROWS], moving=wa[0:P_MAX, c, n * 512:(n + 1) * 512],
                           accumulate=(c > 0))
        _evac(lora[0:ROWS, n * 512:(n + 1) * 512], ps, sca, slice(n * 512, (n + 1) * 512))
    # wo_b partial over this group's 1024 lora dims (the Linear act-quantizes its input, block 32)
    lq = lora if noaq else fq.fq_fp8_block(lora, 32)
    lt_ps = nl.ndarray((P_MAX, KB, ROWS), dtype=nl.bfloat16, buffer=nl.psum)
    for c in range(KB):
        nisa.nc_transpose(dst=lt_ps[0:P_MAX, c, 0:ROWS], data=lq[0:ROWS, c * P_MAX:(c + 1) * P_MAX])
    lt = _sb((P_MAX, KB, ROWS), nl.bfloat16)
    nisa.tensor_copy(dst=lt, src=lt_ps)
    if w_early is None:
        wb = _sb((P_MAX, KB, H), nl.float8_e4m3 if wo_b_s is not None else nl.bfloat16)
        nisa.dma_copy(dst=wb, src=wo_b[prg], **_DMA)
        scb = _scale_rows(wo_b_s[prg], H) if wo_b_s is not None else None
    part = _sb((ROWS, H))
    for n in range(H // 512):
        ps = nl.ndarray((ROWS, 512), dtype=nl.float32, buffer=nl.psum)
        for c in range(KB):
            nisa.nc_matmul(dst=ps, stationary=lt[0:P_MAX, c, 0:ROWS], moving=wb[0:P_MAX, c, n * 512:(n + 1) * 512],
                           accumulate=(c > 0))
        _evac(part[0:ROWS, n * 512:(n + 1) * 512], ps, scb, slice(n * 512, (n + 1) * 512))
    # sum over the 8 lanes: swap column halves with the peer program, then ReduceScatter rows over the chip
    half = H // 2
    mine = prg * half
    other = (1 - prg) * half
    recv = _sb((ROWS, half))
    send = _sb((ROWS, half))
    nisa.tensor_copy(dst=send, src=part[0:ROWS, other:other + half])
    nisa.sendrecv(src=send, dst=recv, send_to_rank=1 - prg, recv_from_rank=1 - prg, pipe_id=_PIPE_OUT)
    acc = _sb((ROWS, half))
    nisa.tensor_tensor(dst=acc, data1=part[0:ROWS, mine:mine + half], data2=recv, op=nl.add)
    red = _sb((T_SHARD, half))
    ncc.reduce_scatter(srcs=[acc], dsts=[red], op=nl.add, replica_group=chip_group, collective_dim=0)
    if rs_hook is not None:
        rs_hook()
    rb = _sb((T_SHARD, half), nl.bfloat16)
    nisa.tensor_copy(dst=rb, src=red)
    nisa.dma_copy(dst=out_rows[0:T_SHARD, mine:mine + half], src=rb, **_DMA)
    nisa.core_barrier(data=out_rows, cores=(0, 1))
    return out_rows

