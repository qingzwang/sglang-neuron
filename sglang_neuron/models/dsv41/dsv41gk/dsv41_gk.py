"""DeepSeek-V4.1-Flash one-node decode giga kernel (Trn2 LNC2, 64 ranks): one call = 40 layers + head.

Topology (as Hy4's GK): 16 slots, one per chip; chip = 4 ranks x 2 programs = 8 lanes; ROWS = 8 verify rows a slot,
T_SHARD = 2 a rank (rank-in-chip q owns rows 2q, 2q+1). MoE EP64. Vocab-parallel head over all 64 ranks.

Per layer L (inference/model.py Transformer.forward / Block.forward):
    [engram L in (1, 14)]  streams += gate * value
    attn mixer (pre_a, post_a, comb_a) from the streams;  x = sum pre_prev * streams  (pre_prev: last FFN mixer)
    delta = attention(attn_norm(x));  streams = post_a delta + comb_a^T streams
    ffn mixer (pre_f, post_f, comb_f);  x = sum pre_a * streams;  delta = MoE(ffn_norm(x))
    streams = post_f delta + comb_f^T streams;  pre_prev = pre_f
head: x = sum pre_prev * streams -> final norm -> vocab-parallel lm_head -> sample/argmax.

CSA2 wiring: compressed KV of layer L comes from its latest KV source (2, 8, 14: ratio-2 caches comp_r2[0..2];
20: comp_r1); its selection from its latest index source (2, 8, 14, 20, 24, 28, 32, 36); index keys from the
latest owner (2, 8, 14, 20); layers 24..36 restrict scoring to layer 20's candidate blocks.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from dsv41gk.nk import load_lane_residual_lnc2, load_residual
from dsv41gk.nk import gather_head_rows as _gather_head_rows
from dsv41gk.nk import _publish_rows, _publish_lane_half
from dsv41gk.nk import reset_trace_names, unique_name

from . import attn_core, attn_layer, engram, indexer, mhc, rows_device
from .engram_kernel import engram_device
from .head_sample import dsv41_head_tail
from . import moe_sparse
from .moe import dsv41_moe_decode_layer

P_MAX = 128
H = 5120
NL = 40
HC = 4
ROWS = 8
T_SHARD = 2
KV_SOURCES = (2, 8, 14, 20)
INDEX_SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)
OWNERS = (2, 8, 14, 20)
CAND_SOURCE = 20
_DBG_ATTN_O = __import__("os").environ.get("DSV41_DBG_ATTN_O", "0") == "1"  # debug outputs (see the kernel body)
ENGRAM = (1, 14)
DSPARK_TARGETS = (37, 38, 39)
RATIOS = [0, 0] + [2] * 18 + [1] * 20
_PIPE_ATTN = 10
_PIPE_MLP = 11
_PIPE_ROWS = 31
# DSV41_MHC_ROWSPLIT (default 1; gate 12-12: token-identical; 0 = both rows on both programs): the residual streams are row-split across the LNC2 pair (program p keeps row p's full
# streams, T = 1): every mHC op (mixes, Sinkhorn, combine, post) runs on one row instead of both rows on both
# programs. Row-independent arithmetic: bit-identical. Sublayer inputs are published as whole own rows; deltas load
# the own row; engram (both rows) swaps the streams over one sendrecv and back.
_ROWSPLIT = __import__("os").environ.get("DSV41_MHC_ROWSPLIT", "1") == "1"
# The target's attention in its 40 layers (the drafter keeps the reference form):
# DSV41_ATTN_NOAQ (default 1): no FP8 activation fake-quant on X, qr, o, lora: the four FP8 linears (wq_a | wkv, wq_b,
#   wo_a, wo_b) take the bf16 activations (W8A16, as vLLM on A100 / H100). Not the reference's arithmetic (accepted on
#   the evals). The record quantizations stay (window keys FP8 block 32, compressed keys FP4 e4m3-scaled, index keys FP4
#   ue8m0): they are how the caches, the prefill's records and the FP8 KV hand-off are read. 0 (needs
#   DSV41_ATTN_ROWLANE=0) restores the reference's activation quantization.
# The score / softmax / PV work runs the 6 rows a serving step can hold ([last, d1..d5]); rows 6-7 (pads) get a zero
#   attention output. The host feeds a prompt 6 rows a step (runtime_core._rows).
# DSV41_ATTN_ROWLANE (default 1): the rows-over-lanes sparse core (attn_core._rl_core): after a chip all-gather of q
#   lane t runs row t with the chip's 64 heads on 64 partitions (one key gather, one softmax) instead of every lane
#   looping over the live rows; a second chip all-gather returns o. Every layer. The attention mixer's pieces go into
#   the waits of the sublayer's collectives instead of the row loop (_ATTN_RL_MIX: pieces under the front's row
#   all-gather, its lane all-gather, the q all-gather, the o all-gather, the wo_a matmuls; the rest in the output
#   reduce-scatter's wait). The mixer has 7 pieces: the mixes (~11 us of Vector / Scalar), the split + first Sinkhorn
#   iteration, 4 x 4 iterations (~6 us each), 3 iterations. Nothing under the front's collectives (a piece emitted
#   after a collective can still run before its trigger: the mixes' 4 us Vector instructions delayed the row
#   all-gather by 5 us), the mixes and the split under the q exchange, one Sinkhorn chunk under the o exchange (a
#   second one held the o^T evacuation 5 us), the other four before the wo_a matmuls (pieces left for the
#   reduce-scatter's wait ended after the attention and held the mixer post 4.5 us on program 0). 0 restores the row
#   loop of each lane.
_ATTN_NOAQ = __import__("os").environ.get("DSV41_ATTN_NOAQ", "1") == "1"
_ATTN_ROWLANE = __import__("os").environ.get("DSV41_ATTN_ROWLANE", "1") == "1"
_ATTN_RL_MIX = (0, 0, 2, 1, 4)
_ATTN_LIVE_ROWS = 6
if _ATTN_ROWLANE and not _ATTN_NOAQ:
    raise ValueError("DSV41_ATTN_ROWLANE=1 needs DSV41_ATTN_NOAQ=1 (the o act-quant of the 64-head form is not built): "
                     "set DSV41_ATTN_ROWLANE=0 with DSV41_ATTN_NOAQ=0")


def _own_row(tile):
    """[P, T, H1] tile -> this program's row [P, 1, H1] (a copy)."""
    _, _, h1 = tile.shape
    t = nl.ndarray((P_MAX, 1, h1), dtype=tile.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=t.reshape((P_MAX, h1)), src=tile[0:P_MAX, nl.program_id(0), 0:h1])
    return t


def _full_rows(tiles):
    """Own-row stream tiles [P, 1, H1] -> both rows [P, 2, H1] on both programs (one sendrecv of all streams)."""
    prg = nl.program_id(0)
    n = len(tiles)
    _, _, h1 = tiles[0].shape
    snd = nl.ndarray((P_MAX, n, h1), dtype=tiles[0].dtype, buffer=nl.sbuf)
    for s_ in range(n):
        nisa.tensor_copy(dst=snd[0:P_MAX, s_, 0:h1], src=tiles[s_].reshape((P_MAX, h1)))
    both = nl.ndarray((P_MAX, 2, n, h1), dtype=tiles[0].dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=both[0:P_MAX, prg, 0:n, 0:h1], src=snd)
    nisa.sendrecv(src=snd, dst=both[0:P_MAX, 1 - prg, 0:n, 0:h1], send_to_rank=1 - prg, recv_from_rank=1 - prg,
                  pipe_id=_PIPE_ROWS)
    out = []
    for s_ in range(n):
        t = nl.ndarray((P_MAX, 2, h1), dtype=tiles[0].dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=t, src=both[0:P_MAX, 0:2, s_, 0:h1])
        out.append(t)
    return out


def _publish_own_row(rows_hbm, tile):
    """Own-row tile [P, 1, H1] -> row program_id of HBM rows [T, H] (all columns)."""
    _, _, h1 = tile.shape
    H = P_MAX * h1
    nisa.dma_copy(dst=rows_hbm.ap(pattern=[[h1, P_MAX], [H, 1], [1, h1]], offset=nl.program_id(0) * H), src=tile)


def _publish(rows_hbm, tile):
    if _ROWSPLIT:
        _publish_own_row(rows_hbm, tile)
    else:
        _publish_lane_half(rows_hbm, tile)


def _publish_rows_rs(tile, name):
    if not _ROWSPLIT:
        return _publish_rows(tile, name)
    _, _, h1 = tile.shape
    out = nl.ndarray((T_SHARD, P_MAX * h1), dtype=tile.dtype, buffer=nl.shared_hbm, name=unique_name(name))
    _publish_own_row(out, tile)
    return out


def _load_delta(rows_hbm):
    if not _ROWSPLIT:
        return load_residual(rows_hbm)
    _, H = rows_hbm.shape
    h1 = H // P_MAX
    t = nl.ndarray((P_MAX, 1, h1), dtype=rows_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=rows_hbm.ap(pattern=[[h1, P_MAX], [H, 1], [1, h1]], offset=nl.program_id(0) * H))
    return t


def _latest(seq, L):
    return max(s for s in seq if s <= L)


def layer_cfg(L: int, eps: float):
    ratio = RATIOS[L]
    return dict(ratio=ratio, kv_source=L in KV_SOURCES, index_source=L in INDEX_SOURCES,
                cand_source=L == CAND_SOURCE, cand_user=L in INDEX_SOURCES and L > CAND_SOURCE, eps=eps,
                scale=512 ** -0.5, noaq=_ATTN_NOAQ, live_rows=_ATTN_LIVE_ROWS)


@nki.jit
def dsv41_decode_giga_kernel_trn2(
    # ---- per step
    cos_c, sin_c, cos_s, sin_s, cos_g2, sin_g2, win_slot, win_mask, comp_slot_r2, comp_slot_r1,
    carry_r2, lens_r2, lens_r1, last_blk,
    # ---- attention / mHC / engram weights (store_attn layout)
    attn_norm, w1, w2_r2, w2_r1, w2_ix, q_norm, kv_norm, comp_norm, idx_wk_t, idx_k_norm, idx_wq_b, wq_b, sinks,
    wo_a, wo_b, hc_attn_fn, hc_attn_aff, hc_ffn_fn, hc_ffn_aff, eng_wkv, eng_qkw, norm_w, lm_head_t, vocab_base,
    # ---- MoE weights (store_moe layout, stacked over the 40 layers)
    gamma_all, router_w_all, router_b_all, rgu_w_all, rgu_s_all, rd_w_all, rd_s_all, sgu_w_all, sgu_s_all, sd_w_all,
    sd_s_all, shared_affinities, rank_id, shared_rank_id,
    # ---- caches (mutated in place)
    win_cache, comp_r2, comp_r1, idxk_r2, idxk_r1,
    # ---- persistent IO buffers (written in place: one IO address set for every call)
    io_tokens, io_state, io_main_hidden,
    # ---- groups / scalars
    chip_group: ReplicaGroup, ep_group: ReplicaGroup, tp_group: ReplicaGroup, vocab_group: ReplicaGroup,
    q_in_chip: int, num_layers: int, eps: float, hc_eps: float, sinkhorn_iters: int, ep_size: int, tp_size: int,
    top_k: int, routed_scaling_factor: float, swiglu_limit: float, vocab_size: int, debug_trace: bool = False,
    # ---- per-row sampling (None: greedy): resident [128, V_s] column hash / pad bias of this rank's vocab shard,
    # per-step [128, 1] noise key (int32), 1/T and noise sign (fp32: -1 sampled, 0 greedy) of every head row
    smp_colhash=None, smp_colbias=None, smp_keys=None, smp_inv=None, smp_neg=None,
    smp_topk=None, smp_topp=None,  # [128, 1] fp32 top_k (32 = off) / top_p (1 = off): the sample_filter variant
    debug_sel: bool = False,
    debug_route: bool = False,
    # ---- DSV41_ATTN_FP8: w1 / wq_b / wo_a / wo_b hold e4m3 codes (uint8); their [40, 2, N] fp32 output-column scales
    w1_s=None, wq_b_s=None, wo_a_s=None, wo_b_s=None,
    w1_q=None, wq_b_q=None, wo_a_q=None, wo_b_q=None,  # debug bisect (DSV41_ATTN_FP8_LAYERS): codes, bf16 kept  # debug (DSV41_DEBUG_ROUTE): every MoE layer's gathered [128, 384] affinities -> an output
    x_shard=None,
    # ---- engram rows: host-gathered emb_rows [2 layers, 2 rows, 6144] bf16 (per step), or on device
    # (engram_kernel.engram_device: eng_win [128, 4] int32 per step; the rest resident, this rank's table shards)
    emb_rows=None, eng_win=None, eng_limb0=None, eng_limb1=None, eng_cc=None, eng_pc=None, eng_oc=None, eng_ic=None,
    eng_sfirst=None, eng_sheld=None, eng_wt0=None, eng_st0=None, eng_wt1=None, eng_st1=None,
    # ---- verify rows built on the device (single-call step, step_kernel): x_shard = None; the rows' ids from
    # row_host_ids [128, 1] fp32 / the drafter's io_drafts [16, 5] fp32 (row_didx [128, 1] int32 >= 0), embeddings from
    # this rank's vocab shard embed_shard [2020, 5120] bf16, engram windows from row_tails [16, 3] int32
    row_host_ids=None, row_didx=None, row_tails=None, embed_shard=None, io_drafts=None,
    # ---- queued launches (DSV41_QUEUE_DEPTH, runtime_core / queue_core): the bonus-token rows from the previous target
    # call's tokens (row_tidx [128, 1] int32 into prev_tokens [128, 1] uint32) and the carry from its compressor states
    # (carry_idx [1, 1] int32 into prev_state [3, 8, 1024] fp32; < 0: carry_r2 from the host); q_check: the built row
    # ids, carry and own embedding rows as the last three outputs (the in-run check of the queued inputs)
    row_tidx=None, prev_tokens=None, carry_idx=None, prev_state=None, q_check: bool = False,
    # ---- DSV41_KV_FP8=idx: [8, 2] int32 per step, each row's FP8 index-key record offsets (code byte, scale fp32
    # element) in the ratio-2 / ratio-1 caches (host-computed: device integer math is not exact above 2^24)
    idxo_r2=None, idxo_r1=None,
    _reset: bool = True,
    eng_debug: bool = False,  # tests: the device engram rows / ids as extra outputs (after the logits)
    emit_logits: bool = False,  # the head's [128, V_s] fp32 logit shard as an extra output (platform sampler rows)
    cand_compact: bool = False,  # the candidate-user layers score only the candidate keys (indexer.idx_select_cand)
    # ---- DSV41_MOE_SPARSE: touched-only routed experts (moe_sparse.py). moe_sizes = the 40 compiled slot counts of
    # this program variant; tgu0_all / tgu1_all / tdn_all / tsc_all = this rank's TP-sliced store (store_moe_ts),
    # moe_ctab the static selection table, moe_live [128, 1] fp32 per step: 1 on the rows of decoding requests. The
    # dense routed weights (rgu_w_all, rgu_s_all, rd_w_all, rd_s_all) are then 1-element placeholders. One more
    # output, LAST: [40, 4] fp32, per layer and program (experts touched by live rows, trips of the overflow region).
    tgu0_all=None, tgu1_all=None, tdn_all=None, tsc_all=None, moe_ctab=None, moe_live=None, moe_sizes=None,
):
    """Returns (tokens [128, 1] uint32, state_r2 [3, 8, 1024] fp32, win_cache, comp_r2, comp_r1, idxk_r2, idxk_r1)."""
    if _reset:
        reset_trace_names()
    indexer.LAST_MASK_FENCE[0] = None  # this trace's layer-20 mask fence (set by idx_select)
    indexer.CAND_COMPACT, indexer._HW_ROWS[0] = bool(cand_compact), None  # this trace's setting
    from .attn_front import CACHE_FENCE
    CACHE_FENCE.clear()  # this trace's cache-write fences (DSV41_CACHE_FENCE)
    prg = nl.program_id(0)
    if row_host_ids is not None:
        rids = rows_device.verify_row_ids(row_host_ids, row_didx, io_drafts)
        if row_tidx is not None:
            rids = rows_device.token_row_ids(rids, row_tidx, prev_tokens)
            carry_r2 = rows_device.carry_rows(prev_state, carry_r2, carry_idx)
        x_shard = rows_device.embed_own_rows(rids, embed_shard, vocab_base, ep_group)
        q_xsrc = x_shard
        if eng_limb0 is not None:
            eng_win = rows_device.windows(rids, row_tails)
    # long context: keys per lane (capacity / 8) and the lane tile of the runtime-length-bounded indexer
    # (indexer.idx_select); lanes are interleaved tiles, so attn_layer's lane_bases are lane ids
    kl2 = (comp_r2.shape[1] // 8, min(comp_r2.shape[1] // 8, indexer.IDX_TILE // 2))
    kl1 = (comp_r1.shape[0] // 8, min(comp_r1.shape[0] // 8, indexer.IDX_TILE))
    lb2 = lb1 = [2 * q_in_chip, 2 * q_in_chip + 1]

    if eng_win is not None:  # device engram: hash + world-sharded table lookup for both engram layers up front
        emb_rows, eng_ids = engram_device(eng_win, eng_limb0, eng_limb1, eng_cc, eng_pc, eng_oc, eng_ic, eng_sfirst,
                                    eng_sheld, eng_wt0, eng_st0, eng_wt1, eng_st1, ep_group)
    x0 = load_lane_residual_lnc2(x_shard, _PIPE_ATTN)
    if _ROWSPLIT:
        x0 = _own_row(x0)
    TR = 1 if _ROWSPLIT else T_SHARD  # rows of the stream tiles on this program
    tiles = [x0] * HC
    # initial pre mix: one-hot on stream 0 (make_identity_pre_mix)
    pre_prev = nl.ndarray((P_MAX, TR, HC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=pre_prev, value=0.0)
    nisa.memset(dst=pre_prev[0:P_MAX, 0:TR, 0:1], value=1.0)

    state_r2 = io_state  # [3, 8, 1024] fp32
    rl_sinks = attn_core.rl_gather_sinks(sinks, chip_group) if _ATTN_ROWLANE else None  # [layers, 64 heads]
    # debug trace: per layer, [attn-sublayer out, block out] mean over the streams, this rank's rows
    trace = nl.ndarray((num_layers, 2, T_SHARD, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="o_trace") \
        if debug_trace else None
    # DSpark's target hidden: mean over the hc copies of the block inputs of layers 37, 38, 39 (own rows)
    main_hidden = io_main_hidden  # [3, T_SHARD, H] bf16
    positions = None
    cand_mask = None
    # long-context debug (DSV41_DEBUG_SEL): every index layer's inputs (qr, widx) and selection, layer 20's candidate
    # blocks -> extra outputs, so the host can re-derive the selections from the caches (tests/lc_sel_check.py)
    # DSV41_INDEXER_RERANK: per index layer, the rows' incomplete stage-1 groups (0 = the exact top-k is proven exact;
    # idx_exact.incomplete_groups), layer 20 = its selection + its candidate blocks -> the LAST output (runtime_core
    # takes it off the tuple and counts it)
    dbg_route = None
    if debug_route:
        dbg_route = nl.ndarray((num_layers, 128, 384), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="o_dbg_route")
    gbad = None
    if indexer.GATHER_CHECK:  # detector: per program and index layer, gathered positions neither -1 nor in range
        indexer.LAST_BAD.clear()
        gbad = nl.ndarray((2, len(INDEX_SOURCES), P_MAX, 1), dtype=nl.float32, buffer=nl.shared_hbm, name="o_gbad")
    idx_flags = None
    if indexer.RERANK:
        indexer.LAST_FLAGS.clear()
        idx_flags = nl.ndarray((len(INDEX_SOURCES), P_MAX, 1), dtype=nl.float32, buffer=nl.shared_hbm,
                               name="o_idx_flags")
    dbg_o = None
    attn_core.DBG_O_OUT[0] = None
    if _DBG_ATTN_O:  # debug: every layer's attention output of this rank's program-0 lane (8 heads x 8 rows x 512) after
        # the inverse RoPE (the fp32 key sum x 1/denominator as the kernel holds it: bf16 values) and after its FP8
        # act-quant (the wo_a input) -> two outputs after the logits (runtime_core's DSV41_DUMP_TRACE saves them)
        assert emit_logits, "DSV41_DBG_ATTN_O needs the emitted logits (DSV41_EMIT_LOGITS=1)"
        dbg_o = (nl.ndarray((num_layers, 8, ROWS * 512), dtype=nl.float32, buffer=nl.shared_hbm, name="o_dbg_o32"),
                 nl.ndarray((num_layers, 8, ROWS * 512), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="o_dbg_oq"))
        attn_core.DBG_O_OUT[0] = dbg_o
    dbg_cv = dbg_cp = None
    if debug_sel:
        dbg_qr = nl.ndarray((len(INDEX_SOURCES), ROWS, 1280), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="o_dbg_qr")
        dbg_w = nl.ndarray((len(INDEX_SOURCES), ROWS, 32), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="o_dbg_w")
        dbg_pos = nl.ndarray((len(INDEX_SOURCES), ROWS, 16, 32), dtype=nl.int32, buffer=nl.shared_hbm,
                             name="o_dbg_pos")
        dbg_blk = nl.ndarray((ROWS, 16, 128), dtype=nl.int32, buffer=nl.shared_hbm, name="o_dbg_blk")
    moe_touched = moe_consts = None
    if moe_sizes is not None:
        assert len(moe_sizes) == num_layers, "DSV41_MOE_SPARSE: one compiled size a layer"
        moe_touched = nl.ndarray((num_layers, 4), dtype=nl.float32, buffer=nl.shared_hbm,
                                 name="o_moe_touched")  # per program (touched, overflow-region trips)
        moe_consts = moe_sparse.begin(moe_ctab, moe_live)
    for L in range(num_layers):
        cfg = layer_cfg(L, eps)
        if comp_r1.shape[0] // 8 <= 2048:  # <= 2048 blocks in all: every block is a candidate
            cfg["cand_source"] = False
            cfg["cand_user"] = False
        ratio = cfg["ratio"]
        # ---- engram
        if L in ENGRAM:
            e = ENGRAM.index(L)
            if _ROWSPLIT:
                tiles = _full_rows(tiles)
            kv = engram.engram(tiles, emb_rows[e], eng_wkv[e], eng_qkw[e], chip_group, eps)
            tiles = engram.engram_apply(tiles, kv, 2 * q_in_chip, eng_qkw[e], eps)
            if _ROWSPLIT:
                tiles = [_own_row(t_) for t_ in tiles]
        if L in DSPARK_TARGETS:
            _publish(main_hidden[DSPARK_TARGETS.index(L)], mhc.mean_streams(mhc.streams_fp32(tiles), nl.bfloat16))
        # ---- attention sublayer
        # perf: the sublayer input needs only the streams and the lagged pre; the mixer (mixes + Sinkhorn) is emitted
        # after the attention, where it fills the attention-out collective wait (same ops, bit-identical)
        wa = mhc.load_mixer_weights(hc_attn_fn[L], hc_attn_aff[L], HC, H // P_MAX)
        sf = mhc.streams_fp32(tiles)
        x_tile = mhc.combine(sf, pre_prev, nl.bfloat16)
        x_rows = _publish_rows_rs(x_tile, f"attn_in_L{L}")
        nisa.core_barrier(data=x_rows, cores=(0, 1))
        _fl = __import__("os").environ.get("DSV41_ATTN_FP8_LAYERS")
        _in = _fl is None or int(_fl.split("-")[0]) <= L <= int(_fl.split("-")[1])
        if w1_s is not None and _in:  # FP8 attention weights: the codes as e4m3, the scales next to them
            cw = (w1_q, wq_b_q, wo_a_q, wo_b_q) if w1_q is not None else (w1, wq_b, wo_a, wo_b)
            w = dict(norm_w=attn_norm[L], w1=cw[0].view(nl.float8_e4m3)[L], q_norm_w=q_norm[L], kv_norm_w=kv_norm[L],
                     wq_b=cw[1].view(nl.float8_e4m3)[L], sinks=sinks[L], wo_a=cw[2].view(nl.float8_e4m3)[L],
                     wo_b=cw[3].view(nl.float8_e4m3)[L], w1_s=w1_s[L], wq_b_s=wq_b_s[L], wo_a_s=wo_a_s[L],
                     wo_b_s=wo_b_s[L])
        else:
            w = dict(norm_w=attn_norm[L], w1=w1[L], q_norm_w=q_norm[L], kv_norm_w=kv_norm[L], wq_b=wq_b[L],
                     sinks=sinks[L], wo_a=wo_a[L], wo_b=wo_b[L])
        caches = dict(win=win_cache[L])
        step = dict(cos_q=cos_c if ratio else cos_s, sin_q=sin_c if ratio else sin_s, win_slot=win_slot,
                    win_mask=win_mask)
        if ratio:
            src = _latest(KV_SOURCES, L)
            if ratio == 2:
                si = (2, 8, 14).index(src)
                caches["comp"] = comp_r2[si]
                caches["idxk"] = idxk_r2[(2, 8, 14).index(_latest(OWNERS, L))]
                step.update(cos_g=cos_g2, sin_g=sin_g2, comp_slot=comp_slot_r2, carry=carry_r2[si], lens=lens_r2,
                            idxo=idxo_r2)
            else:
                caches["comp"] = comp_r1
                caches["idxk"] = idxk_r1
                step.update(cos_g=cos_c, sin_g=sin_c, comp_slot=comp_slot_r1, lens=lens_r1, last_blk=last_blk,
                            idxo=idxo_r1)
        if cfg["kv_source"]:
            oi = OWNERS.index(L)
            w["comp_norm_w"] = comp_norm[oi]
            w["idx_wk_t"] = idx_wk_t[oi]
            w["idx_k_norm_w"] = idx_k_norm[oi]
            w["w2"] = w2_r2[(2, 8, 14).index(L)] if ratio == 2 else w2_r1[0]
        elif cfg["index_source"]:
            w["w2"] = w2_ix[(24, 28, 32, 36).index(L)]
        if cfg["index_source"]:
            w["idx_wq_b"] = idx_wq_b[INDEX_SOURCES.index(L)]
        out_rows = nl.ndarray((T_SHARD, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name(f"attn_out_L{L}"))
        bg_a = mhc.Background(mhc.mixer_gen(sf, wa, eps, hc_eps, sinkhorn_iters))
        rl = None
        if _ATTN_ROWLANE:
            def _steps(n, bg=bg_a):
                def h():
                    for _ in range(n):
                        bg.step()
                return h
            rl = dict(sinks=(rl_sinks, L), ag_hooks=(_steps(_ATTN_RL_MIX[0]), _steps(_ATTN_RL_MIX[1])),
                      xq_hook=_steps(_ATTN_RL_MIX[2]), xo_hook=_steps(_ATTN_RL_MIX[3]),
                      a_hook=_steps(_ATTN_RL_MIX[4]))
        nflag0 = len(indexer.LAST_FLAGS)
        nbad0 = len(indexer.LAST_BAD)
        attn_core.DBG_O_L[0] = L
        _, pos_l, mask_l, fr = attn_layer.attn_layer(
            x_rows, w, caches, step, chip_group, cfg, lb2 if ratio == 2 else lb1, kl2 if ratio == 2 else kl1,
            carried_positions=positions, cand_mask=cand_mask, out_rows=out_rows,
            row_hook=None if rl else bg_a.step, rs_hook=bg_a.finish, rowlane=rl)
        if cfg["index_source"]:
            positions = pos_l
        if cfg["cand_source"]:
            cand_mask = mask_l
        if gbad is not None and cfg["index_source"]:
            bl = indexer.LAST_BAD[nbad0:]
            j = INDEX_SOURCES.index(L)
            if not bl:
                bz = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=bz, value=0.0)
                nisa.dma_copy(dst=gbad[prg][j], src=bz)
            elif len(bl) == 1:
                nisa.dma_copy(dst=gbad[prg][j], src=bl[0])
            else:
                bacc = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=bacc, data1=bl[0], data2=bl[1], op=nl.add)
                for b_ in bl[2:]:
                    nisa.tensor_tensor(dst=bacc, data1=bacc, data2=b_, op=nl.add)
                nisa.dma_copy(dst=gbad[prg][j], src=bacc)
        if idx_flags is not None and cfg["index_source"] and prg == 0:
            fl = indexer.LAST_FLAGS[nflag0:]
            acc = fl[0]
            for f_ in fl[1:]:
                nisa.tensor_tensor(dst=acc, data1=acc, data2=f_, op=nl.add)
            nisa.dma_copy(dst=idx_flags[INDEX_SOURCES.index(L)], src=acc)
        if debug_sel and cfg["index_source"] and prg == 0:
            j = INDEX_SOURCES.index(L)
            nisa.dma_copy(dst=dbg_qr[j], src=fr["qr"])
            nisa.dma_copy(dst=dbg_w[j], src=fr["widx"])
            nisa.dma_copy(dst=dbg_pos[j], src=pos_l[0])
            if cfg["cand_source"]:
                nisa.dma_copy(dst=dbg_blk, src=indexer.LAST_BLOCK_SEL[0])
        if debug_sel and cfg.get("cand_user") and "cvs" in indexer.LAST_DBG[-1]:  # candidate path: the gathered
            d_ = indexer.LAST_DBG[-1]  # candidate scores (the values the cut is taken on) and positions
            if dbg_cv is None:
                dbg_cv = nl.ndarray((4,) + tuple(d_["cvs"].shape), dtype=d_["cvs"].dtype, buffer=nl.shared_hbm,
                                    name="o_dbg_cv")
                dbg_cp = nl.ndarray((4,) + tuple(d_["cp"].shape), dtype=nl.int32, buffer=nl.shared_hbm,
                                    name="o_dbg_cp")
            if prg == 0:
                nisa.dma_copy(dst=dbg_cv[(24, 28, 32, 36).index(L)], src=d_["cvs"])
                nisa.dma_copy(dst=dbg_cp[(24, 28, 32, 36).index(L)], src=d_["cp"])
        if cfg["kv_source"] and ratio == 2 and prg == 0:
            nisa.dma_copy(dst=state_r2[(2, 8, 14).index(L)], src=fr["state"])
        apre, apost, acomb = bg_a.finish()
        delta = _load_delta(out_rows)  # perf: out_rows is core-barriered, both halves readable
        tiles = mhc.post(sf, apost, acomb, delta)
        if debug_trace:
            _publish(trace[L, 0], mhc.mean_streams(mhc.streams_fp32(tiles), nl.bfloat16))
        # ---- FFN (MoE) sublayer
        wf = mhc.load_mixer_weights(hc_ffn_fn[L], hc_ffn_aff[L], HC, H // P_MAX)
        sf2 = mhc.streams_fp32(tiles)
        bg_f = mhc.Background(mhc.mixer_gen(sf2, wf, eps, hc_eps, sinkhorn_iters))
        x2 = mhc.combine(sf2, apre, nl.bfloat16)
        x2_rows = _publish_rows_rs(x2, f"mlp_in_L{L}")
        if _ROWSPLIT:  # the MoE reads its own column half of both rows: half of it was written by the peer
            nisa.core_barrier(data=x2_rows, cores=(0, 1))
        moe_sp = None
        if moe_sizes is not None:  # the layer's rows of the sliced store start at these row offsets
            Ll = L % moe_sparse.LSPLIT
            moe_sp = dict(size=int(moe_sizes[L]), layer=L, consts=moe_consts, tsc=tsc_all, touched=moe_touched[L:L + 1, 0:moe_touched.shape[1]],
                          tgu=(tgu0_all if L < moe_sparse.LSPLIT else tgu1_all).view(nl.float8_e4m3),
                          tdn=tdn_all.view(nl.float8_e4m3), gu_base=Ll * moe_sparse.E * 2 * moe_sparse.P,
                          dn_base=L * moe_sparse.E * 2 * moe_sparse.SW)
        mlp_out = dsv41_moe_decode_layer(publish_affinities=debug_route, sparse=moe_sp,
            x_shard=x2_rows, gamma=gamma_all[L], router_weights=router_w_all[L], router_bias=router_b_all[L],
            routed_gate_up_weights=None if moe_sp else rgu_w_all.view(nl.float8_e4m3)[L],
            routed_gate_up_weights_scale=None if moe_sp else rgu_s_all[L],
            routed_down_weights=None if moe_sp else rd_w_all.view(nl.float8_e4m3)[L],
            routed_down_weights_scale=None if moe_sp else rd_s_all[L],
            shared_gate_up_weights=sgu_w_all.view(nl.float8_e4m3)[L], shared_gate_up_weights_scale=sgu_s_all[L],
            shared_down_weights=sd_w_all.view(nl.float8_e4m3)[L], shared_down_weights_scale=sd_s_all[L],
            shared_affinities=shared_affinities, rank_id=rank_id, shared_rank_id=shared_rank_id,
            ep_replica_group=ep_group, tp_replica_group=tp_group, ep_size=ep_size, tp_size=tp_size, top_k=top_k,
            eps=eps, routed_scaling_factor=routed_scaling_factor, swiglu_limit=swiglu_limit, direct_out=True,
            expert_hook=bg_f.step, rs_hook=bg_f.finish)
        if debug_route:
            mlp_out, aff_l = mlp_out
            if prg == 0:
                ra = nl.ndarray((128, 384), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=ra, src=aff_l)
                nisa.dma_copy(dst=dbg_route[L], src=ra)
        fpre, fpost, fcomb = bg_f.finish()  # perf: the FFN mixer is emitted into the MoE ReduceScatter wait
        delta2 = _load_delta(mlp_out)
        tiles = mhc.post(sf2, fpost, fcomb, delta2)
        if debug_trace:
            _publish(trace[L, 1], mhc.mean_streams(mhc.streams_fp32(tiles), nl.bfloat16))
        pre_prev = fpre
    nisa.core_barrier(data=state_r2, cores=(0, 1))
    if debug_trace:
        nisa.core_barrier(data=trace, cores=(0, 1))
    nisa.core_barrier(data=main_hidden, cores=(0, 1))
    # ---- head
    hx = mhc.combine(mhc.streams_fp32(tiles), pre_prev, nl.bfloat16)
    out = nl.ndarray((T_SHARD, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="dsv41_head_in")
    _publish(out, hx)
    nisa.core_barrier(data=out, cores=(0, 1))
    rows = _gather_head_rows(out, vocab_group, T_SHARD, H)
    res = dsv41_head_tail(hidden_states=rows, gamma=norm_w, lm_head_weight_t=lm_head_t,
                                vocab_base=vocab_base, vocab_replica_group=vocab_group,
                                vocab_size=vocab_size, eps=eps, emit_logits=debug_trace or emit_logits,
                                sample=None if smp_keys is None else dict(colhash=smp_colhash, colbias=smp_colbias,
                                                                          keys=smp_keys, inv=smp_inv, neg=smp_neg),
                                logits_out=nl.ndarray((rows.shape[0], lm_head_t.shape[1]), dtype=nl.float32,
                                                      buffer=nl.shared_hbm, name="dsv41_head_logits")
                                if debug_trace or emit_logits else None,
                                filt=None if smp_topk is None else dict(k=smp_topk, p=smp_topp))
    tokens = res[-1]
    if debug_trace or emit_logits:
        nisa.core_barrier(data=res[0], cores=(0, 1))
    if prg == 0:
        nisa.dma_copy(dst=io_tokens, src=tokens)
    nisa.core_barrier(data=io_tokens, cores=(0, 1))
    out = (io_tokens, io_state, io_main_hidden, win_cache, comp_r2, comp_r1, idxk_r2, idxk_r1)
    if emit_logits:
        out = out + (res[0],)
    if dbg_o is not None:
        for t in dbg_o:
            nisa.core_barrier(data=t, cores=(0, 1))
        out = out + dbg_o
    if eng_debug and eng_win is not None:
        out = out + (emb_rows, eng_ids)
    attn_core.DBG_O_OUT[0] = None
    if debug_trace:
        out = out + (res[0], trace)
    if debug_sel:
        if dbg_cv is None:  # scan build: placeholders
            dbg_cv = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm, name="o_dbg_cv")
            dbg_cp = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.shared_hbm, name="o_dbg_cp")
            if prg == 0:
                z_ = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.memset(dst=z_, value=0)
                nisa.dma_copy(dst=dbg_cp, src=z_)
                nisa.dma_copy(dst=dbg_cv, src=z_.view(nl.float32))
        for t in (dbg_cv, dbg_cp, dbg_qr, dbg_w, dbg_pos, dbg_blk):
            nisa.core_barrier(data=t, cores=(0, 1))
        out = out + (dbg_cv, dbg_cp, dbg_qr, dbg_w, dbg_pos, dbg_blk)
    if dbg_route is not None:
        nisa.core_barrier(data=dbg_route, cores=(0, 1))
        out = out + (dbg_route,)
    if idx_flags is not None:
        nisa.core_barrier(data=idx_flags, cores=(0, 1))
        out = out + (idx_flags,)
    if gbad is not None:
        nisa.core_barrier(data=gbad, cores=(0, 1))
        out = out + (gbad,)
    if q_check and row_tidx is not None:
        q_ids = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.shared_hbm, name="o_q_ids")
        q_carry = nl.ndarray((3, 1, 1024), dtype=nl.float32, buffer=nl.shared_hbm, name="o_q_carry")
        if prg == 0:
            nisa.dma_copy(dst=q_ids, src=rids)
            for j in range(3):
                cj = nl.ndarray((1, 1024), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=cj, src=carry_r2[j])
                nisa.dma_copy(dst=q_carry[j], src=cj)
        q_x = nl.ndarray((2, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="o_q_x")
        if prg == 0:
            xj = nl.ndarray((2, H), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=xj, src=q_xsrc)
            nisa.dma_copy(dst=q_x, src=xj)
        for t in (q_ids, q_carry, q_x):
            nisa.core_barrier(data=t, cores=(0, 1))
        out = out + (q_ids, q_carry, q_x)
    if moe_touched is not None:  # (after the queue's check outputs: the touched counts stay the LAST output)
        nisa.core_barrier(data=moe_touched, cores=(0, 1))
        out = out + (moe_touched,)
    return out
