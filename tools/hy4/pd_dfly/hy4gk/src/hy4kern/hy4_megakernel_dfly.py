"""Hy4 one-node decode giga kernel, DFly speculative-decoding variant (a copy of hy4_megakernel.py; merged later).

Adds ``export_full_layers``: the selections (this rank's resident share, global positions, -1 elsewhere) of the
listed full-indexer model layers as one more output ``[len, spec, index_topk]`` int32, the DFly drafter's carry.

The base kernel's description follows.

Hy4 (tencent/Hy4-FP8) one-node decode giga kernel for Trn2 LNC2: one NEFF for a model-layer window.

The GLM-5.2 one-node topology (64 LNC2 ranks, DP1 x CP4 x token16, T_shard = 2 rows a rank, EP64 with 4
block-FP8 experts a rank, a TP8 shared expert, o_proj TP16) with Hy4's differences:

* **Hyper-connections** (hc_mult = 4 residual streams). The four streams of a rank's rows stay in SBUF for the
  whole step, as residual tiles held whole on both programs (``hy4_hc``). Before each sublayer ``hc_pre`` mixes
  them into the sublayer's input (both programs compute it; each publishes its own column half to shared HBM,
  the lane-owned contract of the GLM components); the sublayer returns its delta, which each program loads back
  as a whole tile (own half from HBM, the peer's over ``sendrecv``) and ``hc_post`` adds into every stream with
  that stream's post weight. ``hc_head`` mixes the final streams into the head's input.
* **Attention** with Hy4's learned per-head sinks in the CP combine and the sigmoid output gate before o_proj:
  the patched kernel library's attention layer (``sinks``, ``gate_w``), which takes the HC mix tile directly.
* **Dense layers** {0} only, at Hy4's TP8 intermediate shard (18432 / 8 = 2304), returning the delta.
* **MoE**: the GLM one-node EP64 layer on block-FP8 routed and shared experts, the routed experts' SwiGLU
  clamped at ``swiglu_limit`` (the shared expert is not), returning the delta.
* **Indexer schedule**: full layers ``max(l - offset + 1, 0) % period == 0``; Hy4's indexer_types are period 4,
  offset 2 (0, 1, 5, 9, ..., 77).
* **Head** (optional): hc_head, then the final norm, the vocab-parallel lm_head (all 64 ranks) and the greedy
  argmax (``glm53_mtp_greedy_tail``).

Layer stacks: attention tensors (incl. ``gate_w_all``, ``sinks_all`` and the four HC stacks) use the window's
full layer axis; dense, sparse-MoE and indexer stacks use compact axes, as the GLM kernel's.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from hy4kern.nk import glm_attention_layer
from hy4kern.nk import indexer_residency_masks
from hy4kern.nk import AttentionState
from hy4kern.nk import SelectionCarry

from hy4kern.head import hy4_head_tail
from hy4kern.nk import kernel_assert
from hy4kern.nk import reset_trace_names, unique_name

from hy4kern import hy4_hc
from hy4kern.dense import hy4_dense_decode_layer
from hy4kern.moe import hy4_moe_decode_layer
from hy4kern.nk import _gather_head_rows
from hy4kern.nk import load_lane_residual_lnc2

_ERROR_PREFIX = "[Hy4 Decode Giga Trn2 Kernel]"
_LNC_CORES = (0, 1)
P_MAX = 128
HC_MULT = 4
HIDDEN_SIZE = 6144
SPEC = 8
INDEX_TOPK = 2048
# sendrecv pipes of the HC delta reloads: distinct from every component's (attention 8, 12-15, 17-19; MoE 0-7;
# dense 9; greedy tail 16)
_ATTN_DELTA_PIPE_ID = 10
_MLP_DELTA_PIPE_ID = 11
_STATIC_DMA = {"dge_mode": nisa.dge_mode.none}
import os as _os

# "0": per-layer attention state; "carry": one SelectionCarry per index-share group; "1": that and one kernel-lifetime
# AttentionState
_SHARED_ATTN_STATE = _os.environ.get("HY4_GK_SHARED_ATTN_STATE", "0")


def is_full_layer(model_layer: int, period: int, offset: int) -> bool:
    """Whether a model layer runs its own indexer (else it reuses the last full layer's selection)."""
    return period > 0 and max(model_layer - offset + 1, 0) % period == 0


def layer_plan(num_layers: int, layer_offset: int, period: int, offset: int, dense_layers: int):
    """``(model_layer, is_dense, is_full, full_index, dense_index, sparse_index)`` of each window layer."""
    plan, nf, nd, ns = [], 0, 0, 0
    for layer in range(num_layers):
        m = layer + layer_offset
        full, dense = is_full_layer(m, period, offset), m < dense_layers
        plan.append((m, dense, full, nf if full else None, nd if dense else None, None if dense else ns))
        nf, nd, ns = nf + int(full), nd + int(dense), ns + int(not dense)
    return tuple(plan)


def _publish_lane_half(rows_hbm: nl.NkiTensor, tile: nl.NkiTensor, offset: int = 0, row_stride: int = 0) -> None:
    """Write this program's half of a residual tile ``[P_MAX, T, H1]`` (its partitions = its column half) into HBM
    rows ``[T, H]`` (or, with ``offset`` / ``row_stride``, into rows of a wider tensor)."""
    _, T, h1 = tile.shape
    half = P_MAX // len(_LNC_CORES)
    pid = nl.program_id(0)
    stride = row_stride or P_MAX * h1
    nisa.dma_copy(
        dst=rows_hbm.ap(pattern=[[h1, half], [stride, T], [1, h1]], offset=offset + pid * half * h1),
        src=tile[pid * half : (pid + 1) * half, 0:T, 0:h1],
        **_STATIC_DMA,
    )


def _publish_rows(tile: nl.NkiTensor, name: str) -> nl.NkiTensor:
    """A residual tile as lane-owned shared-HBM rows ``[T, H]``: the GLM components' input contract."""
    _, T, h1 = tile.shape
    out = nl.ndarray((T, P_MAX * h1), dtype=tile.dtype, buffer=nl.shared_hbm, name=unique_name(name))
    _publish_lane_half(out, tile)
    return out


def _load_streams_lnc2(streams_hbm: nl.NkiTensor, pipe_id: int) -> list:
    """HBM ``[T, n, H]`` lane-owned streams -> n whole stream tiles on both programs."""
    T, n, H = streams_hbm.shape
    h1 = H // P_MAX
    half = P_MAX // 2
    pid = nl.program_id(0)
    own, peer = pid * half, (1 - pid) * half
    tiles = []
    for s in range(n):
        flat = nl.ndarray((P_MAX, T * h1), dtype=streams_hbm.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=flat[own : own + half, 0 : T * h1],
            src=streams_hbm.ap(pattern=[[h1, half], [n * H, T], [1, h1]], offset=s * H + own * h1),
            **_STATIC_DMA,
        )
        nisa.sendrecv(
            src=flat[own : own + half, 0 : T * h1],
            dst=flat[peer : peer + half, 0 : T * h1],
            send_to_rank=1 - pid,
            recv_from_rank=1 - pid,
            pipe_id=pipe_id,
        )
        tiles.append(flat.reshape((P_MAX, T, h1)))
    return tiles


def _store_streams(dst: nl.NkiTensor, tiles: list, base: int) -> None:
    """This program's halves of the stream tiles into ``dst`` rows ``[.., T, n, H]`` at element offset ``base``."""
    n = len(tiles)
    _, _, h1 = tiles[0].shape
    H = P_MAX * h1
    for s, t in enumerate(tiles):
        _publish_lane_half(dst, t, offset=base + s * H, row_stride=n * H)


def _export_selection(dst: nl.NkiTensor, k: int, sel: nl.NkiTensor, spec: int, topk: int) -> None:
    """Copy a published selection ``[spec, topk]`` (shared HBM) into ``dst[k]``: each program its half of the rows,
    through SBUF (both programs publish the identical selection, so each reads its own write)."""
    rows = spec // len(_LNC_CORES)
    r0 = nl.program_id(0) * rows
    t = nl.ndarray((rows, topk), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=sel[r0:r0 + rows, 0:topk], **_STATIC_DMA)
    nisa.dma_copy(dst=dst[k, r0:r0 + rows, 0:topk], src=t, **_STATIC_DMA)


@nki.jit
def hy4_dfly_decode_giga_kernel_trn2(
    x_shard: nl.NkiTensor,
    input_norm_w_all: nl.NkiTensor,
    wq_a_all: nl.NkiTensor,
    wkv_a_all: nl.NkiTensor,
    q_norm_w_all: nl.NkiTensor,
    kv_norm_w_all: nl.NkiTensor,
    wq_b_all: nl.NkiTensor,
    q_absorb_w_all: nl.NkiTensor,
    out_absorb_w_all: nl.NkiTensor,
    o_proj_w_all: nl.NkiTensor,
    gate_w_all: nl.NkiTensor,
    sinks_all: nl.NkiTensor,
    hc_attn_fn_all: nl.NkiTensor,
    hc_attn_affine_all: nl.NkiTensor,
    hc_mlp_fn_all: nl.NkiTensor,
    hc_mlp_affine_all: nl.NkiTensor,
    cos: nl.NkiTensor,
    sin: nl.NkiTensor,
    idx_wq_b_all: nl.NkiTensor,
    idx_wk_all: nl.NkiTensor,
    idx_k_norm_w_all: nl.NkiTensor,
    idx_k_norm_b_all: nl.NkiTensor,
    idx_weights_proj_all: nl.NkiTensor,
    idx_cos: nl.NkiTensor,
    idx_sin: nl.NkiTensor,
    kv_cache_all: nl.NkiTensor,
    idx_k_cache_all: nl.NkiTensor,
    kv_new_slot_mapping: nl.NkiTensor,
    block_table: nl.NkiTensor,
    positions: nl.NkiTensor,
    idx_new_slot_mapping: nl.NkiTensor,
    idx_positions: nl.NkiTensor,
    key_offset: nl.NkiTensor,
    cp_pos_offset: nl.NkiTensor,
    gamma_all: nl.NkiTensor,
    router_weights_all: nl.NkiTensor,
    router_bias_all: nl.NkiTensor,
    routed_gate_up_weights_all: nl.NkiTensor,  # None with moe_sizes (touched-only experts)
    routed_gate_up_weights_scale_all: nl.NkiTensor,  # None with moe_sizes (touched-only experts)
    routed_down_weights_all: nl.NkiTensor,  # None with moe_sizes (touched-only experts)
    routed_down_weights_scale_all: nl.NkiTensor,  # None with moe_sizes (touched-only experts)
    shared_gate_up_weights_all: nl.NkiTensor,
    shared_gate_up_weights_scale_all: nl.NkiTensor,
    shared_down_weights_all: nl.NkiTensor,
    shared_down_weights_scale_all: nl.NkiTensor,
    shared_affinities: nl.NkiTensor,
    dense_gamma_all: nl.NkiTensor,
    dense_gate_weights_all: nl.NkiTensor,
    dense_up_weights_all: nl.NkiTensor,
    dense_down_weights_all: nl.NkiTensor,
    rank_id: nl.NkiTensor,
    shared_rank_id: nl.NkiTensor,
    token_replica_group: ReplicaGroup,
    cp_replica_group: ReplicaGroup,
    key_replica_group: ReplicaGroup,
    oproj_replica_group: ReplicaGroup,
    ep_replica_group: ReplicaGroup,
    tp_replica_group: ReplicaGroup,
    num_layers: int,
    layer_offset: int,
    index_share_period: int,
    index_skip_topk_offset: int,
    dense_layers: int,
    cp_degree: int,
    head_shard: int,
    token_shard: int,
    key_size: int,
    num_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    idx_n_heads: int,
    idx_rope_dim: int,
    index_topk: int,
    spec: int,
    softmax_scale: float,
    kv_scale: float,
    rms_norm_eps: float,
    latent_norm_eps: float,
    idx_norm_eps: float,
    hc_eps: float,
    hc_magnitude: float,
    ep_size: int,
    tp_size: int,
    top_k: int,
    routed_scaling_factor: float,
    swiglu_limit: float,
    prev_gather_indices: nl.NkiTensor = None,
    prev_positions_km: nl.NkiTensor = None,
    hc_head_fn: nl.NkiTensor = None,
    hc_head_affine: nl.NkiTensor = None,
    model_norm_w: nl.NkiTensor = None,
    lm_head_weight_t: nl.NkiTensor = None,
    head_vocab_base: nl.NkiTensor = None,
    vocab_replica_group: ReplicaGroup = None,
    vocab_size: int = 0,
    indexer_key_limit: int = 0,
    emit_streams_trace: bool = False,
    streams_in: nl.NkiTensor = None,
    idx_rr_block: int = 0,
    export_full_layers: tuple = (),
    dfly_x_draft: nl.NkiTensor = None,
    dfly_fuse_mask: nl.NkiTensor = None,
    dfly_bonus_embed: nl.NkiTensor = None,
    dfly_prev_out: nl.NkiTensor = None,
    dfly_acc_row: nl.NkiTensor = None,
    dfly_prev_selections: nl.NkiTensor = None,
    dfly_block_selection: nl.NkiTensor = None,
    dfly_input_norm_w_all: nl.NkiTensor = None,
    dfly_wq_a_all: nl.NkiTensor = None,
    dfly_wkv_a_all: nl.NkiTensor = None,
    dfly_q_norm_w_all: nl.NkiTensor = None,
    dfly_kv_norm_w_all: nl.NkiTensor = None,
    dfly_wq_b_all: nl.NkiTensor = None,
    dfly_q_absorb_w_all: nl.NkiTensor = None,
    dfly_out_absorb_w_all: nl.NkiTensor = None,
    dfly_o_proj_w_all: nl.NkiTensor = None,
    dfly_gate_w_all: nl.NkiTensor = None,
    dfly_sinks_all: nl.NkiTensor = None,
    dfly_dense_gamma_all: nl.NkiTensor = None,
    dfly_dense_gate_weights_all: nl.NkiTensor = None,
    dfly_dense_up_weights_all: nl.NkiTensor = None,
    dfly_dense_down_weights_all: nl.NkiTensor = None,
    dfly_enorm_w: nl.NkiTensor = None,
    dfly_hnorm_w: nl.NkiTensor = None,
    dfly_fusion_gate: nl.NkiTensor = None,
    dfly_final_norm_w: nl.NkiTensor = None,
    dfly_hidden_norm_w: nl.NkiTensor = None,
    dfly_embed_norm_w: nl.NkiTensor = None,
    dfly_eh_proj_w: nl.NkiTensor = None,
    dfly_corr_gate_w: nl.NkiTensor = None,
    dfly_corr_up_w: nl.NkiTensor = None,
    dfly_corr_down_w: nl.NkiTensor = None,
    dfly_corr_gate_up_w: nl.NkiTensor = None,
    dfly_kv_layers: tuple = (),
    dfly_tp_slot: nl.NkiTensor = None,
    dfly_ids: nl.NkiTensor = None,
    dfly_pair_row: nl.NkiTensor = None,
    dfly_slot_rank: nl.NkiTensor = None,
    dfly_io_out: nl.NkiTensor = None,
    dfly_io_streams: nl.NkiTensor = None,
    dfly_io_selections: nl.NkiTensor = None,
    dfly_io_hidden: nl.NkiTensor = None,
    dfly_io_drafts: nl.NkiTensor = None,
    dfly_io_logits: nl.NkiTensor = None,
    dfly_io_tokens: nl.NkiTensor = None,
    dfly_bonus_embed2: nl.NkiTensor = None,
    dfly_sample_colhash: nl.NkiTensor = None,
    dfly_sample_colbias: nl.NkiTensor = None,
    dfly_sample_keys: nl.NkiTensor = None,
    dfly_sample_inv: nl.NkiTensor = None,
    dfly_sample_neg: nl.NkiTensor = None,
    dfly_row0: nl.NkiTensor = None,
    embed_tokens_w: nl.NkiTensor = None,
    embed_vocab_base: nl.NkiTensor = None,
    dfly_in_kernel_drafts: bool = False,
    dfly_num_drafts: int = 6,
    dfly_pad_id: int = 120009,
    moe_ts_gu0: nl.NkiTensor = None,
    moe_ts_gu1: nl.NkiTensor = None,
    moe_ts_gu2: nl.NkiTensor = None,
    moe_ts_dn0: nl.NkiTensor = None,
    moe_ts_dn1: nl.NkiTensor = None,
    moe_tsc: nl.NkiTensor = None,
    moe_ctab: nl.NkiTensor = None,
    moe_live: nl.NkiTensor = None,
    moe_io_touched: nl.NkiTensor = None,
    moe_sizes: tuple = (),
    moe_shared_first: bool = False,
):
    """Run a contiguous Hy4 model-layer window on one rank (two LNC2 programs).

    Args:
        x_shard: ``[T, H]`` bf16, the rank's embedded rows: the four streams start as copies of it. None when
            ``streams_in`` is given.
        streams_in: ``[T, n, H]`` bf16, the window's entry streams (a window that starts mid-model), or None.
        hc_*_fn_all: ``[L, 2 n, n H]`` fp32 mixers; ``hc_*_affine_all`` ``[L, 2, 2 n]`` fp32 (row 0 each mixing
            row's scale, row 1 its base).
        gate_w_all: ``[L, H, nh_out v_head_dim]`` bf16; ``sinks_all`` ``[L, 1, nh_out]`` fp32: the output gate
            columns and sinks of this rank's o_proj heads.
        prev_gather_indices, prev_positions_km: the carried selection when the window starts on a shared layer.
        hc_head_fn, hc_head_affine: ``[n, n H]`` / ``[2, n]`` fp32, the head mixer; with ``model_norm_w``,
            ``lm_head_weight_t`` ``[H, V_s]``, ``head_vocab_base`` ``[1, 1]`` int32, ``vocab_replica_group`` and
            ``vocab_size`` also the head.
        emit_streams_trace: also return every layer's exit streams.

    Returns:
        ``(out, streams_out, kv_cache_all, idx_k_cache_all[, streams_trace][, logits, tokens])``: ``out``
        ``[T, H]`` bf16 is the head mixer's output when ``hc_head_fn`` is given (before the final norm), else
        stream 0; ``streams_out`` ``[T, n, H]`` the exit streams; ``streams_trace`` ``[L, T, n, H]``;
        ``logits`` ``[T_all, V_s]`` fp32 this rank's vocab shard for every rank's rows, ``tokens`` ``[T_all, 1]``
        uint32 the greedy tokens.
    """
    reset_trace_names()
    kernel_assert(nl.num_programs(axes=0) == 2, f"{_ERROR_PREFIX} requires an LNC2 launch")
    kernel_assert(block_table.shape[0] == 1, f"{_ERROR_PREFIX} one sequence per CP group (CP4)")
    dfly_hidden = None
    dfly_drafts = None
    if dfly_x_draft is not None:
        # S3a: the DFly drafter block over the verify's positions, before the trunk (its block keys go into the
        # target layers' caches at the verify's slots; the trunk's own writes there come later in this call)
        from hy4kern.hy4_dfly import dfly_draft_block

        _dfly_w = dict(dfly_input_norm_w_all=dfly_input_norm_w_all, dfly_wq_a_all=dfly_wq_a_all, dfly_wkv_a_all=dfly_wkv_a_all, dfly_q_norm_w_all=dfly_q_norm_w_all, dfly_kv_norm_w_all=dfly_kv_norm_w_all, dfly_wq_b_all=dfly_wq_b_all, dfly_q_absorb_w_all=dfly_q_absorb_w_all, dfly_out_absorb_w_all=dfly_out_absorb_w_all, dfly_o_proj_w_all=dfly_o_proj_w_all, dfly_gate_w_all=dfly_gate_w_all, dfly_sinks_all=dfly_sinks_all, dfly_dense_gamma_all=dfly_dense_gamma_all, dfly_dense_gate_weights_all=dfly_dense_gate_weights_all, dfly_dense_up_weights_all=dfly_dense_up_weights_all, dfly_dense_down_weights_all=dfly_dense_down_weights_all, dfly_enorm_w=dfly_enorm_w, dfly_hnorm_w=dfly_hnorm_w, dfly_fusion_gate=dfly_fusion_gate, dfly_final_norm_w=dfly_final_norm_w, dfly_hidden_norm_w=dfly_hidden_norm_w, dfly_embed_norm_w=dfly_embed_norm_w, dfly_eh_proj_w=dfly_eh_proj_w, dfly_corr_gate_w=dfly_corr_gate_w, dfly_corr_up_w=dfly_corr_up_w, dfly_corr_down_w=dfly_corr_down_w, dfly_corr_gate_up_w=dfly_corr_gate_up_w)
        dfly_hidden = dfly_draft_block(
            x_draft=dfly_x_draft, fuse_mask=dfly_fuse_mask, bonus_embed=dfly_bonus_embed, prev_out=dfly_prev_out,
            acc_row=dfly_acc_row, prev_selections=dfly_prev_selections, block_selection=dfly_block_selection,
            model_norm_w=model_norm_w, w=_dfly_w, kv_cache_all=kv_cache_all,
            kv_layers=tuple(int(m) - layer_offset for m in dfly_kv_layers),
            attn_args=dict(
                cos=cos, sin=sin, kv_new_slot_mapping=kv_new_slot_mapping, block_table=block_table,
                positions=positions, cp_pos_offset=cp_pos_offset, token_replica_group=token_replica_group,
                cp_replica_group=cp_replica_group, key_replica_group=key_replica_group,
                oproj_replica_group=oproj_replica_group, cp_degree=cp_degree, head_shard=head_shard,
                token_shard=token_shard, key_size=key_size, num_heads=num_heads, qk_nope_head_dim=qk_nope_head_dim,
                qk_rope_head_dim=qk_rope_head_dim, kv_lora_rank=kv_lora_rank, idx_n_heads=idx_n_heads,
                idx_rope_dim=idx_rope_dim, index_topk=index_topk, spec=spec, softmax_scale=softmax_scale,
                kv_scale=kv_scale, input_norm_eps=rms_norm_eps, latent_norm_eps=latent_norm_eps,
                idx_norm_eps=idx_norm_eps, indexer_key_limit=indexer_key_limit),
            cp_replica_group=cp_replica_group, tp_replica_group=tp_replica_group, eps=rms_norm_eps, spec=spec,
            index_topk=index_topk, cap=index_topk // 2)
        if dfly_in_kernel_drafts:
            # S3b: the correction chain's drafts, and the verify rows [bonus, drafts, pad] embedded in-kernel
            from hy4kern.hy4_dfly import dfly_chain, verify_rows

            dfly_drafts = dfly_chain(
                # the slot's first rank: every CP rank of a slot embeds / verifies the same (that rank's) drafts
                hs=dfly_hidden, bonus_embed=dfly_bonus_embed, tp_slot=dfly_tp_slot,
                rank_id=dfly_slot_rank if dfly_slot_rank is not None else rank_id, w=_dfly_w,
                lm_head_weight_t=lm_head_weight_t, head_vocab_base=head_vocab_base, embed_table=embed_tokens_w,
                embed_vocab_base=embed_vocab_base, cp_replica_group=cp_replica_group,
                tp_replica_group=tp_replica_group, vocab_replica_group=vocab_replica_group, vocab_size=vocab_size,
                eps=rms_norm_eps, num_drafts=dfly_num_drafts, pair_row=dfly_pair_row, bonus_embed2=dfly_bonus_embed2)
            x_shard, _ids = verify_rows(
                drafts=dfly_drafts, host_ids=dfly_ids,
                rank_id=dfly_slot_rank if dfly_slot_rank is not None else rank_id, row0=dfly_row0,
                embed_table=embed_tokens_w, embed_vocab_base=embed_vocab_base, cp_replica_group=cp_replica_group,
                spec=spec, t_shard=x_shard.shape[0])
    n = HC_MULT
    if streams_in is not None:
        T, n_in, H = streams_in.shape
        kernel_assert(n_in == n, f"{_ERROR_PREFIX} streams_in must hold {n} streams")
        tiles = _load_streams_lnc2(streams_in, _ATTN_DELTA_PIPE_ID)
    else:
        T, H = x_shard.shape
        x0 = load_lane_residual_lnc2(x_shard, _ATTN_DELTA_PIPE_ID)
        tiles = [x0] * n
    kernel_assert(H == HIDDEN_SIZE, f"{_ERROR_PREFIX} hidden size {H}")
    h1 = H // P_MAX

    streams_trace = None
    if emit_streams_trace:
        streams_trace = nl.ndarray(
            (num_layers, T, n, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name("hy4_streams_trace")
        )

    plan = layer_plan(num_layers, layer_offset, index_share_period, index_skip_topk_offset, dense_layers)
    idx_mask_add = None
    if any(p[2] for p in plan):
        idx_mask_add = indexer_residency_masks(idx_positions, idx_k_cache_all[0], spec, idx_new_slot_mapping,
                                               idx_rr_block)
    carried_indices = prev_gather_indices
    carried_positions_km = prev_positions_km
    kernel_assert(
        plan[0][2] or carried_indices is not None,
        f"{_ERROR_PREFIX} a window starting on a shared layer needs the carried selection",
    )

    # Kernel-lifetime attention state (collective destinations, constant tiles) shared by every layer, and the MLA
    # tables an index-share group derives from its selection once (HY4_GK_SHARED_ATTN_STATE=0: per layer). Per-layer
    # state ran the 78-layer compile out of SBUF (the backend's address rotation failed to reallocate).
    # The resident select (idx_rr_block > 0: the indexer keys dealt on the latent's blocks, the serving layout) needs
    # the share group's selection carry.
    export_full_layers = tuple(int(m) for m in export_full_layers)
    selections_out = None
    if export_full_layers:
        kernel_assert(all(plan[m - layer_offset][2] for m in export_full_layers if 0 <= m - layer_offset < num_layers),
                      f"{_ERROR_PREFIX} export_full_layers must be full-indexer layers")
        selections_out = nl.ndarray((len(export_full_layers), spec, index_topk), dtype=nl.int32,
                                    buffer=nl.shared_hbm, name=unique_name("hy4_dfly_selections_out"))
    # HY4_GK_MOE_SPARSE: touched-only routed experts (moe_sparse.py). moe_sizes = the compiled slot count of every MoE
    # layer (this program variant); moe_ts_* the TP-sliced store's tensors (hy4store/store_moe_ts.py), moe_live [128, 1]
    # fp32 the step's live-row mask, moe_io_touched [77, 4] fp32 the persistent output (per program: experts touched
    # by a live row, overflow-region trips), written in place.
    moe_sizes = tuple(int(k) for k in moe_sizes)
    if moe_sizes:
        from hy4kern import moe_sparse as _ms

        kernel_assert(len(moe_sizes) == sum(1 for p_ in plan if not p_[1]) and layer_offset == 0,
                      f"{_ERROR_PREFIX} moe_sizes: one size a MoE layer of the whole model")
        # (the selection's constant tiles are loaded by each MoE layer: held for the whole call, their 11 KB a
        # partition did not fit next to the attention's kernel-lifetime state - the backend's SBUF allocation failed)
        moe_gu = [t.view(nl.float8_e4m3) for t in (moe_ts_gu0, moe_ts_gu1, moe_ts_gu2) if t is not None]
        moe_dn = [t.view(nl.float8_e4m3) for t in (moe_ts_dn0, moe_ts_dn1) if t is not None]
    shared_state = _SHARED_ATTN_STATE != "0" or idx_rr_block > 0
    own_keys = AttentionState() if _SHARED_ATTN_STATE == "1" else None
    selection_carry = None
    for layer, (model_layer, is_dense, is_full, full_index, dense_index, sparse_index) in enumerate(plan):
        if shared_state and is_full:
            selection_carry = SelectionCarry()
        # ---- attention: HC pre -> attention (norm inside) -> HC post
        x_tile, post = hy4_hc.hc_pre(
            tiles, hc_attn_fn_all[layer], hc_attn_affine_all[layer], rms_norm_eps, hc_eps, hc_magnitude
        )
        attn_out, selection, selection_km, _kv, _idx = glm_attention_layer(
            x_shard=x_tile,
            x_tile=x_tile,
            input_norm_w=input_norm_w_all[layer],
            wq_a=wq_a_all[layer],
            wkv_a=wkv_a_all[layer],
            q_norm_w=q_norm_w_all[layer],
            kv_norm_w=kv_norm_w_all[layer],
            wq_b=wq_b_all[layer],
            q_absorb_w=q_absorb_w_all[layer],
            out_absorb_w=out_absorb_w_all[layer],
            o_proj_w=o_proj_w_all[layer],
            cos=cos,
            sin=sin,
            idx_wq_b=idx_wq_b_all[full_index] if is_full else None,
            idx_wk=idx_wk_all[full_index] if is_full else None,
            idx_k_norm_w=idx_k_norm_w_all[full_index] if is_full else None,
            idx_k_norm_b=idx_k_norm_b_all[full_index] if is_full else None,
            idx_weights_proj=idx_weights_proj_all[full_index] if is_full else None,
            idx_cos=idx_cos if is_full else None,
            idx_sin=idx_sin if is_full else None,
            kv_cache=kv_cache_all[layer],
            kv_new_slot_mapping=kv_new_slot_mapping,
            block_table=block_table,
            positions=positions,
            idx_k_cache=idx_k_cache_all[full_index] if is_full else None,
            idx_new_slot_mapping=idx_new_slot_mapping if is_full else None,
            idx_positions=idx_positions if is_full else None,
            idx_mask_add=idx_mask_add if is_full else None,
            key_offset=key_offset if is_full else None,
            cp_pos_offset=cp_pos_offset,
            token_replica_group=token_replica_group,
            cp_replica_group=cp_replica_group,
            key_replica_group=key_replica_group,
            oproj_replica_group=oproj_replica_group,
            cp_degree=cp_degree,
            head_shard=head_shard,
            token_shard=token_shard,
            key_size=key_size,
            num_heads=num_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            kv_lora_rank=kv_lora_rank,
            idx_n_heads=idx_n_heads,
            idx_rope_dim=idx_rope_dim,
            index_topk=index_topk,
            spec=spec,
            softmax_scale=softmax_scale,
            kv_scale=kv_scale,
            input_norm_eps=rms_norm_eps,
            latent_norm_eps=latent_norm_eps,
            idx_norm_eps=idx_norm_eps,
            prev_gather_indices=None if is_full else carried_indices,
            prev_positions_km=None if is_full else carried_positions_km,
            indexer_key_limit=indexer_key_limit,
            own_keys=own_keys,
            selection_carry=selection_carry,
            resident_select=idx_rr_block > 0,
            idx_rr_block=idx_rr_block,
            sinks=sinks_all[layer],
            gate_w=gate_w_all[layer],
        )
        carried_indices = selection.reshape((spec, index_topk))
        carried_positions_km = selection_km
        if is_full and model_layer in export_full_layers:
            for k_exp, m_exp in enumerate(export_full_layers):
                if m_exp == model_layer:
                    _export_selection(selections_out, k_exp, carried_indices, spec, index_topk)
        delta = load_lane_residual_lnc2(attn_out, _ATTN_DELTA_PIPE_ID)
        tiles = hy4_hc.hc_post(tiles, post, delta)

        # ---- MLP: HC pre -> dense or MoE (norm inside) -> HC post
        x_tile, post = hy4_hc.hc_pre(
            tiles, hc_mlp_fn_all[layer], hc_mlp_affine_all[layer], rms_norm_eps, hc_eps, hc_magnitude
        )
        x_rows = _publish_rows(x_tile, f"hy4_mlp_in_L{model_layer}")
        if is_dense:
            mlp_out = hy4_dense_decode_layer(
                x_shard=x_rows,
                gamma=dense_gamma_all[dense_index],
                gate_weights=dense_gate_weights_all[dense_index],
                up_weights=dense_up_weights_all[dense_index],
                down_weights=dense_down_weights_all[dense_index],
                tp_replica_group=tp_replica_group,
                eps=rms_norm_eps,
                add_residual=False,
            )
        elif moe_sizes:
            mlp_out = hy4_moe_decode_layer(
                x_shard=x_rows,
                gamma=gamma_all[sparse_index],
                router_weights=router_weights_all[sparse_index],
                router_bias=router_bias_all[sparse_index],
                routed_gate_up_weights=None,
                routed_gate_up_weights_scale=None,
                routed_down_weights=None,
                routed_down_weights_scale=None,
                shared_gate_up_weights=shared_gate_up_weights_all.view(nl.float8_e4m3)[sparse_index],
                shared_gate_up_weights_scale=shared_gate_up_weights_scale_all[sparse_index],
                shared_down_weights=shared_down_weights_all.view(nl.float8_e4m3)[sparse_index],
                shared_down_weights_scale=shared_down_weights_scale_all[sparse_index],
                shared_affinities=shared_affinities,
                rank_id=rank_id,
                shared_rank_id=shared_rank_id,
                ep_replica_group=ep_replica_group,
                tp_replica_group=tp_replica_group,
                ep_size=ep_size,
                tp_size=tp_size,
                top_k=top_k,
                eps=rms_norm_eps,
                routed_scaling_factor=routed_scaling_factor,
                swiglu_limit=swiglu_limit,
                sparse=dict(
                    size=moe_sizes[sparse_index], layer=sparse_index, ctab=moe_ctab, live=moe_live,
                    tgu=moe_gu[sparse_index // _ms.LSPLIT], tdn=moe_dn[sparse_index // _ms.LSPLIT_DN], tsc=moe_tsc,
                    gu_base=(sparse_index % _ms.LSPLIT) * _ms.E * 2 * _ms.P,
                    dn_base=(sparse_index % _ms.LSPLIT_DN) * _ms.E * 2 * _ms.SW,
                    touched=None if moe_io_touched is None else moe_io_touched[sparse_index:sparse_index + 1, 0:4],
                    shared_first=moe_shared_first),
            )
        else:
            mlp_out = hy4_moe_decode_layer(
                x_shard=x_rows,
                gamma=gamma_all[sparse_index],
                router_weights=router_weights_all[sparse_index],
                router_bias=router_bias_all[sparse_index],
                routed_gate_up_weights=routed_gate_up_weights_all.view(nl.float8_e4m3)[sparse_index],
                routed_gate_up_weights_scale=routed_gate_up_weights_scale_all[sparse_index],
                routed_down_weights=routed_down_weights_all.view(nl.float8_e4m3)[sparse_index],
                routed_down_weights_scale=routed_down_weights_scale_all[sparse_index],
                shared_gate_up_weights=shared_gate_up_weights_all.view(nl.float8_e4m3)[sparse_index],
                shared_gate_up_weights_scale=shared_gate_up_weights_scale_all[sparse_index],
                shared_down_weights=shared_down_weights_all.view(nl.float8_e4m3)[sparse_index],
                shared_down_weights_scale=shared_down_weights_scale_all[sparse_index],
                shared_affinities=shared_affinities,
                rank_id=rank_id,
                shared_rank_id=shared_rank_id,
                ep_replica_group=ep_replica_group,
                tp_replica_group=tp_replica_group,
                ep_size=ep_size,
                tp_size=tp_size,
                top_k=top_k,
                eps=rms_norm_eps,
                routed_scaling_factor=routed_scaling_factor,
                swiglu_limit=swiglu_limit,
            )
        delta = load_lane_residual_lnc2(mlp_out, _MLP_DELTA_PIPE_ID)
        tiles = hy4_hc.hc_post(tiles, post, delta)
        if emit_streams_trace:
            _store_streams(streams_trace, tiles, layer * T * n * H)

    streams_out = nl.ndarray((T, n, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name("hy4_streams_out"))
    _store_streams(streams_out, tiles, 0)
    out = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name("hy4_out"))
    head_x = hy4_hc.hc_head(tiles, hc_head_fn, hc_head_affine, rms_norm_eps, hc_eps) if hc_head_fn is not None else tiles[0]
    _publish_lane_half(out, head_x)
    nisa.core_barrier(data=streams_out, cores=_LNC_CORES)
    nisa.core_barrier(data=out, cores=_LNC_CORES)
    results = [out, streams_out, kv_cache_all, idx_k_cache_all]
    if emit_streams_trace:
        nisa.core_barrier(data=streams_trace, cores=_LNC_CORES)
        results.append(streams_trace)
    if selections_out is not None:
        nisa.core_barrier(data=selections_out, cores=_LNC_CORES)
        results.append(selections_out)
    if dfly_hidden is not None:
        results.append(dfly_hidden)
    if dfly_drafts is not None:
        results.append(dfly_drafts)
    if moe_sizes and moe_io_touched is not None:
        # written in place by the MoE layers (each program its two columns); after the drafts, so the outputs the
        # runtime indexes (0, 4, 6, -2, -1) keep their places
        nisa.core_barrier(data=moe_io_touched, cores=_LNC_CORES)
        results.append(moe_io_touched)
    if lm_head_weight_t is not None:
        kernel_assert(hc_head_fn is not None and model_norm_w is not None, f"{_ERROR_PREFIX} the head needs its mixer")
        rows = _gather_head_rows(out, vocab_replica_group, T, H)
        logits, tokens = hy4_head_tail(
            hidden_states=rows,
            gamma=model_norm_w,
            lm_head_weight_t=lm_head_weight_t,
            vocab_base=head_vocab_base,
            vocab_replica_group=vocab_replica_group,
            vocab_size=vocab_size,
            eps=rms_norm_eps,
            emit_logits=True,
            # in-kernel sampling: with the dfly_sample_* inputs the tokens are the platform sampler's Gumbel-max draw
            # (mtp_greedy_tail.gumbel_scores; the runtime passes them for steps whose rows are all unfiltered)
            sample=(None if dfly_sample_keys is None else
                    dict(colhash=dfly_sample_colhash, colbias=dfly_sample_colbias, keys=dfly_sample_keys,
                         inv=dfly_sample_inv, neg=dfly_sample_neg)),
        )
        results += [logits, tokens]
    if dfly_io_out is not None:
        # persistent output buffers (inputs, returned in place): every call has the same IO address set, so the
        # runtime builds the kernel's DMA rings once (a new set rebuilt ~350 MB of descriptors, ~270 ms)
        # each program copies exactly what it wrote: the lane-owned rows by column half, the selections by row half,
        # the replicated drafts / tokens whole (an unnamed shared tensor is not shared between the programs)
        outs = [(dfly_io_out, "cols"), (dfly_io_streams, "cols"), None, None] + ([None] if emit_streams_trace else [])
        if selections_out is not None:
            outs.append((dfly_io_selections, "spec_rows"))
        if dfly_hidden is not None:
            outs.append((dfly_io_hidden, "cols"))
        if dfly_drafts is not None:
            outs.append((dfly_io_drafts, "all"))
        if moe_sizes and moe_io_touched is not None:
            outs.append(None)
        if lm_head_weight_t is not None:
            outs += [(dfly_io_logits, "cols"), (dfly_io_tokens, "all")]
        final = []
        for res_t, spec_buf in zip(results, outs):
            if spec_buf is None:
                final.append(res_t)
                continue
            _copy_into(spec_buf[0], res_t, spec_buf[1], spec)
            final.append(spec_buf[0])
        results = final
    return tuple(results)


def _copy_into(dst: nl.NkiTensor, src: nl.NkiTensor, mode: str, spec: int) -> None:
    """``dst`` <- ``src`` (same shape and dtype, HBM) through SBUF, the part this program wrote: ``cols`` the column
    half of the 2-D view [rows, last dim] (lane-owned rows, the logits shard), ``spec_rows`` rows [p spec/2, (p+1)
    spec/2) of each [spec, topk] (the selection export), ``all`` everything (replicated on both programs)."""
    kernel_assert(tuple(dst.shape) == tuple(src.shape), f"{_ERROR_PREFIX} output buffer {dst.shape} != {src.shape}")
    shape = tuple(src.shape)
    pid = nl.program_id(0)
    C = shape[-1]
    R = 1
    for d in shape[:-1]:
        R *= d
    s2 = src.reshape((R, C))
    d2 = dst.reshape((R, C))
    blocks = []  # (row start, rows, col start, cols)
    if mode == "cols":
        half = C // 2
        blocks = [(0, R, pid * half, half)]
    elif mode == "spec_rows":
        rows = spec // 2
        blocks = [(layer * spec + pid * rows, rows, 0, C) for layer in range(R // spec)]
    else:
        blocks = [(0, R, 0, C)]
    CH = 4096
    for r0, nr, c0, nc in blocks:
        for a in range(r0, r0 + nr, P_MAX):
            rr = min(P_MAX, r0 + nr - a)
            for b in range(c0, c0 + nc, CH):
                cc = min(CH, c0 + nc - b)
                t = nl.ndarray((P_MAX, CH), dtype=src.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=t[0:rr, 0:cc], src=s2[a:a + rr, b:b + cc])
                nisa.dma_copy(dst=d2[a:a + rr, b:b + cc], src=t[0:rr, 0:cc])
    nisa.core_barrier(data=dst, cores=_LNC_CORES)
