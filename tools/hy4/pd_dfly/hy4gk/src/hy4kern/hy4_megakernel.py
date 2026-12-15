"""Hy4 (tencent/Hy4-FP8) one-node decode giga kernel for Trn2 LNC2: one NEFF for a model-layer window.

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


@nki.jit
def hy4_decode_giga_kernel_trn2(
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
    routed_gate_up_weights_all: nl.NkiTensor,
    routed_gate_up_weights_scale_all: nl.NkiTensor,
    routed_down_weights_all: nl.NkiTensor,
    routed_down_weights_scale_all: nl.NkiTensor,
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
        )
        results += [logits, tokens]
    return tuple(results)
