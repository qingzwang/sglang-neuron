"""Hy4's DFly drafter block inside the one-node decode giga kernel (stage S3a: the block's hidden states).

Semantics: sglang_neuron/models/hy4/dfly.py DFlyStep, the torch reference dfly/dfly_ref.py. A block of the slot's 8
rows at the verify's positions P .. P + 7 (row 7 padding): row 0 the bonus embedding fused with the target's final
hidden of the last call's accepted row n (``x0 + gate * eh_proj([enorm(x0), hnorm(norm(hc_head_mix_n))])``), rows
1-6 the mask embedding; 5 dense pre-norm layers, each the library attention layer with the draft layer's weights over the
cache of its target layer (61, 65, 69, 73, 77) and the dense TP8 MLP; then the final norm.

Each draft layer's selection: the target layer's selection of row n from the LAST call (the exported resident share
of this rank, ``prev_selections``; at CP4 a share fills only slots [0, 1024), the resident capacity, the rest are
dead) in slots [0, 1024) of every row, and in slots [1024, 2048) the host's ``block_selection`` (row j: positions
P .. P + j, then -1): the block's own keys, causal, which the attention takes as current-step keys (it writes them
into the target cache at the verify's slots; the verify that follows in the same call overwrites them). Positions
another CP rank holds are masked here and attended there, as for the target's selections.

Lane-owned LNC2 contract throughout (each program owns a column half of the HBM rows), as the trunk's components.
"""

import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from hy4kern.nk import glm_attention_layer

from hy4kern.nk import mtp_prologue
from hy4kern.nk import kernel_assert
from hy4kern.nk import unique_name

from hy4kern.dense import hy4_dense_decode_layer
from hy4kern.nk import _all_gather_columns_lnc2, _gather_head_rows, _int32_add, _int32_constant, _rms_norm_rows

import os as _os

_LNC_CORES = (0, 1)
P_MAX = 128
# timing ablations only (wrong drafts): "noattn", "nomlp", "layers=N" (the first N draft layers)
_ABLATE = set(v for v in _os.environ.get("HY4_DFLY_ABLATE", "").split(",") if v)
_STATIC_DMA = {"dge_mode": nisa.dge_mode.none}


def _residual_add(residual: nl.NkiTensor, delta: nl.NkiTensor, name: str) -> nl.NkiTensor:
    from hy4kern.nk import glm_residual_add

    return glm_residual_add(residual, delta, name)


def _fuse_rows(x_draft: nl.NkiTensor, fused: nl.NkiTensor, gate: nl.NkiTensor, fuse_mask: nl.NkiTensor,
               name: str) -> nl.NkiTensor:
    """``x_draft + fuse_mask * gate * fused`` -> new lane-owned rows ``[T, H]``; ``fused`` / ``gate`` [1, H],
    ``fuse_mask`` [T, 1] fp32 (1 on the slot's row 0)."""
    T, H = x_draft.shape
    half = H // len(_LNC_CORES)
    pid = nl.program_id(0)
    cols = slice(pid * half, (pid + 1) * half)
    x_sb = nl.ndarray((T, half), dtype=nl.float32, buffer=nl.sbuf)
    xb = nl.ndarray((T, half), dtype=x_draft.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xb, src=x_draft[0:T, cols])
    nisa.tensor_copy(dst=x_sb, src=xb)
    f_b = nl.ndarray((T, half), dtype=fused.dtype, buffer=nl.sbuf)
    g_b = nl.ndarray((T, half), dtype=gate.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=f_b, src=fused[0:1, cols].broadcast(0, T))
    nisa.dma_copy(dst=g_b, src=gate[0:1, cols].broadcast(0, T))
    m_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=m_sb, src=fuse_mask[0:T, 0:1])
    gf = nl.ndarray((T, half), dtype=nl.float32, buffer=nl.sbuf)
    # bf16 product as the reference (gate * fused in bf16), then the masked add in fp32
    gfb = nl.ndarray((T, half), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=gfb, data1=f_b, data2=g_b, op=nl.multiply)
    nisa.tensor_copy(dst=gf, src=gfb)
    out_sb = nl.ndarray((T, half), dtype=x_draft.dtype, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=out_sb, data=gf, op0=nl.multiply, operand0=m_sb, op1=nl.add, operand1=x_sb)
    out = nl.ndarray((T, H), dtype=x_draft.dtype, buffer=nl.shared_hbm, name=unique_name(name))
    nisa.dma_copy(dst=out[0:T, cols], src=out_sb)
    nisa.core_barrier(data=out, cores=_LNC_CORES)
    return out


def _draft_selection(prev_selections: nl.NkiTensor, row: nl.NkiTensor, block_selection: nl.NkiTensor,
                     spec: int, topk: int, cap: int, name: str) -> nl.NkiTensor:
    """[spec, topk] int32 shared HBM: every row ``prev_selections`` [R, topk] row ``row`` (a device value) in slots
    [0, cap), ``block_selection`` [spec, topk - cap] after. Each program writes half the rows."""
    idx_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idx_sb[0:1, 0:1], src=row[0:1, 0:1])
    row_sb = nl.ndarray((1, cap), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=row_sb[0:1, 0:cap],
                  src=prev_selections.ap(pattern=[[topk, 1], [1, cap]], offset=0, scalar_offset=idx_sb, indirect_dim=0))
    # a partition broadcast only at the DMA boundary: bounce the row through private HBM
    bounce = nl.ndarray((1, cap), dtype=nl.int32, buffer=nl.private_hbm, name=unique_name(f"{name}_bounce"))
    nisa.dma_copy(dst=bounce[0:1, 0:cap], src=row_sb[0:1, 0:cap])
    rows = spec // len(_LNC_CORES)
    r0 = nl.program_id(0) * rows
    hist = nl.ndarray((rows, cap), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=hist[0:rows, 0:cap], src=bounce[0:1, 0:cap].broadcast(0, rows))
    tail = nl.ndarray((rows, topk - cap), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tail[0:rows, 0:topk - cap], src=block_selection[r0:r0 + rows, 0:topk - cap])
    out = nl.ndarray((spec, topk), dtype=nl.int32, buffer=nl.shared_hbm, name=unique_name(name))
    nisa.dma_copy(dst=out[r0:r0 + rows, 0:cap], src=hist[0:rows, 0:cap])
    nisa.dma_copy(dst=out[r0:r0 + rows, cap:topk], src=tail[0:rows, 0:topk - cap])
    nisa.core_barrier(data=out, cores=_LNC_CORES)
    return out


def dfly_draft_block(
    *,
    x_draft: nl.NkiTensor,
    fuse_mask: nl.NkiTensor,
    bonus_embed: nl.NkiTensor,
    prev_out: nl.NkiTensor,
    acc_row: nl.NkiTensor,
    prev_selections: nl.NkiTensor,
    block_selection: nl.NkiTensor,
    model_norm_w: nl.NkiTensor,
    w: dict,
    kv_cache_all: nl.NkiTensor,
    kv_layers: tuple,
    attn_args: dict,
    cp_replica_group: ReplicaGroup,
    tp_replica_group: ReplicaGroup,
    eps: float,
    spec: int,
    index_topk: int,
    cap: int,
) -> nl.NkiTensor:
    """The drafter block's final-normed hidden rows ``[T, H]`` (lane-owned shared HBM) of this rank's rows.

    Args:
        x_draft: [T, H] bf16, this rank's rows of the block embedded (bonus at the slot's row 0, then the mask).
        fuse_mask: [T, 1] fp32, 1 on the slot's row 0.
        bonus_embed: [1, H] bf16, the bonus embedding (every rank of the slot).
        prev_out: [T, H] bf16, the last call's hc_head mix of this rank's rows (kernel output 0).
        acc_row: [1, 1] int32, the accepted row n of the last call (0..7), the same on the slot's ranks.
        prev_selections: [len(kv_layers), spec, topk] int32, the last call's exported shares of the target layers.
        block_selection: [spec, topk - cap] int32, the block's own key positions per row (then -1).
        w: the draft weights (``dfly_*`` store names).
        kv_layers: the window index of each draft layer's target layer.
        attn_args: the trunk attention's per-step and topology arguments (positions, cos / sin, slot mapping, ...).
    """
    T, H = x_draft.shape
    n_layers = len(kv_layers)
    kernel_assert(prev_selections.shape[0] == n_layers, "one exported selection per draft layer")
    # ---- the target's hidden of the accepted row, after the model's final norm, on every rank of the slot
    rows_all = _gather_head_rows(prev_out, cp_replica_group, T, H)  # [T * CP, H]: the slot's rows in order
    hidden = _rms_norm_rows(rows_all, [acc_row], 1, model_norm_w, eps, "dfly_target_hidden")  # [1, H]
    # ---- fusion: eh_proj columns over the CP group, then gathered
    one = _int32_constant((1, 1), 1, "dfly_nonzero_position")
    cols = w["dfly_eh_proj_w"].shape[1]
    degree = H // cols
    x_local = mtp_prologue(
        inputs_embeds=bonus_embed,
        previous_hidden=hidden,
        positions=one,
        enorm_weights=w["dfly_enorm_w"],
        hnorm_weights=w["dfly_hnorm_w"],
        eh_proj_weights=w["dfly_eh_proj_w"],
        eps=eps,
        output_dtype=x_draft.dtype,
    )
    fused = nl.ndarray((1, H), dtype=x_draft.dtype, buffer=nl.shared_hbm, name=unique_name("dfly_fused_row"))
    _all_gather_columns_lnc2(fused, x_local, cp_replica_group, 1, cols, degree)
    nisa.core_barrier(data=fused, cores=_LNC_CORES)
    x = _fuse_rows(x_draft, fused, w["dfly_fusion_gate"], fuse_mask, "dfly_block_rows")

    # ---- the 5 draft layers
    sel2d = prev_selections.reshape((n_layers * spec, index_topk))
    n_run = next((int(v.split("=")[1]) for v in _ABLATE if v.startswith("layers=")), len(kv_layers))
    for i, kv_layer in enumerate(kv_layers[:n_run]):
        if "noattn" in _ABLATE:
            x = hy4_dense_decode_layer(
                x_shard=x, gamma=w["dfly_dense_gamma_all"][i], gate_weights=w["dfly_dense_gate_weights_all"][i],
                up_weights=w["dfly_dense_up_weights_all"][i], down_weights=w["dfly_dense_down_weights_all"][i],
                tp_replica_group=tp_replica_group, eps=eps, add_residual=True)
            continue
        row = _int32_add(acc_row, offset=i * spec)
        sel = _draft_selection(sel2d, row, block_selection, spec, index_topk, cap, f"dfly_selection_L{i}")
        attn_out, _sel, _km, _kv, _idx = glm_attention_layer(
            x_shard=x,
            input_norm_w=w["dfly_input_norm_w_all"][i],
            wq_a=w["dfly_wq_a_all"][i],
            wkv_a=w["dfly_wkv_a_all"][i],
            q_norm_w=w["dfly_q_norm_w_all"][i],
            kv_norm_w=w["dfly_kv_norm_w_all"][i],
            wq_b=w["dfly_wq_b_all"][i],
            q_absorb_w=w["dfly_q_absorb_w_all"][i],
            out_absorb_w=w["dfly_out_absorb_w_all"][i],
            o_proj_w=w["dfly_o_proj_w_all"][i],
            idx_wq_b=None,
            idx_wk=None,
            idx_k_norm_w=None,
            idx_k_norm_b=None,
            idx_weights_proj=None,
            idx_cos=None,
            idx_sin=None,
            kv_cache=kv_cache_all[kv_layer],
            idx_k_cache=None,
            idx_new_slot_mapping=None,
            idx_positions=None,
            idx_mask_add=None,
            key_offset=None,
            prev_gather_indices=sel,
            prev_positions_km=None,
            selection_carry=None,
            own_keys=None,
            resident_select=False,
            idx_rr_block=0,
            sinks=w["dfly_sinks_all"][i],
            gate_w=w["dfly_gate_w_all"][i],
            **attn_args,
        )
        x = _residual_add(x, attn_out, f"dfly_attn_res_L{i}")
        if "nomlp" in _ABLATE:
            continue
        x = hy4_dense_decode_layer(
            x_shard=x,
            gamma=w["dfly_dense_gamma_all"][i],
            gate_weights=w["dfly_dense_gate_weights_all"][i],
            up_weights=w["dfly_dense_up_weights_all"][i],
            down_weights=w["dfly_dense_down_weights_all"][i],
            tp_replica_group=tp_replica_group,
            eps=eps,
            add_residual=True,
        )
    zero = _int32_constant((1, 1), 0, "dfly_first_row")
    return _rms_norm_rows(x, [zero], T, w["dfly_final_norm_w"], eps, "dfly_block_hidden")


# ---- S3b: the hidden-correction chain, the drafts, the verify rows' embedding ---------------------------------------

def _bf16_ones(H: int, name: str) -> nl.NkiTensor:
    t = nl.ndarray((1, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=t, value=1.0)
    out = nl.ndarray((1, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name(name))
    nisa.dma_copy(dst=out, src=t)
    return out


def greedy_head_no_norm(hidden_states: nl.NkiTensor, ones_gamma: nl.NkiTensor, lm_head_weight_t: nl.NkiTensor,
                        vocab_base: nl.NkiTensor, vocab_replica_group: ReplicaGroup, vocab_size: int) -> nl.NkiTensor:
    """``glm53_mtp_greedy_tail`` without its RMSNorm (the DFly chain's corrected hidden goes to the LM head as is):
    [T, H] replicated rows -> [T, 1] uint32 greedy ids, identical on every rank of the group."""
    from hy4kern.nk import mtp_greedy_tail as gt

    T, H = hidden_states.shape
    v_s = lm_head_weight_t.shape[1]
    F_MAX = gt.F_MAX
    x_raw = nl.ndarray((P_MAX, H), dtype=hidden_states.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_raw[0:T, 0:H], src=hidden_states[0:T, 0:H], **_STATIC_DMA)
    xt = nl.ndarray((P_MAX, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=xt[0:T, 0:H], src=x_raw[0:T, 0:H])
    if (H // P_MAX) * T <= F_MAX:
        xt_chunks = gt._transpose_activations_banked(xt, ones_gamma, T, H)
    else:
        xt_chunks = gt._transpose_activations(xt, gt._load_gamma_broadcast(ones_gamma, H, T), T, H)
    n_programs = nl.num_programs(axes=0)
    cols = v_s // n_programs
    col0 = nl.program_id(0) * cols
    logits_sb = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    for v0 in range(0, cols, F_MAX):
        v_len = min(F_MAX, cols - v0)
        acc_ps = nl.ndarray((P_MAX, F_MAX), dtype=nl.float32, buffer=nl.psum)
        for c in range(H // P_MAX):
            h0 = c * P_MAX
            w_sb = nl.ndarray((P_MAX, F_MAX), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=w_sb[0:P_MAX, 0:v_len], src=lm_head_weight_t[h0:h0 + P_MAX, col0 + v0:col0 + v0 + v_len],
                          dge_mode=nisa.dge_mode.none)
            nisa.nc_matmul(dst=acc_ps[0:T, 0:v_len], stationary=xt_chunks[c][0:P_MAX, 0:T], moving=w_sb[0:P_MAX, 0:v_len],
                           accumulate=c > 0)
        nisa.tensor_copy(dst=logits_sb[0:T, v0:v0 + v_len], src=acc_ps[0:T, 0:v_len])
    local_max, local_idx = gt._local_argmax(logits_sb, vocab_base, T, cols, col0)
    return gt._global_argmax_lnc2(local_max, local_idx, vocab_replica_group, vocab_size, T)


def _pair_rows(src: nl.NkiTensor, tp_replica_group: ReplicaGroup, name: str) -> nl.NkiTensor:
    """[2, H] private HBM: the TP8 group's two slots' rows (``src`` [1, H], the same on a slot's 4 ranks): rows 0 and
    4 of the group's gather."""
    from hy4kern.rows import all_gather_rows as _all_gather_rows

    H = src.shape[1]
    g = _all_gather_rows(src, tp_replica_group, 1, H)  # [8, H]
    out = nl.ndarray((2, H), dtype=src.dtype, buffer=nl.private_hbm, name=unique_name(name))
    sb = nl.ndarray((2, H), dtype=src.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=sb[0:1, 0:H], src=g[0:1, 0:H])
    nisa.dma_copy(dst=sb[1:2, 0:H], src=g[4:5, 0:H])
    nisa.dma_copy(dst=out[0:2, 0:H], src=sb[0:2, 0:H])
    return out


def _correction_delta(gu: nl.NkiTensor, down_w: nl.NkiTensor, tp_replica_group: ReplicaGroup, H: int,
                      name: str) -> nl.NkiTensor:
    """The correction MLP's delta [2, H] (lane-owned shared HBM) of the pair rows: ``silu(gate) * up`` of ``gu``
    [2, 2 I] (gate columns then up), times this rank's ``down_w`` [I, H] rows, summed over the TP8 group in fp32."""
    R = gu.shape[0]
    I = down_w.shape[0]
    pid = nl.program_id(0)
    half = H // len(_LNC_CORES)
    g_b = nl.ndarray((R, I), dtype=gu.dtype, buffer=nl.sbuf)
    u_b = nl.ndarray((R, I), dtype=gu.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=g_b, src=gu[0:R, 0:I])
    nisa.dma_copy(dst=u_b, src=gu[0:R, I:2 * I])
    s_b = nl.ndarray((R, I), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.activation(dst=s_b, op=nl.silu, data=g_b)
    act = nl.ndarray((R, I), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=act, data1=s_b, data2=u_b, op=nl.multiply)
    n_k = I // P_MAX
    actT = nl.ndarray((P_MAX, n_k, R), dtype=nl.bfloat16, buffer=nl.sbuf)
    for k in range(n_k):
        t_ps = nl.ndarray((P_MAX, R), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=t_ps[0:P_MAX, 0:R], data=act[0:R, k * P_MAX:(k + 1) * P_MAX], engine=nisa.tensor_engine)
        nisa.tensor_copy(dst=actT[0:P_MAX, k, 0:R], src=t_ps[0:P_MAX, 0:R])
    CH = 512
    W = len(tp_replica_group._value[0])
    out = nl.ndarray((R, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name(name))
    for c0 in range(0, half, 3 * CH):
        width = min(3 * CH, half - c0)
        part = nl.ndarray((R, width), dtype=nl.float32, buffer=nl.sbuf)
        for j0 in range(0, width, CH):
            jl = min(CH, width - j0)
            acc = nl.ndarray((R, CH), dtype=nl.float32, buffer=nl.psum)
            for k in range(n_k):
                w_sb = nl.ndarray((P_MAX, CH), dtype=down_w.dtype, buffer=nl.sbuf)
                col = pid * half + c0 + j0
                nisa.dma_copy(dst=w_sb[0:P_MAX, 0:jl], src=down_w[k * P_MAX:(k + 1) * P_MAX, col:col + jl],
                              dge_mode=nisa.dge_mode.none)
                nisa.nc_matmul(dst=acc[0:R, 0:jl], stationary=actT[0:P_MAX, k, 0:R], moving=w_sb[0:P_MAX, 0:jl],
                               accumulate=k > 0)
            nisa.tensor_copy(dst=part[0:R, j0:j0 + jl], src=acc[0:R, 0:jl])
        gathered = nl.ndarray((R, W * width), dtype=nl.float32, buffer=nl.sbuf)
        import nki.collectives as ncc

        ncc.all_gather(srcs=[part], dsts=[gathered], replica_group=tp_replica_group, collective_dim=1)
        for w in range(1, W):
            nisa.tensor_tensor(dst=gathered[0:R, 0:width], data1=gathered[0:R, 0:width],
                               data2=gathered[0:R, w * width:(w + 1) * width], op=nl.add)
        o_b = nl.ndarray((R, width), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o_b, src=gathered[0:R, 0:width])
        nisa.dma_copy(dst=out[0:R, pid * half + c0:pid * half + c0 + width], src=o_b)
    nisa.core_barrier(data=out, cores=_LNC_CORES)
    return out


def _add_row(h: nl.NkiTensor, delta: nl.NkiTensor, row: nl.NkiTensor, name: str) -> nl.NkiTensor:
    """``h`` [1, H] + ``delta`` [R, H] row ``row`` (a device value) -> [1, H] lane-owned shared HBM (bf16 sum)."""
    H = h.shape[1]
    pid = nl.program_id(0)
    half = H // len(_LNC_CORES)
    cols = slice(pid * half, (pid + 1) * half)
    h_b = nl.ndarray((1, half), dtype=h.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=h_b, src=h[0:1, cols])
    idx_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idx_sb[0:1, 0:1], src=row[0:1, 0:1])
    d_b = nl.ndarray((1, half), dtype=delta.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=d_b[0:1, 0:half], src=delta.ap(pattern=[[H, 1], [1, half]], offset=pid * half,
                                                     scalar_offset=idx_sb, indirect_dim=0))
    o_b = nl.ndarray((1, half), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=o_b, data1=h_b, data2=d_b, op=nl.add)
    out = nl.ndarray((1, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name(name))
    nisa.dma_copy(dst=out[0:1, cols], src=o_b)
    nisa.core_barrier(data=out, cores=_LNC_CORES)
    return out


def dfly_chain(
    *,
    hs: nl.NkiTensor,
    bonus_embed: nl.NkiTensor,
    tp_slot: nl.NkiTensor,
    rank_id: nl.NkiTensor,
    w: dict,
    lm_head_weight_t: nl.NkiTensor,
    head_vocab_base: nl.NkiTensor,
    embed_table: nl.NkiTensor,
    embed_vocab_base: nl.NkiTensor,
    cp_replica_group: ReplicaGroup,
    tp_replica_group: ReplicaGroup,
    vocab_replica_group: ReplicaGroup,
    vocab_size: int,
    eps: float,
    num_drafts: int,
    pair_row: nl.NkiTensor = None,
    bonus_embed2: nl.NkiTensor = None,
) -> nl.NkiTensor:
    """The 6 drafts of every slot: draft k = greedy LM head of (block row k + 1 corrected by the embedding of draft
    k - 1, the bonus for k = 0). Returns [num_drafts, ranks] uint32 shared HBM: column r = rank r's slot's drafts."""
    from hy4kern.nk import glm53_mtp_embed_gather

    T, H = hs.shape
    ranks = len(vocab_replica_group._value[0])
    rows_all = _gather_head_rows(hs, cp_replica_group, T, H)  # [8, H]: the slot's block rows
    ones = _bf16_ones(H, "dfly_ones_gamma")
    one2 = _int32_constant((2, 1), 1, "dfly_nonzero_positions2")
    drafts = nl.ndarray((num_drafts, ranks), dtype=nl.uint32, buffer=nl.shared_hbm, name=unique_name("dfly_drafts"))
    seq = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.shared_hbm, name=unique_name("dfly_rank_row"))
    r_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=r_sb, src=rank_id.view(nl.int32)[0:1, 0:1])
    nisa.dma_copy(dst=seq, src=r_sb)
    e = bonus_embed
    fast = pair_row is not None and bonus_embed2 is not None
    if fast:
        # v2: the TP pair's hidden rows of all steps in one TP8 gather (slot A = the group's rank 0, B = its rank 4), and
        # each step's pair embeddings straight from the replicated head tokens (rows 8 q and 8 q + 4)
        from hy4kern.rows import all_gather_rows as _all_gather_rows

        nd = num_drafts
        g = _all_gather_rows(rows_all[1:1 + nd, 0:H], tp_replica_group, nd, H)  # [8 nd, H]
        hp = nl.ndarray((2 * nd, H), dtype=hs.dtype, buffer=nl.private_hbm, name=unique_name("dfly_pair_hidden_all"))
        hp_sb = nl.ndarray((2 * nd, H), dtype=hs.dtype, buffer=nl.sbuf)
        for k in range(nd):
            nisa.dma_copy(dst=hp_sb[2 * k:2 * k + 1, 0:H], src=g[k:k + 1, 0:H])
            nisa.dma_copy(dst=hp_sb[2 * k + 1:2 * k + 2, 0:H], src=g[4 * nd + k:4 * nd + k + 1, 0:H])
        nisa.dma_copy(dst=hp[0:2 * nd, 0:H], src=hp_sb[0:2 * nd, 0:H])
        pr_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pr_sb[0:1, 0:1], src=pair_row[0:1, 0:1])
        zero1 = _int32_constant((1, 1), 0, "dfly_pair_ids_base")
        e2 = bonus_embed2
    for k in range(num_drafts):
        h_k = rows_all[k + 1:k + 2, 0:H]
        if fast:
            h2 = hp[2 * k:2 * k + 2, 0:H]
        else:
            h2 = _pair_rows(h_k, tp_replica_group, "dfly_pair_hidden")
            e2 = _pair_rows(e, tp_replica_group, "dfly_pair_embed")
        gu = mtp_prologue(
            inputs_embeds=e2,
            previous_hidden=h2,
            positions=one2,
            enorm_weights=w["dfly_embed_norm_w"],
            hnorm_weights=w["dfly_hidden_norm_w"],
            eh_proj_weights=w["dfly_corr_gate_up_w"],
            eps=eps,
            output_dtype=nl.bfloat16,
        )
        nisa.core_barrier(data=gu, cores=_LNC_CORES)
        delta = _correction_delta(gu, w["dfly_corr_down_w"], tp_replica_group, H, "dfly_corr_delta")
        hc = _add_row(h_k, delta, tp_slot, "dfly_corrected")
        rows64 = _gather_head_rows(hc, vocab_replica_group, 1, H)  # [ranks, H]
        tok = greedy_head_no_norm(rows64, ones, lm_head_weight_t, head_vocab_base, vocab_replica_group, vocab_size)
        t_sb = nl.ndarray((1, ranks), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t_sb, src=tok.reshape((1, ranks)))
        nisa.dma_copy(dst=drafts[k:k + 1, 0:ranks], src=t_sb)
        if k + 1 < num_drafts and fast:
            ids_sb = nl.ndarray((2, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ids_sb[0:2, 0:1], src=tok.view(nl.int32).ap(pattern=[[4, 2], [1, 1]], offset=0,
                                                                           scalar_offset=pr_sb, indirect_dim=0))
            ids2 = nl.ndarray((2, 1), dtype=nl.int32, buffer=nl.shared_hbm, name=unique_name("dfly_pair_ids"))
            nisa.dma_copy(dst=ids2, src=ids_sb)
            nisa.core_barrier(data=ids2, cores=_LNC_CORES)
            e2 = glm53_mtp_embed_gather(token_ids=ids2, embed_table=embed_table, vocab_base=embed_vocab_base,
                                        seq_base=zero1, embed_replica_group=cp_replica_group, num_rows=2)
        elif k + 1 < num_drafts:
            e = glm53_mtp_embed_gather(token_ids=tok, embed_table=embed_table, vocab_base=embed_vocab_base,
                                       seq_base=seq, embed_replica_group=cp_replica_group, num_rows=1)
    nisa.core_barrier(data=drafts, cores=_LNC_CORES)
    return drafts


def verify_rows(*, drafts: nl.NkiTensor, host_ids: nl.NkiTensor, rank_id: nl.NkiTensor, row0: nl.NkiTensor,
                embed_table: nl.NkiTensor, embed_vocab_base: nl.NkiTensor, cp_replica_group: ReplicaGroup, spec: int,
                t_shard: int) -> tuple:
    """(x_shard [t_shard, H] the trunk's embedded rows of this rank, ids [spec, 1] int32 the slot's ids): ``host_ids``
    [spec, 1] int32 (the same on the slot's ranks), where -1 on rows 1..nd takes draft row - 1 (a verify: [bonus,
    -1 x 6, pad]; a prefill chunk: its ids); the slot's ids embedded on every rank of the slot, rows ``row0 ..``
    (a device value) taken."""
    from hy4kern.nk import glm53_mtp_embed_gather
    from hy4kern.nk import _select_rows

    nd, ranks = drafts.shape
    h_i = nl.ndarray((spec, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=h_i, src=host_ids[0:spec, 0:1])
    d_i = nl.ndarray((spec, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=d_i, value=0)
    r_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=r_sb, src=rank_id[0:1, 0:1])
    nisa.dma_copy(dst=d_i[1:1 + nd, 0:1],
                  src=drafts.view(nl.int32).ap(pattern=[[ranks, nd], [1, 1]], offset=0, scalar_offset=r_sb,
                                               indirect_dim=1))
    # ids < 2^24: exact in fp32. id = host + (host < 0) * (draft + 1)
    h_f = nl.ndarray((spec, 1), dtype=nl.float32, buffer=nl.sbuf)
    d_f = nl.ndarray((spec, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=h_f, src=h_i)
    nisa.tensor_copy(dst=d_f, src=d_i)
    m_f = nl.ndarray((spec, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=m_f, data=h_f, op0=nl.less, operand0=0.0)
    nisa.tensor_scalar(dst=d_f, data=d_f, op0=nl.add, operand0=1.0)
    nisa.tensor_tensor(dst=d_f, data1=d_f, data2=m_f, op=nl.multiply)
    nisa.tensor_tensor(dst=h_f, data1=h_f, data2=d_f, op=nl.add)
    ids_sb = nl.ndarray((spec, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ids_sb, src=h_f)
    ids = nl.ndarray((spec, 1), dtype=nl.int32, buffer=nl.shared_hbm, name=unique_name("dfly_verify_ids"))
    nisa.dma_copy(dst=ids, src=ids_sb)
    nisa.core_barrier(data=ids, cores=_LNC_CORES)
    zero = _int32_constant((1, 1), 0, "dfly_ids_base")
    emb = glm53_mtp_embed_gather(token_ids=ids, embed_table=embed_table, vocab_base=embed_vocab_base, seq_base=zero,
                                 embed_replica_group=cp_replica_group, num_rows=spec)
    x = _select_rows(emb, row0, "dfly_verify_x", count=t_shard)
    return x, ids
