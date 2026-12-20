"""moe.py: the Hy4 decode MoE layer of the one-node GK (Trn2 LNC2, 64 ranks, EP64).

The production configuration only: row-FP8 routed experts (4 a rank) and a TP8 row-FP8 shared expert, W8A8 gate/up,
FP8 dispatch, split MoE head, first-expert weight prefetch, expert software pipeline. Other configurations (block-FP8
experts, two-level EP, single-writer head) are refused by an assertion in the layer body.

Calling contract: ``x_shard`` = this rank's lane-owned shared-HBM rows ``[T_shard, H]`` bf16 (program p owns columns
``[p H/2, (p+1) H/2)``); returns the lane-owned shared-HBM MLP delta ``[T_shard, H]`` bf16 (the ffn RMSNorm with
``gamma`` is applied inside).

Per layer, per rank:
  1. split MoE head: both programs RMSNorm the rows; each contracts its column half of H against its half of the router
     weights (loaded ahead of the norm); the partial logits are exchanged (sendrecv) and program 0 adds them and runs
     the router (sigmoid scores, selection bias, top-k, renormalization x routed_scaling_factor). Each program
     quantizes its own H half of the normed rows to FP8 (one scale a row and lane) into the packed dispatch row
     ``[fp8 row | 2 fp32 scales | E bf16 affinities]``.
  2. the first local expert's first gate/up weight chunks are issued ahead of the dispatch (they stream during it).
  3. EP dispatch: one AllGather of the packed rows over the 64 ranks (T_ep = 64 T_shard rows).
  4. routed experts: this rank's local experts on all T_ep rows (dense affinities: a row not routed to an expert
     weighs 0), expert_mlp.py; SwiGLU clamp ``gate <= limit, |up| <= limit`` on the routed experts only.
  5. shared expert: this rank's TP8 slice over all gathered rows, masked to its TP group's rows, added into the routed
     partial in SBUF, so it rides the EP ReduceScatter (no TP collective).
  6. EP ReduceScatter back to the token-owning rank; each program publishes its own column half.

The caller must call ``reset_trace_names()`` at the top of the outermost ``nki.jit`` entry: the two LNC programs are
traced separately and their shared-HBM tensors (named with ``unique_name``) are matched by name.

Building blocks from the kernel library come through nk.py (router helpers, projection primitives, the gate/up
projection's prefetch hooks); the expert MLP driver (expert_mlp.py) and the activation quantizer (w8a8_quant.py) are
this package's."""
import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from hy4kern import moe_sparse as _sparse
from hy4kern.expert_mlp import expert_rows_lnc2
from hy4kern.nk import mlp_tkg_gate_up_projection as _gate_up_proj
from hy4kern.nk import w8a8_quant as _w8a8_mod
from hy4kern.nk import DeepseekV3RouterShape, _add_selection_bias, _select_top_experts
from hy4kern.nk import load_gamma_broadcast, rmsnorm_inplace, transpose_into_k_tiles
from hy4kern.nk import kernel_assert, unique_name
from hy4kern.nk import residual_stream as _rs

residual_rows = _rs.residual_rows

_ERROR_PREFIX = "[Hy4 GK MoE layer]"
_P_MAX = 128
_PE_COLUMN_TILE_32 = 32
_LNC_CORES = (0, 1)
_AFFINITY_EP_RELAY_PIPE_ID = 0
_EXPERT_INDEX_EP_RELAY_PIPE_ID = 1
_HIDDEN_EP_RELAY_PIPE_ID = 2
_HIDDEN_TP_RELAY_PIPE_ID = 3
_ROUTED_RS_SOURCE_RELAY_PIPE_ID = 4
_INPUT_PUBLICATION_RELAY_PIPE_ID = 7
_PREFETCH_CHUNKS = 3
_ROUTER_SPLIT_PIPE_ID = 28


def _validate_distinct_relay_pipe_ids(
    affinity_pipe_id: int,
    expert_index_pipe_id: int,
    hidden_ep_pipe_id: int,
    hidden_tp_pipe_id: int,
) -> None:
    """Require independent LNC relay streams to use distinct pipe IDs."""
    kernel_assert(
        affinity_pipe_id != expert_index_pipe_id
        and affinity_pipe_id != hidden_ep_pipe_id
        and affinity_pipe_id != hidden_tp_pipe_id
        and expert_index_pipe_id != hidden_ep_pipe_id
        and expert_index_pipe_id != hidden_tp_pipe_id
        and hidden_ep_pipe_id != hidden_tp_pipe_id,
        f"{_ERROR_PREFIX} affinity, expert-index, EP-hidden, and TP-hidden relays need distinct pipe IDs",
    )


def _assemble_full_input_program0_lnc2(
    x_shard: nl.NkiTensor,
    rows: int,
    columns: int,
    both: bool = False,
) -> nl.NkiTensor:
    """Assemble disjoint lane-owned input halves into one full PNC0 SBUF (``both``: on PNC1 too, the split MoE head)."""
    input_rows, input_columns = x_shard.shape
    kernel_assert(input_rows == rows, f"{_ERROR_PREFIX} input rows must equal {rows}")
    kernel_assert(input_columns == columns, f"{_ERROR_PREFIX} input columns must equal {columns}")
    kernel_assert(rows <= _P_MAX, f"{_ERROR_PREFIX} input rows must be <= {_P_MAX}")
    kernel_assert(
        columns % len(_LNC_CORES) == 0,
        f"{_ERROR_PREFIX} input columns must divide evenly across LNC programs",
    )

    program_id = nl.program_id(0)
    columns_per_program = columns // len(_LNC_CORES)
    owned_start = program_id * columns_per_program
    owned_end = owned_start + columns_per_program
    peer_program = 1 - program_id

    owned_input_sb = nl.ndarray((rows, columns_per_program), dtype=x_shard.dtype, buffer=nl.sbuf)
    peer_input_sb = nl.ndarray((rows, columns_per_program), dtype=x_shard.dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=owned_input_sb,
        src=x_shard[0:rows, owned_start:owned_end],
    )
    nisa.sendrecv(
        src=owned_input_sb,
        dst=peer_input_sb,
        send_to_rank=peer_program,
        recv_from_rank=peer_program,
        pipe_id=_INPUT_PUBLICATION_RELAY_PIPE_ID,
    )

    assembled_input_sb = nl.ndarray((_P_MAX, columns), dtype=x_shard.dtype, buffer=nl.sbuf)
    if program_id == 0:
        nisa.tensor_copy(
            dst=assembled_input_sb[0:rows, 0:columns_per_program],
            src=owned_input_sb,
        )
        nisa.tensor_copy(
            dst=assembled_input_sb[0:rows, columns_per_program:columns],
            src=peer_input_sb,
        )
    elif both:
        # PNC1: column half 1 is its own, half 0 the peer's
        nisa.tensor_copy(dst=assembled_input_sb[0:rows, columns_per_program:columns], src=owned_input_sb)
        nisa.tensor_copy(dst=assembled_input_sb[0:rows, 0:columns_per_program], src=peer_input_sb)
    return assembled_input_sb


def _all_gather_shared_lnc2(
    src: nl.NkiTensor,
    dst_rows: int,
    replica_group: ReplicaGroup,
    name: str,
) -> nl.NkiTensor:
    """AllGather rows directly between shared-HBM tensors."""
    src_rows, columns = src.shape
    group_size = len(replica_group._value[0])
    kernel_assert(
        dst_rows == src_rows * group_size,
        f"{_ERROR_PREFIX} {name} destination rows must equal source rows * group size",
    )
    dst = nl.ndarray(
        (dst_rows, columns),
        dtype=src.dtype,
        buffer=nl.shared_hbm,
        name=unique_name(name),
    )
    ncc.all_gather(
        srcs=[src],
        dsts=[dst],
        replica_group=replica_group,
        collective_dim=0,
    )
    nisa.core_barrier(data=dst, cores=_LNC_CORES)
    return dst


def _replicate_program0_columns_lnc2(
    src: nl.NkiTensor,
    column: int,
    columns: int,
    name: str,
    pipe_id: int,
) -> nl.NkiTensor:
    """Both PNCs' contiguous private copy of ``columns`` columns from ``column`` of PNC0's HBM rows.

    src is complete for both programs after its collective's core barrier, so each program copies the columns
    itself (no SB relay through PNC0; ``pipe_id`` is unused and kept for the callers' signature)."""
    rows = src.shape[0]
    kernel_assert(rows <= _P_MAX, f"{_ERROR_PREFIX} {name} rows must be <= {_P_MAX}")
    complete = nl.ndarray((rows, columns), dtype=src.dtype, buffer=nl.private_hbm, name=unique_name(name))
    nisa.dma_copy(dst=complete, src=src[0:rows, column : column + columns])
    return complete


def _load_program0_hidden_shard_lnc2(
    gathered: nl.NkiTensor,
    pipe_id: int,
    tokens: int | None = None,
    row_offset_sbuf: nl.NkiTensor | None = None,
) -> nl.NkiTensor:
    """Load each PNC's native ``moe_tkg`` H/2 shard from PNC0's full gather.

    ``tokens`` and ``row_offset_sbuf`` read a contiguous ``tokens``-row window out of a
    taller ``gathered`` starting at a runtime row. The shared expert uses this to consume
    its TP group's rows out of the EP gather; see ``_tp_group_row_offset_lnc2``.
    """
    gathered_rows, hidden = gathered.shape
    if tokens is None:
        tokens = gathered_rows
    kernel_assert(
        0 < tokens <= gathered_rows,
        f"{_ERROR_PREFIX} hidden window of {tokens} rows does not fit {gathered_rows} gathered rows",
    )
    hidden_0 = nl.tile_size.pmax
    hidden_1_shard = hidden // (hidden_0 * len(_LNC_CORES))
    gathered_view = gathered.reshape_dim(
        dim=1,
        shape=(len(_LNC_CORES), hidden_0, hidden_1_shard),
    ).permute(dims=(2, 0, 1, 3))

    def lane_source(lane: int) -> nl.NkiTensor:
        """Access pattern for one PNC's H/2 lane, shifted by the runtime row offset."""
        lane_view = gathered_view.select(dim=2, index=lane)
        if row_offset_sbuf is None:
            kernel_assert(
                tokens == gathered_rows,
                f"{_ERROR_PREFIX} a hidden row window needs a row offset",
            )
            return lane_view
        # Narrow the token dim in the access pattern rather than slicing the view: the
        # runtime offset walks the window past its own extent but stays inside
        # ``gathered``, so the pattern must keep the base tensor's bounds.
        #
        # The dim is indexed structurally, never searched by extent: after the permute the
        # axis order is (partition, token, lane, inner) and ``select`` drops the lane, so the
        # token dim is always 1. Searching for ``count == gathered_rows`` would pick the
        # partition dim whenever T_ep happens to equal P_MAX -- which it does at 64 ranks --
        # and shrinking the partition dim breaks DMA alignment.
        token_dim, inner_dim = 1, 2
        pattern = lane_view.get_pattern()
        kernel_assert(
            len(pattern) == 3 and pattern[token_dim][1] == gathered_rows,
            f"{_ERROR_PREFIX} unexpected gathered-hidden access pattern {pattern}",
        )
        kernel_assert(
            pattern[inner_dim][0] == 1,
            f"{_ERROR_PREFIX} gathered-hidden inner dim must be unit stride, got {pattern}",
        )
        pattern[token_dim] = [pattern[token_dim][0], tokens]
        # ``scalar_offset`` is in flat elements, so it attaches to the unit-stride dim.
        return lane_view.ap(
            pattern=pattern,
            scalar_offset=row_offset_sbuf,
            indirect_dim=inner_dim,
        )

    hidden_sb = nl.ndarray(
        (hidden_0, tokens, hidden_1_shard),
        dtype=gathered.dtype,
        buffer=nl.sbuf,
    )
    # each program loads its own lane of the (barrier-complete) gather: no SB relay through PNC0
    nisa.dma_copy(dst=hidden_sb, src=lane_source(nl.program_id(0)))
    return hidden_sb


def _reduce_scatter_moe_output_lnc2(
    partial: nl.NkiTensor,
    output_rows: int,
    replica_group: ReplicaGroup,
    name: str,
) -> nl.NkiTensor:
    """Reduce a native shared-HBM ``moe_tkg`` output by token-owning rank."""
    input_rows, hidden = partial.shape
    group_size = len(replica_group._value[0])
    kernel_assert(
        input_rows == output_rows * group_size,
        f"{_ERROR_PREFIX} {name} source rows must equal output rows * group size",
    )
    flat_width = output_rows * hidden
    source_rank_major = partial.reshape((group_size, flat_width))
    reduced_rank_major = nl.ndarray(
        (1, flat_width),
        dtype=partial.dtype,
        buffer=nl.shared_hbm,
        name=unique_name(f"{name}_collective"),
    )
    ncc.reduce_scatter(
        srcs=[source_rank_major],
        dsts=[reduced_rank_major],
        op=nl.add,
        replica_group=replica_group,
        collective_dim=0,
    )
    nisa.core_barrier(data=reduced_rank_major, cores=_LNC_CORES)
    return reduced_rank_major.reshape((output_rows, hidden))


def _tp_group_row_mask_lnc2(
    rank_id: nl.NkiTensor, tp_size: int, t_shard: int, rows: int, nodes: int = 1
) -> nl.NkiTensor:
    """``[rows, 1]`` bf16 SBUF: 1 on the EP-gathered rows of this rank's TP group, else 0.

    The TP groups are contiguous ``tp_size``-rank blocks inside one node. A one-level EP gather is in
    rank order; the two-level gather orders rows by node-local rank, node, then row, so gathered row
    ``p`` belongs to rank ``node * node_ranks + local`` with ``local = p // (nodes * t_shard)`` and
    ``node = (p // t_shard) % nodes``.
    """
    node_ranks = rows // (nodes * t_shard)
    for value in (tp_size, t_shard, nodes, node_ranks):
        kernel_assert(value & (value - 1) == 0, f"{_ERROR_PREFIX} the TP-group row mask needs power-of-two sizes")
    kernel_assert(rows <= _P_MAX, f"{_ERROR_PREFIX} the TP-group row mask needs one partition tile")
    log2 = {value: value.bit_length() - 1 for value in (tp_size, t_shard, nodes, node_ranks, nodes * t_shard)}
    group_sb = nl.ndarray((rows, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=group_sb, src=rank_id.ap(pattern=[[0, rows], [1, 1]], offset=0))
    nisa.tensor_scalar(dst=group_sb, data=group_sb, op0=nl.right_shift, operand0=log2[tp_size])
    row_sb = nl.ndarray((rows, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.iota(row_sb, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    owner_sb = nl.ndarray((rows, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=owner_sb, data=row_sb, op0=nl.right_shift, operand0=log2[nodes * t_shard])
    nisa.tensor_scalar(dst=owner_sb, data=owner_sb, op0=nl.right_shift, operand0=log2[tp_size])
    mask = nl.ndarray((rows, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=mask, data1=owner_sb, data2=group_sb, op=nl.equal)
    return mask


def _publish_halves_program0_lnc2(out_sb: nl.NkiTensor, dst: nl.NkiTensor, pipe_id: int) -> None:
    """Write both PNCs' ``[R, H/2]`` SBUF output halves into PNC0's shared-HBM ``[R, H]`` ``dst``.

    Each PNC writes its own half; the caller's core_barrier on ``dst`` orders both writes before the collective
    (nisa.core_barrier's documented use), so no SB->SB relay through PNC0 is needed (``pipe_id`` is unused).
    """
    pid = nl.program_id(0)
    rows, lane = out_sb.shape
    nisa.dma_copy(dst=dst[0:rows, pid * lane : (pid + 1) * lane], src=out_sb)


def _row_moe_tkg_lnc2(hidden_sb, expert_gate_up_weights, expert_gate_up_weights_scale, expert_down_weights,
                      expert_down_weights_scale, expert_affinities, expert_index, rank_id, mask_unselected_experts,
                      down_column_tiling=False, output_in_sbuf=False, swiglu_limit: float = 0.0):
    """The local experts, row-FP8, on this PNC's [H0, T, H1/2] hidden half, tokens stationary in both projections,
    returning this PNC's row-major [T, H/2] output half in SBUF (expert_mlp.py); swiglu_limit > 0 clamps
    gate <= limit and |up| <= limit before SiLU(gate) * up (Hy4's routed experts)."""
    kernel_assert(down_column_tiling and output_in_sbuf and not mask_unselected_experts,
                  f"{_ERROR_PREFIX} the GK runs the column-tiled, SBUF-output, unmasked expert configuration")
    return expert_rows_lnc2(hidden_sb, expert_gate_up_weights, expert_gate_up_weights_scale, expert_down_weights,
                            expert_down_weights_scale, expert_affinities, expert_index, rank_id, swiglu_limit)


def _add_lane_owned_hidden_lnc2(
    routed: nl.NkiTensor,
    shared: nl.NkiTensor | None,
    out: nl.NkiTensor,
    residual: nl.NkiTensor | None = None,
) -> None:
    """Add the PNC0 collective results and publish one final half per PNC.

    ``shared`` is None when the shared expert already rode ``routed``'s ReduceScatter. With
    ``residual``, a lane-owned shared-HBM residual, ``out`` is the next residual rather than the delta:
    each PNC adds its own residual half, so the caller's separate residual pass goes away.
    """
    rows, hidden = out.shape
    kernel_assert(
        hidden % len(_LNC_CORES) == 0,
        f"{_ERROR_PREFIX} output columns must divide evenly across LNC programs",
    )
    hidden_per_program = hidden // len(_LNC_CORES)
    left, right = slice(0, hidden_per_program), slice(hidden_per_program, hidden)
    left_sb = nl.ndarray((rows, hidden_per_program), dtype=out.dtype, buffer=nl.sbuf)
    peer_sb = nl.ndarray((rows, hidden_per_program), dtype=out.dtype, buffer=nl.sbuf)

    def sum_into(dst: nl.NkiTensor, columns: slice, own_residual: bool) -> None:
        srcs = [routed[:, columns]] + ([shared[:, columns]] if shared is not None else [])
        nisa.dma_copy(dst=dst, src=srcs[0])

    # each PNC sums and writes its own half from the (barrier-complete) collective results: no relay through PNC0
    if nl.program_id(0) == 0:
        sum_into(left_sb, left, own_residual=residual is not None)
        nisa.dma_copy(dst=out[:, left], src=left_sb)
    else:
        sum_into(peer_sb, right, own_residual=False)
        nisa.dma_copy(dst=out[:, right], src=peer_sb)
    nisa.core_barrier(data=out, cores=_LNC_CORES)


def _glm53_moe_decode_layer_dp_tp_ep_fp8_impl(
    x_shard: nl.NkiTensor,  # [T_shard, H] bf16
    gamma: nl.NkiTensor,  # [1, H] bf16
    router_weights: nl.NkiTensor,  # [H, E] bf16
    router_bias: nl.NkiTensor,  # [1, E] fp32
    routed_gate_up_weights: nl.NkiTensor,  # [E_L, H, 2, I] float8_e4m3
    routed_gate_up_weights_scale: nl.NkiTensor,  # [E_L, 2, I/128, H/128] fp32
    routed_down_weights: nl.NkiTensor,  # [E_L, I, H] float8_e4m3
    routed_down_weights_scale: nl.NkiTensor,  # [E_L, H/128, I/128] fp32
    shared_gate_up_weights: nl.NkiTensor,  # [1, H, 2, I_sh] float8_e4m3
    shared_gate_up_weights_scale: nl.NkiTensor,  # [1, 2, I_sh/128, H/128] fp32
    shared_down_weights: nl.NkiTensor,  # [1, I_sh, H] float8_e4m3
    shared_down_weights_scale: nl.NkiTensor,  # [1, H/128, I_sh/128] fp32
    shared_affinities: nl.NkiTensor,  # [T_sh, 1] bf16 ones
    rank_id: nl.NkiTensor,  # [1, 1] uint32
    shared_rank_id: nl.NkiTensor,  # [1, 1] uint32 zero
    ep_replica_group: ReplicaGroup,
    tp_replica_group: ReplicaGroup,
    ep_size: int,
    tp_size: int,
    top_k: int,
    eps: float,
    routed_scaling_factor: float,
    publish_affinities_out: bool,
    residual: nl.NkiTensor | None = None,
    ep_inter_replica_group: ReplicaGroup | None = None,
    ep_intra_replica_group: ReplicaGroup | None = None,
    swiglu_limit: float = 0.0,
    sparse: dict | None = None,
):
    """Run one rank of the Trn2 GLM5.2 FP8 decode MoE block implementation.

    Production dimensions are EP64 routed experts with ``E_L=4``,
    ``T_ep=128``, ``H=6144``, ``I=2048``, and a TP8 shared expert with
    ``T_sh=16`` and ``I_sh=256``. Input rank ``r`` owns token rows
    ``[T_shard*r:T_shard*(r+1))``; both reduce-scatters return that exact shard.

    ``residual``, when given, is the lane-owned shared-HBM residual stream ``x_shard`` belongs to;
    ``out`` is then ``residual + MoE(x_shard)``, the next residual, instead of the delta.

    ``ep_inter_replica_group`` (one rank per node, ``[l, l + node_ranks, ...]``) and
    ``ep_intra_replica_group`` (one group per node) split a multi-node EP world's dispatch into a
    cross-node AllGather of each rank's rows and a node AllGather of the result, and its combine into
    a node ReduceScatter and a cross-node one: the network carries each row once per node, instead of
    once per remote rank. The gathered rows are then ordered by node-local rank, node, then row.

    Returns:
        tuple:
            out: ``[T_shard, H]`` bf16.
            expert_affinities_gathered: ``[T_ep, E]`` bf16 when publication
                is requested; otherwise aliases the private gathered
                affinities and is discarded by the giga-internal entrypoint.
    """
    T_shard, H = x_shard.shape
    E = router_weights.shape[-1]
    if sparse is not None:
        # touched-only routed experts (moe_sparse.py, HY4_GK_MOE_SPARSE): no dense routed weights; ``sparse`` =
        # dict(size, layer, ctab, live, tgu, tdn, tsc, gu_base, dn_base, touched, shared_first)
        return _moe_layer_sparse(
            x_shard, gamma, router_weights, router_bias, shared_gate_up_weights, shared_gate_up_weights_scale,
            shared_down_weights, shared_down_weights_scale, rank_id, shared_rank_id, ep_replica_group, ep_size,
            tp_size, top_k, eps, routed_scaling_factor, residual, swiglu_limit, sparse)
    E_L, _, _, I = routed_gate_up_weights.shape
    I_sh = shared_gate_up_weights.shape[-1]
    T_ep = T_shard * ep_size
    T_sh = T_shard * tp_size
    routed_uses_block_scales = (
        len(routed_gate_up_weights_scale.shape) == 4 and len(routed_down_weights_scale.shape) == 3
    )
    shared_uses_block_scales = (
        len(shared_gate_up_weights_scale.shape) == 4 and len(shared_down_weights_scale.shape) == 3
    )
    needs_gathered_expert_index = not routed_uses_block_scales and shared_uses_block_scales
    _validate_distinct_relay_pipe_ids(
        _AFFINITY_EP_RELAY_PIPE_ID,
        _EXPERT_INDEX_EP_RELAY_PIPE_ID,
        _HIDDEN_EP_RELAY_PIPE_ID,
        _HIDDEN_TP_RELAY_PIPE_ID,
    )
    _validate_moe_decode_layer_fp8(
        T_shard=T_shard,
        H=H,
        E=E,
        E_L=E_L,
        I=I,
        I_sh=I_sh,
        T_sh=T_sh,
        ep_size=ep_size,
        tp_size=tp_size,
        top_k=top_k,
        ep_replica_group=ep_replica_group,
        tp_replica_group=tp_replica_group,
        x_dtype=x_shard.dtype,
        router_bias_dtype=router_bias.dtype,
        routed_gate_up_weights_dtype=routed_gate_up_weights.dtype,
        routed_gate_up_weights_scale_shape=routed_gate_up_weights_scale.shape,
        routed_gate_up_weights_scale_dtype=routed_gate_up_weights_scale.dtype,
        routed_down_weights_shape=routed_down_weights.shape,
        routed_down_weights_dtype=routed_down_weights.dtype,
        routed_down_weights_scale_shape=routed_down_weights_scale.shape,
        routed_down_weights_scale_dtype=routed_down_weights_scale.dtype,
        shared_experts=shared_gate_up_weights.shape[0],
        shared_gate_up_weights_dtype=shared_gate_up_weights.dtype,
        shared_gate_up_weights_scale_shape=shared_gate_up_weights_scale.shape,
        shared_gate_up_weights_scale_dtype=shared_gate_up_weights_scale.dtype,
        shared_down_weights_shape=shared_down_weights.shape,
        shared_down_weights_dtype=shared_down_weights.dtype,
        shared_down_weights_scale_shape=shared_down_weights_scale.shape,
        shared_down_weights_scale_dtype=shared_down_weights_scale.dtype,
        shared_affinity_rows=shared_affinities.shape[0],
    )

    # Row-FP8 experts dispatch each row's normed hidden and its affinities as one packed row, so one EP
    # AllGather carries both: a separate few-hundred-byte affinity gather costs the same fixed latency.
    pack_dispatch = not routed_uses_block_scales and not shared_uses_block_scales
    two_level = ep_inter_replica_group is not None
    nodes = len(ep_inter_replica_group._value[0]) if two_level else 1
    kernel_assert(
        not two_level or (pack_dispatch and ep_intra_replica_group is not None),
        f"{_ERROR_PREFIX} the two-level EP dispatch needs row-FP8 experts and both EP levels",
    )
    # FP8 dispatch: the rows are quantized to FP8 BEFORE the EP dispatch, one scale a row and PNC lane (the H halves
    # the two PNCs contract) - the same per-token-per-lane scales the W8A8 experts use - and packed as
    # [fp8 row | 2 fp32 scales | affinities] (bf16 words): the AllGather moves half the bytes and the experts read the
    # gathered FP8 rows directly (_fp8_dispatch_act_lnc2).
    _fp8d = pack_dispatch and not two_level and H % 8 == 0
    # Split MoE head (Hy4's shapes): both PNCs norm the rows, each contracts its own column half of H against its half
    # of the router weights (the partial logits are exchanged; PNC0 adds them and runs the sigmoid / selection), and
    # each quantizes its own lane into the packed rows. The single-writer head below (PNC0 does all of it while PNC1
    # waits ~45 us a layer at the core barriers) remains for other shapes.
    _rH1 = H // _P_MAX
    _rH1h = _rH1 // 2
    _split_head = _fp8d and _rH1 % 2 == 0 and E <= 512 and T_shard % 2 == 0
    kernel_assert(
        _split_head,
        f"{_ERROR_PREFIX} only the production configuration is implemented: row-FP8 routed and shared experts, "
        f"one-level EP, H a multiple of 256, E <= 512, an even number of rows a rank",
    )
    _prg = nl.program_id(0)
    if _split_head:
        # this program's half of the router weights, k-tile k = columns c0 + 128 k + p of its column half
        # [c0, c0 + H/2), loaded here, ahead of the norm (all 3 MB on PNC0 after it before)
        _rw_half = nl.ndarray((_P_MAX, _rH1h, E), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=_rw_half, src=router_weights.ap(pattern=[[E, _P_MAX], [_P_MAX * E, _rH1h], [1, E]],
                                                          offset=_prg * (H // 2) * E),
                      dge_mode=nisa.dge_mode.none)

    # PNC0 publishes rank-local router work to shared HBM. Both programs
    # materialize the network collectives below with identical shared operands.
    normed_shared = nl.ndarray(
        (T_shard, H),
        dtype=x_shard.dtype,
        buffer=nl.shared_hbm,
        name=unique_name("normed_shared"),
    )
    affinities_shared = nl.ndarray(
        (T_shard, E),
        dtype=nl.bfloat16,
        buffer=nl.shared_hbm,
        name=unique_name("affinities_shared"),
    )
    expert_index_shared = nl.ndarray(
        (T_shard, top_k),
        dtype=nl.int32,
        buffer=nl.shared_hbm,
        name=unique_name("expert_index_shared"),
    )

    # the full rows on PNC0 (on both PNCs for the split head: PNC1 already receives the peer half), normed
    x_sb = _assemble_full_input_program0_lnc2(
        x_shard=x_shard,
        rows=T_shard,
        columns=H,
        both=_split_head,
    )
    if _split_head and _prg == 1:
        rmsnorm_inplace(x_sb[0:_P_MAX, 0:H], load_gamma_broadcast(gamma, T_shard), T_shard, eps)
    if _prg == 0:
        rmsnorm_inplace(
            x_sb[0:_P_MAX, 0:H],
            load_gamma_broadcast(gamma, T_shard),
            T_shard,
            eps,
        )
        nisa.dma_copy(dst=normed_shared[0:T_shard, 0:H], src=x_sb[0:T_shard, 0:H])

    Hh = H // 2
    W = Hh + 4 + E
    kernel_assert(W % 2 == 0, f"{_ERROR_PREFIX} FP8 dispatch row of {W} words must be even")
    packed_shared = nl.ndarray(
        (T_shard, W), dtype=x_shard.dtype, buffer=nl.shared_hbm, name=unique_name("packed_rows_fp8")
    )
    if _prg == 0:  # lane 0's quantization runs on the Vector engine while the router runs on the PE
        _quant_lane_to_packed(x_sb[0:T_shard, 0:Hh], packed_shared, 0, T_shard, H, W, x_shard.dtype)
    # this program's column half onto partitions (on chip: no HBM round trip, no normed barrier)
    _c0 = _prg * Hh
    x_t = transpose_into_k_tiles(x_sb[0:T_shard, _c0 : _c0 + Hh], T_shard)
    part = _router_partial_logits(_rw_half, T_shard, E, _rH1h, x_t)
    peer = nl.ndarray((T_shard, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.sendrecv(src=part, dst=peer, send_to_rank=1 - _prg, recv_from_rank=1 - _prg,
                  pipe_id=_ROUTER_SPLIT_PIPE_ID)
    if _prg == 1:
        _quant_lane_to_packed(x_sb[0:T_shard, Hh:H], packed_shared, 1, T_shard, H, W, x_shard.dtype)
    if _prg == 0:
        logits = nl.ndarray((T_shard, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=logits, data1=part, data2=peer, op=nl.add)
        scores = nl.ndarray((T_shard, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=scores, op=nl.sigmoid, data=logits)
        aff_sb = _glm53_router_topk_program0(
            normed=normed_shared,
            router_weights=router_weights,
            router_bias=router_bias,
            expert_affinities=affinities_shared,
            expert_index=expert_index_shared,
            top_k=top_k,
            routed_scaling_factor=routed_scaling_factor,
            scores_sbuf=scores,
        )
        nisa.dma_copy(dst=packed_shared[0:T_shard, Hh + 4 : W], src=aff_sb[0:T_shard, 0:E])
    nisa.core_barrier(data=affinities_shared, cores=_LNC_CORES)
    nisa.core_barrier(data=expert_index_shared, cores=_LNC_CORES)

    # weight prefetch (the GLM gigakernel's prefetch_expert_lnc2 for the row-FP8 path): the first 3 gate/up weight
    # chunks of the first local routed expert are issued here, in program order ahead of the EP dispatch AllGather,
    # so they stream while the collectives run; that expert's projection takes them
    _pf_tiles = _prefetch_first_expert(routed_gate_up_weights, H, _PREFETCH_CHUNKS) if pack_dispatch else None
    nisa.core_barrier(data=packed_shared, cores=_LNC_CORES)
    packed_ep = _all_gather_shared_lnc2(
        src=packed_shared,
        dst_rows=T_ep,
        replica_group=ep_replica_group,
        name="packed_ep",
    )
    hidden_ep_collective = packed_ep.view(nl.float8_e4m3)[0:T_ep, 0:H] if _fp8d else packed_ep[0:T_ep, 0:H]
    affinities_ep = _replicate_program0_columns_lnc2(
        src=packed_ep,
        column=(H // 2 + 4) if _fp8d else H,
        columns=E,
        name="affinities_ep_complete",
        pipe_id=_AFFINITY_EP_RELAY_PIPE_ID,
    )

    # The EP ReduceScatter sums every rank's partial of a row, so the shared expert's partials
    # ride it: each rank runs its TP slice of the shared expert over all the gathered rows, with
    # affinity 1 on its own TP group's rows and 0 elsewhere, and adds that into its routed
    # partial in SBUF. No TP ReduceScatter runs. Column tiling keeps the gathered rows stationary
    # and streams the weights, and leaves each PNC its row-major output half in SBUF.
    hidden_sb = _load_program0_hidden_shard_lnc2(gathered=hidden_ep_collective, pipe_id=_HIDDEN_EP_RELAY_PIPE_ID)
    if _fp8d:
        hidden_sb = _fp8_dispatch_act_lnc2(hidden_sb, packed_ep, H, T_ep, x_shard.dtype)
    if _pf_tiles is not None:
        _gate_up_proj.arm_prefetch(_pf_tiles)  # taken by the routed call's first expert
    routed_sb = _row_moe_tkg_lnc2(
        hidden_sb=hidden_sb,
        expert_gate_up_weights=routed_gate_up_weights,
        expert_gate_up_weights_scale=routed_gate_up_weights_scale,
        expert_down_weights=routed_down_weights,
        expert_down_weights_scale=routed_down_weights_scale,
        expert_affinities=affinities_ep,
        expert_index=expert_index_shared,
        rank_id=rank_id,
        mask_unselected_experts=False,
        down_column_tiling=True,
        output_in_sbuf=True,
        swiglu_limit=swiglu_limit,
    )
    shared_sb = _row_moe_tkg_lnc2(
        hidden_sb=hidden_sb,
        expert_gate_up_weights=shared_gate_up_weights,
        expert_gate_up_weights_scale=shared_gate_up_weights_scale,
        expert_down_weights=shared_down_weights,
        expert_down_weights_scale=shared_down_weights_scale,
        expert_affinities=_tp_group_row_mask_lnc2(rank_id, tp_size, T_shard, T_ep, nodes),
        expert_index=nl.ndarray((T_ep, 1), dtype=nl.int32, buffer=nl.sbuf),
        rank_id=shared_rank_id,
        mask_unselected_experts=False,
        down_column_tiling=True,
        output_in_sbuf=True,
    )
    nisa.tensor_tensor(dst=routed_sb, data1=routed_sb, data2=shared_sb, op=nl.add)
    routed_source = nl.ndarray(
        (T_ep, H), dtype=x_shard.dtype, buffer=nl.shared_hbm, name=unique_name("routed_source")
    )
    _publish_halves_program0_lnc2(routed_sb, routed_source, _ROUTED_RS_SOURCE_RELAY_PIPE_ID)
    nisa.core_barrier(data=routed_source, cores=_LNC_CORES)
    routed_shard = _reduce_scatter_moe_output_lnc2(
        partial=routed_source,
        output_rows=T_shard,
        replica_group=ep_replica_group,
        name="routed_shard",
    )
    shared_shard = None


    out = nl.ndarray((T_shard, H), dtype=x_shard.dtype, buffer=nl.shared_hbm, name=unique_name("moe_layer_out"))
    _add_lane_owned_hidden_lnc2(
        routed=routed_shard,
        shared=shared_shard,
        out=out,
        residual=residual,
    )

    # The flattened production path consumes only ``out``. Keep the
    # implementation's fixed internal tuple without materializing a
    # shared-HBM output that the caller would immediately discard.
    affinities_out = affinities_ep
    return out, affinities_out


def _moe_layer_sparse(x_shard, gamma, router_weights, router_bias, shared_gate_up_weights,
                      shared_gate_up_weights_scale, shared_down_weights, shared_down_weights_scale, rank_id,
                      shared_rank_id, ep_replica_group, ep_size, tp_size, top_k, eps, routed_scaling_factor, residual,
                      swiglu_limit, sparse):
    """The MoE layer with touched-only routed experts (moe_sparse.py). Head, dispatch, shared expert and combine are
    the dense layer's, instruction for instruction (split MoE head, FP8 dispatch, one EP AllGather, the shared expert
    riding the EP ReduceScatter); between the dispatch and the combine the routed partial comes from this rank's
    column slice of the layer's selected expert slots instead of its 4 whole experts:

      selection (first half)   keys / ranks / one-hot from the gathered affinities and the live-row mask
      own lane, peer lane      this program's dispatched FP8 rows (as the dense layer), the peer lane's (whole slots)
      selection (second half)  compacted affinities, slot ids, gather offset tiles
      routed_rows              the slot loop (+ the overflow region)

    ``sparse["shared_first"]``: the shared expert ahead of the slot loop (its matmuls run while the first gathers are
    in flight) instead of after it."""
    T_shard, H = x_shard.shape
    E = router_weights.shape[-1]
    T_ep = T_shard * ep_size
    size = int(sparse["size"])
    kernel_assert((H, E, T_ep) == (_sparse.H, _sparse.E, _sparse.T) and size % _sparse.GS == 0 and 0 < size <= E,
                  f"{_ERROR_PREFIX} sparse experts: shapes {(H, E, T_ep)} / size {size}")
    kernel_assert(nl.num_programs(axes=0) == 2 and x_shard.dtype == nl.bfloat16 and T_shard % 2 == 0,
                  f"{_ERROR_PREFIX} sparse experts: LNC2, bf16 rows, an even number of rows a rank")
    kernel_assert(ep_replica_group._value == [list(range(ep_size))],
                  f"{_ERROR_PREFIX} EP group must list all {ep_size} ranks in order")
    _rH1 = H // _P_MAX
    _rH1h = _rH1 // 2
    _prg = nl.program_id(0)
    # the selection's constant tiles and the live-row stationary, this layer's own (issued first: they stream under
    # the head)
    consts = _sparse.begin(sparse["ctab"], sparse["live"])
    # ---- split MoE head (the dense layer's)
    _rw_half = nl.ndarray((_P_MAX, _rH1h, E), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=_rw_half, src=router_weights.ap(pattern=[[E, _P_MAX], [_P_MAX * E, _rH1h], [1, E]],
                                                      offset=_prg * (H // 2) * E),
                  dge_mode=nisa.dge_mode.none)
    normed_shared = nl.ndarray((T_shard, H), dtype=x_shard.dtype, buffer=nl.shared_hbm,
                               name=unique_name("normed_shared"))
    x_sb = _assemble_full_input_program0_lnc2(x_shard=x_shard, rows=T_shard, columns=H, both=True)
    rmsnorm_inplace(x_sb[0:_P_MAX, 0:H], load_gamma_broadcast(gamma, T_shard), T_shard, eps)
    Hh = H // 2
    W = Hh + 4 + E
    packed_shared = nl.ndarray((T_shard, W), dtype=x_shard.dtype, buffer=nl.shared_hbm,
                               name=unique_name("packed_rows_fp8"))
    if _prg == 0:
        _quant_lane_to_packed(x_sb[0:T_shard, 0:Hh], packed_shared, 0, T_shard, H, W, x_shard.dtype)
    _c0 = _prg * Hh
    x_t = transpose_into_k_tiles(x_sb[0:T_shard, _c0 : _c0 + Hh], T_shard)
    part = _router_partial_logits(_rw_half, T_shard, E, _rH1h, x_t)
    peer = nl.ndarray((T_shard, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.sendrecv(src=part, dst=peer, send_to_rank=1 - _prg, recv_from_rank=1 - _prg, pipe_id=_ROUTER_SPLIT_PIPE_ID)
    if _prg == 1:
        _quant_lane_to_packed(x_sb[0:T_shard, Hh:H], packed_shared, 1, T_shard, H, W, x_shard.dtype)
    if _prg == 0:
        logits = nl.ndarray((T_shard, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=logits, data1=part, data2=peer, op=nl.add)
        scores = nl.ndarray((T_shard, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=scores, op=nl.sigmoid, data=logits)
        aff_sb = _glm53_router_topk_program0(
            normed=normed_shared, router_weights=router_weights, router_bias=router_bias, expert_affinities=None,
            expert_index=None, top_k=top_k, routed_scaling_factor=routed_scaling_factor, scores_sbuf=scores)
        nisa.dma_copy(dst=packed_shared[0:T_shard, Hh + 4 : W], src=aff_sb[0:T_shard, 0:E])
    # shared expert first: its gate/up weight chunks are issued here, ahead of the dispatch all-gather, and stream
    # under it (as the dense layer prefetches its first routed expert)
    _pf_tiles = (_prefetch_first_expert(shared_gate_up_weights, H, _PREFETCH_CHUNKS)
                 if sparse.get("shared_first") else None)
    nisa.core_barrier(data=packed_shared, cores=_LNC_CORES)
    # ---- EP dispatch
    packed_ep = _all_gather_shared_lnc2(src=packed_shared, dst_rows=T_ep, replica_group=ep_replica_group,
                                        name="packed_ep")
    ranked = _sparse.select_rank(size, packed_ep[0:T_ep, Hh + 4 : W], consts, sparse.get("touched"))
    hidden_sb = _load_program0_hidden_shard_lnc2(gathered=packed_ep.view(nl.float8_e4m3)[0:T_ep, 0:H],
                                                 pipe_id=_HIDDEN_EP_RELAY_PIPE_ID)
    hidden_sb = _fp8_dispatch_act_lnc2(hidden_sb, packed_ep, H, T_ep, x_shard.dtype)
    peer_rows = _sparse.peer_lane(packed_ep, H, T_ep)
    sel = _sparse.select_tiles(size, ranked, consts, sparse["gu_base"], sparse["dn_base"])

    def shared_rows():
        return _row_moe_tkg_lnc2(
            hidden_sb=hidden_sb, expert_gate_up_weights=shared_gate_up_weights,
            expert_gate_up_weights_scale=shared_gate_up_weights_scale, expert_down_weights=shared_down_weights,
            expert_down_weights_scale=shared_down_weights_scale,
            expert_affinities=_tp_group_row_mask_lnc2(rank_id, tp_size, T_shard, T_ep, 1),
            expert_index=nl.ndarray((T_ep, 1), dtype=nl.int32, buffer=nl.sbuf), rank_id=shared_rank_id,
            mask_unselected_experts=False, down_column_tiling=True, output_in_sbuf=True)

    shared_sb = None
    if sparse.get("shared_first"):
        _gate_up_proj.arm_prefetch(_pf_tiles)  # taken by the shared expert's gate/up projection
        shared_sb = shared_rows()
    _, xq_sb, s_col_sb = _w8a8_mod._cache[id(hidden_sb)]  # this program's dispatched FP8 rows and row scales
    routed_sb = _sparse.routed_rows(size, xq_sb, s_col_sb, peer_rows, sparse["tgu"], sparse["tdn"], sparse["tsc"],
                                    sparse["layer"], sel, swiglu_limit)
    if shared_sb is None:
        shared_sb = shared_rows()
    nisa.tensor_tensor(dst=routed_sb, data1=routed_sb, data2=shared_sb, op=nl.add)
    # ---- EP combine (the dense layer's)
    routed_source = nl.ndarray((T_ep, H), dtype=x_shard.dtype, buffer=nl.shared_hbm,
                               name=unique_name("routed_source"))
    _publish_halves_program0_lnc2(routed_sb, routed_source, _ROUTED_RS_SOURCE_RELAY_PIPE_ID)
    nisa.core_barrier(data=routed_source, cores=_LNC_CORES)
    routed_shard = _reduce_scatter_moe_output_lnc2(partial=routed_source, output_rows=T_shard,
                                                   replica_group=ep_replica_group, name="routed_shard")
    out = nl.ndarray((T_shard, H), dtype=x_shard.dtype, buffer=nl.shared_hbm, name=unique_name("moe_layer_out"))
    _add_lane_owned_hidden_lnc2(routed=routed_shard, shared=None, out=out, residual=residual)
    return out, None


def _fp8_dispatch_act_lnc2(hidden_f8, packed_ep, H, T_ep, io_dtype):
    """FP8 dispatch: this PNC's gathered FP8 lane [128, T, H1] and its scale column -> the W8A8 activation
    (xq [128, K, T], s [T, 1]) registered for a stand-in io-dtype hidden of the same shape, which the expert calls
    take instead (their gate/up projections read only the activation; any other read of it fails the trace). Each
    PNC loads its own lane's scale from the (barrier-complete) gathered rows."""
    P, T, K = hidden_f8.shape
    xq = nl.ndarray((P, K, T), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    nisa.tensor_copy(dst=xq, src=hidden_f8.permute((0, 2, 1)))
    s_col = nl.ndarray((T_ep, 1), dtype=nl.float32, buffer=nl.sbuf)
    pid = nl.program_id(0)
    nisa.dma_copy(dst=s_col, src=packed_ep.view(nl.float32)[0:T_ep, H // 4 + pid : H // 4 + pid + 1])
    stand_in = nl.ndarray((P, T, K), dtype=io_dtype, buffer=nl.sbuf)
    _w8a8_mod._cache[id(stand_in)] = (stand_in, xq, s_col)
    _w8a8_mod.REQUIRED.add(id(stand_in))
    return stand_in


@nki.jit
def _prefetch_first_expert(routed_gate_up_weights, H, n_chunks):
    """The first local routed expert's first n_chunks gate/up chunks, issued now
    (mlp_tkg_gate_up_projection.prefetch_gate_up_tiles), for the routed call's first gate/up projection to take."""
    h_shard = H // len(_LNC_CORES)
    return _gate_up_proj.prefetch_gate_up_tiles(
        routed_gate_up_weights.select(dim=0, index=0),
        H0=128,
        H_per_shard=h_shard,
        h_shard_offset=nl.program_id(0) * h_shard,
        HTile=1024,  # the auto-alloc gate/up tile (mlp_tkg_constants.calculate_gate_up_tiles: min_HTile, FP8)
        n_chunks=n_chunks,
    )


def hy4_moe_decode_layer(
    x_shard: nl.NkiTensor,  # [T_shard, H] bf16
    gamma: nl.NkiTensor,  # [1, H] bf16
    router_weights: nl.NkiTensor,  # [H, E] bf16
    router_bias: nl.NkiTensor,  # [1, E] fp32
    routed_gate_up_weights: nl.NkiTensor,  # [E_L, H, 2, I] float8_e4m3
    routed_gate_up_weights_scale: nl.NkiTensor,  # [E_L, 2, I] fp32
    routed_down_weights: nl.NkiTensor,  # [E_L, I, H] float8_e4m3
    routed_down_weights_scale: nl.NkiTensor,  # [E_L, H] fp32
    shared_gate_up_weights: nl.NkiTensor,  # [1, H, 2, I_sh] float8_e4m3
    shared_gate_up_weights_scale: nl.NkiTensor,  # [1, 2, I_sh] fp32
    shared_down_weights: nl.NkiTensor,  # [1, I_sh, H] float8_e4m3
    shared_down_weights_scale: nl.NkiTensor,  # [1, H] fp32
    shared_affinities: nl.NkiTensor,  # [T_sh, 1] bf16 ones
    rank_id: nl.NkiTensor,  # [1, 1] uint32
    shared_rank_id: nl.NkiTensor,  # [1, 1] uint32 zero
    ep_replica_group: ReplicaGroup,
    tp_replica_group: ReplicaGroup,
    ep_size: int,
    tp_size: int,
    top_k: int,
    eps: float,
    routed_scaling_factor: float,
    residual: nl.NkiTensor | None = None,
    ep_inter_replica_group: ReplicaGroup | None = None,
    ep_intra_replica_group: ReplicaGroup | None = None,
    swiglu_limit: float = 0.0,
    sparse: dict | None = None,
):
    """Run the giga-internal MoE block without publishing unused affinities.

    With ``residual`` it returns the next residual stream rather than the MoE delta.
    """
    out, _affinities_private = _glm53_moe_decode_layer_dp_tp_ep_fp8_impl(
        x_shard=x_shard,
        gamma=gamma,
        router_weights=router_weights,
        router_bias=router_bias,
        routed_gate_up_weights=routed_gate_up_weights,
        routed_gate_up_weights_scale=routed_gate_up_weights_scale,
        routed_down_weights=routed_down_weights,
        routed_down_weights_scale=routed_down_weights_scale,
        shared_gate_up_weights=shared_gate_up_weights,
        shared_gate_up_weights_scale=shared_gate_up_weights_scale,
        shared_down_weights=shared_down_weights,
        shared_down_weights_scale=shared_down_weights_scale,
        shared_affinities=shared_affinities,
        rank_id=rank_id,
        shared_rank_id=shared_rank_id,
        ep_replica_group=ep_replica_group,
        tp_replica_group=tp_replica_group,
        ep_size=ep_size,
        tp_size=tp_size,
        top_k=top_k,
        eps=eps,
        routed_scaling_factor=routed_scaling_factor,
        publish_affinities_out=False,
        residual=residual,
        ep_inter_replica_group=ep_inter_replica_group,
        ep_intra_replica_group=ep_intra_replica_group,
        swiglu_limit=swiglu_limit,
        **({} if sparse is None else {"sparse": sparse}),
    )
    return out


def _glm53_router_topk_program0(
    normed: nl.NkiTensor,
    router_weights: nl.NkiTensor,
    router_bias: nl.NkiTensor,
    expert_affinities: nl.NkiTensor | None,
    expert_index: nl.NkiTensor | None,
    top_k: int,
    routed_scaling_factor: float,
    router_weights_sbuf: nl.NkiTensor | None = None,
    scores_sbuf: nl.NkiTensor | None = None,
) -> nl.NkiTensor:
    """Run exact noaux routing on the caller-designated single writer.
    (``scores_sbuf``: the [T, E] fp32 sigmoid scores already computed by the split MoE head.)

    This is the ``n_group=topk_group=1`` specialization of the DeepSeek noaux
    router. Group scoring and pruning are identities at that setting, so the
    helper goes directly from biased selection scores to global top-k.
    ``normed`` is HBM rows or an LNC1 residual tile; see :func:`_glm53_router_scores`.
    ``router_weights_sbuf`` is the weights already loaded by :func:`load_router_weights_sbuf`. Returns the
    dense ``[T, E]`` bf16 affinities in SBUF; a None ``expert_affinities`` / ``expert_index`` is not written.
    """
    T, H = residual_rows(normed)
    weight_H, E = router_weights.shape
    kernel_assert(weight_H == H, f"{_ERROR_PREFIX} router weight H={weight_H} must match H={H}")
    kernel_assert(T <= _P_MAX, f"{_ERROR_PREFIX} router T={T} must be <= {_P_MAX}")
    kernel_assert(H % _P_MAX == 0, f"{_ERROR_PREFIX} router H={H} must be divisible by {_P_MAX}")
    kernel_assert(E <= 512, f"{_ERROR_PREFIX} router E={E} must be <= 512")
    kernel_assert(E % 8 == 0, f"{_ERROR_PREFIX} router E={E} must be divisible by 8")
    kernel_assert(1 <= top_k and top_k <= 8, f"{_ERROR_PREFIX} router top_k={top_k} must be in [1, 8]")
    kernel_assert(normed.dtype == nl.bfloat16, f"{_ERROR_PREFIX} router input must be bf16")
    kernel_assert(router_weights.dtype == nl.bfloat16, f"{_ERROR_PREFIX} router weights must be bf16")
    kernel_assert(router_bias.dtype == nl.float32, f"{_ERROR_PREFIX} router correction bias must be fp32")

    shapes = DeepseekV3RouterShape(
        n_tokens=T,
        hidden=H,
        n_experts=E,
        n_group=1,
        topk_group=1,
        top_k=top_k,
        normed_h_major=False,
        weight_h_major=True,
        dtype=normed.dtype,
    )

    for_choice_sbuf = _add_selection_bias(scores_sbuf, router_bias, shapes)
    affinity_sbuf = _threshold_affinity(scores_sbuf, for_choice_sbuf, routed_scaling_factor, shapes)

    affinity_bf16_sbuf = nl.ndarray((T, E), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=affinity_bf16_sbuf, src=affinity_sbuf)
    if expert_affinities is not None:
        nisa.dma_copy(dst=expert_affinities, src=affinity_bf16_sbuf)
    if expert_index is not None:
        expert_index_sbuf = _select_top_experts(for_choice_sbuf, shapes)
        expert_index_i32_sbuf = nl.ndarray((T, top_k), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=expert_index_i32_sbuf, src=expert_index_sbuf[:, 0:top_k])
        nisa.dma_copy(dst=expert_index, src=expert_index_i32_sbuf)
    return affinity_bf16_sbuf


def _threshold_affinity(
    scores_sbuf: nl.NkiTensor,
    for_choice_sbuf: nl.NkiTensor,
    routed_scaling_factor: float,
    shapes: DeepseekV3RouterShape,
) -> nl.NkiTensor:
    """Normalized, scaled affinities of the experts whose ``for_choice`` is at least its top_k-th value.

    Without a tie at the top_k-th value that is the max8 / find_index8 selection. It takes one pass
    over the experts instead of a top_k-deep one-hot compare-and-add unroll on the routing chain.
    """
    T, E, top_k = shapes.n_tokens, shapes.n_experts, shapes.top_k
    top_vals_sbuf = nl.ndarray((T, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.max8(dst=top_vals_sbuf, src=for_choice_sbuf)
    gathered_sbuf = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=gathered_sbuf,
        data=for_choice_sbuf,
        op0=nl.greater_equal,
        operand0=top_vals_sbuf[:, top_k - 1 : top_k],
        op1=nl.multiply,
        operand1=scores_sbuf,
    )
    weight_sum_sbuf = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=weight_sum_sbuf, op=nl.add, data=gathered_sbuf, axis=1, keepdims=True)
    nisa.tensor_scalar(dst=weight_sum_sbuf, data=weight_sum_sbuf, op0=nl.add, operand0=1e-20)
    nisa.reciprocal(dst=weight_sum_sbuf, data=weight_sum_sbuf)
    affinity_sbuf = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=affinity_sbuf,
        data=gathered_sbuf,
        op0=nl.multiply,
        operand0=weight_sum_sbuf,
        op1=nl.multiply,
        operand1=float(routed_scaling_factor),
    )
    return affinity_sbuf


def _quant_lane_to_packed(cols, packed_shared, lane, T, H, W, dtype):
    """One PNC lane's FP8 row quantization for the FP8 dispatch into its columns of ``packed_shared``: fp8 words [lane*H/4, (lane+1)*H/4) and the fp32
    scale at words [H/2 + 2*lane, H/2 + 2*lane + 2)."""
    Hh = H // 2
    pk = nl.ndarray((T, W), dtype=dtype, buffer=nl.sbuf)
    pk_f8 = pk.view(nl.float8_e4m3)
    pk_f32 = pk.view(nl.float32)
    hi = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    lo = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=hi, op=nl.maximum, data=cols, axis=1)
    nisa.tensor_reduce(dst=lo, op=nl.minimum, data=cols, axis=1)
    amax = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=amax, data=lo, op0=nl.multiply, operand0=-1.0, op1=nl.maximum, operand1=hi)
    sc = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sc, data=amax, op0=nl.maximum, operand0=1e-12, op1=nl.multiply,
                       operand1=1.0 / _w8a8_mod.FP8_MAX)
    inv = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv, data=sc)
    nisa.tensor_scalar(dst=pk_f8[0:T, lane * Hh : (lane + 1) * Hh], data=cols, op0=nl.multiply, operand0=inv)
    nisa.tensor_copy(dst=pk_f32[0:T, H // 4 + lane : H // 4 + lane + 1], src=sc)
    w0 = lane * (H // 4)
    nisa.dma_copy(dst=packed_shared[0:T, w0 : w0 + H // 4], src=pk[0:T, w0 : w0 + H // 4])
    s0 = H // 2 + 2 * lane
    nisa.dma_copy(dst=packed_shared[0:T, s0 : s0 + 2], src=pk[0:T, s0 : s0 + 2])


def _router_partial_logits(w: nl.NkiTensor, T: int, E: int, n_k: int, x_tiles2d: nl.NkiTensor) -> nl.NkiTensor:
    """The split MoE head's [T, E] fp32 partial logits over ``n_k`` k-tiles (x_tiles2d [P, n_k * T], k-tile k in
    columns [k T, (k + 1) T); w [P, n_k, E]): the band-packed PE pass of :func:`_glm53_router_scores` on this PNC's
    half of the contraction."""
    column_tile = _PE_COLUMN_TILE_32
    n_bands = _P_MAX // column_tile
    logits_psum = nl.ndarray((_P_MAX, E), dtype=nl.float32, buffer=nl.psum)
    for h_tile in nl.affine_range(n_k):
        band_offset = (h_tile % n_bands) * column_tile
        nisa.nc_matmul(
            dst=logits_psum[nl.ds(band_offset, T), :],
            stationary=x_tiles2d[0:_P_MAX, nl.ds(h_tile * T, T)],
            moving=w.select(dim=1, index=h_tile),
            tile_position=(0, band_offset),
            tile_size=(_P_MAX, column_tile),
            accumulate=(h_tile >= n_bands),
        )
    logits_sbuf = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=logits_sbuf, src=logits_psum[0:T, :])
    for band in range(1, min(n_k, n_bands)):
        nisa.tensor_tensor(
            dst=logits_sbuf,
            data1=logits_sbuf,
            data2=logits_psum[nl.ds(band * column_tile, T), :],
            op=nl.add,
        )
    return logits_sbuf


def _validate_moe_decode_layer_fp8(
    T_shard: int,
    H: int,
    E: int,
    E_L: int,
    I: int,
    I_sh: int,
    T_sh: int,
    ep_size: int,
    tp_size: int,
    top_k: int,
    ep_replica_group: ReplicaGroup,
    tp_replica_group: ReplicaGroup,
    x_dtype,
    router_bias_dtype,
    routed_gate_up_weights_dtype,
    routed_gate_up_weights_scale_shape,
    routed_gate_up_weights_scale_dtype,
    routed_down_weights_shape,
    routed_down_weights_dtype,
    routed_down_weights_scale_shape,
    routed_down_weights_scale_dtype,
    shared_experts: int,
    shared_gate_up_weights_dtype,
    shared_gate_up_weights_scale_shape,
    shared_gate_up_weights_scale_dtype,
    shared_down_weights_shape,
    shared_down_weights_dtype,
    shared_down_weights_scale_shape,
    shared_down_weights_scale_dtype,
    shared_affinity_rows: int,
) -> None:
    """Reject layouts outside this Trn2 LNC=2 composition contract."""
    n_programs = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
    kernel_assert(
        n_programs == 2,
        f"{_ERROR_PREFIX} requires LNC=2, got {n_programs} programs",
    )
    kernel_assert(
        nisa.get_nc_version() == nisa.nc_version.gen3,
        f"{_ERROR_PREFIX} targets Trn2/gen3, got {nisa.get_nc_version()=}",
    )
    kernel_assert(x_dtype == nl.bfloat16, f"{_ERROR_PREFIX} activations must be bf16, got {x_dtype}")
    kernel_assert(
        router_bias_dtype == nl.float32,
        f"{_ERROR_PREFIX} router_bias must be fp32, got {router_bias_dtype}",
    )
    kernel_assert(T_shard <= _P_MAX, f"{_ERROR_PREFIX} T_shard must be <= {_P_MAX}, got {T_shard}")
    kernel_assert(T_sh <= _P_MAX, f"{_ERROR_PREFIX} T_sh must be <= {_P_MAX}, got {T_sh}")
    kernel_assert(H % (2 * _P_MAX) == 0, f"{_ERROR_PREFIX} H must be divisible by 256, got {H}")
    kernel_assert(
        E == E_L * ep_size,
        f"{_ERROR_PREFIX} expected E == E_L * ep_size, got E={E}, E_L={E_L}, ep_size={ep_size}",
    )
    kernel_assert(top_k <= E, f"{_ERROR_PREFIX} top_k={top_k} exceeds E={E}")
    kernel_assert(
        ep_size % tp_size == 0,
        f"{_ERROR_PREFIX} ep_size={ep_size} must be divisible by tp_size={tp_size}",
    )

    kernel_assert(
        routed_gate_up_weights_dtype == nl.float8_e4m3,
        f"{_ERROR_PREFIX} routed gate/up weights must be ordinary float8_e4m3",
    )
    kernel_assert(
        routed_down_weights_dtype == nl.float8_e4m3,
        f"{_ERROR_PREFIX} routed down weights must be ordinary float8_e4m3",
    )
    kernel_assert(
        routed_down_weights_shape == (E_L, I, H),
        f"{_ERROR_PREFIX} routed down weights must be {(E_L, I, H)}",
    )
    kernel_assert(
        routed_gate_up_weights_scale_dtype == nl.float32 and routed_down_weights_scale_dtype == nl.float32,
        f"{_ERROR_PREFIX} routed scales must be fp32",
    )
    routed_row_scales = routed_gate_up_weights_scale_shape == (E_L, 2, I) and routed_down_weights_scale_shape == (
        E_L,
        H,
    )
    routed_block_scales = routed_gate_up_weights_scale_shape == (
        E_L,
        2,
        I // _P_MAX,
        H // _P_MAX,
    ) and routed_down_weights_scale_shape == (E_L, H // _P_MAX, I // _P_MAX)
    kernel_assert(
        routed_row_scales or routed_block_scales,
        f"{_ERROR_PREFIX} routed scales must be ROW or compact 128x128 block scales",
    )

    kernel_assert(shared_experts == 1, f"{_ERROR_PREFIX} shared expert count must be 1")
    kernel_assert(
        shared_gate_up_weights_dtype == nl.float8_e4m3 and shared_down_weights_dtype == nl.float8_e4m3,
        f"{_ERROR_PREFIX} shared weights must be ordinary float8_e4m3",
    )
    kernel_assert(
        shared_down_weights_shape == (1, I_sh, H),
        f"{_ERROR_PREFIX} shared down weights must be {(1, I_sh, H)}",
    )
    kernel_assert(
        shared_gate_up_weights_scale_dtype == nl.float32 and shared_down_weights_scale_dtype == nl.float32,
        f"{_ERROR_PREFIX} shared scales must be fp32",
    )
    shared_row_scales = shared_gate_up_weights_scale_shape == (1, 2, I_sh) and shared_down_weights_scale_shape == (1, H)
    shared_block_scales = shared_gate_up_weights_scale_shape == (
        1,
        2,
        I_sh // _P_MAX,
        H // _P_MAX,
    ) and shared_down_weights_scale_shape == (1, H // _P_MAX, I_sh // _P_MAX)
    kernel_assert(
        shared_row_scales or shared_block_scales,
        f"{_ERROR_PREFIX} shared scales must be ROW or compact 128x128 block scales",
    )
    kernel_assert(
        shared_affinity_rows == T_sh,
        f"{_ERROR_PREFIX} shared affinities need T_sh={T_sh} rows, got {shared_affinity_rows}",
    )

    kernel_assert(
        ep_replica_group._value == [list(range(ep_size))],
        f"{_ERROR_PREFIX} EP group must list all {ep_size} ranks in order",
    )
    kernel_assert(
        tp_replica_group._value == [list(range(d * tp_size, (d + 1) * tp_size)) for d in range(ep_size // tp_size)],
        f"{_ERROR_PREFIX} TP groups must be consecutive blocks of {tp_size}",
    )
