# SPDX-License-Identifier: Apache-2.0
"""Weights-outer FP8 routed-expert kernel of the GLM-5.2 prefill MoE (Trn2, LNC2).

``GlmMoeDsaPrefillMoE`` runs its FP8 routed experts with this kernel
(``prefill_moe_weights_outer.run_fp8_moe_cte_weights_outer``). The decode model
does not use it.

Problem
    ``MoECTEImplementation.shard_on_i_hybrid`` (nkilib ``bwmm_shard_on_I.py``)
    processes one token block of 256 at a time. For each block it loads the
    expert weights again with a run-time expert index, and it casts each FP8
    weight tile to BF16 again. At 32,768 tokens a rank has about 36 blocks for
    8 experts, so each expert weight is loaded and cast about 4.5 times.

General path
    The kernel walks the local experts in a static loop. For each expert it
    loads the FP8 weights of this core and the gate/up scales with 3 static
    DMAs, one time, into one of two SBUF sets: the weights of expert e+1 load
    while the blocks of expert e run. One DMA broadcasts the down scale of the
    expert to the 128 partitions. A dynamic loop then processes the active
    blocks of the expert, 2 blocks in each iteration, and a second loop
    processes the last block of an odd count. The matmuls read the FP8 weights
    directly: the Tensor Engine accepts a BF16 and an FP8 operand in one
    matmul. Other parts of the schedule:

    * Before the zero fill, the kernel issues the block counts (software DGE),
      the weights of experts 0 and 1, the down scale of expert 0, the gather
      and the transposes of the first block. These do not read the output. The
      zero fill then has a queue of its own. Each core zeroes half of the
      output rows, and a core barrier follows.
    * The gather of block i+1 runs during block i, and the transposes of block
      i+1 run at the end of block i, so they overlap its stores. One PSUM bank
      holds the transposes of ``1024 / B`` H tiles, and one copy on the Scalar
      engine evicts it.
    * The zero fills of the block buffers run one time, before the block loops.
      The token-index tensors of a block have fixed SBUF addresses.
    * A block loads only the old output rows that its core updates. The core
      exchange and the update of each 1024-column chunk run when the chunk is
      ready, and one DMA stores 2 chunks.
    * One core barrier on the output follows the block loops of each expert. A
      token occurs one time in the blocks of one expert, so no block of an
      expert reads a row that another block of the same expert writes.

Static paths (T <= ``STATIC_PATH_MAX_ROWS``)
    At the 4,096-row prefill bucket a rank has about one block for each local
    expert, with 25-45 % real rows. Each dynamic loop boundary is a sync and a
    drain of all engines. It costs about 12 us, also with no iteration, and the
    drain waits for the weight DMA of the next expert. On the general path these
    costs are larger than the blocks.

    The kernel counts the blocks on the device and selects one of two paths.
    Each path is a dynamic loop with 0 or 1 iterations:

    * All-128 path: every active block has at most 128 rows (position 128 of
      each active block is empty). One static pass runs one 128-row tile for
      each expert.
    * Tile path: some active block has more than 128 rows. Each expert runs its
      first 128-row tile in the static pass, then a dynamic loop over its other
      128-row tiles. Tile t holds the positions 128 t ... 128 t + 127 of the
      token map, so the tiles of an expert are contiguous, and only the last
      tile of an expert can have empty positions. An expert with more than 128
      rows runs ceil(rows / 128) tiles, not ceil(rows / 256) blocks of 256: with
      real routing most experts have at most 128 rows, so most loops have 0
      iterations. An expert with no rows runs the next tile with its token
      indices masked to -1, so the tile reads and writes no output row, and the
      next expert runs the same tile again. The next tile of a step is the next
      tile of the expert, or the first tile of the next expert after the last one.

    On the all-128 path an expert with no rows runs block N-1, which is empty (at
    most E blocks are active, and N > E). The static pass has no loop boundary
    between experts, so the weight DMA of expert e+1 overlaps the block of
    expert e. On the tile path a loop boundary follows the first tile of each
    expert. Before the weights of expert e+1, the down scale of expert e loads
    on the same queue. The static paths load the weights on the
    Scalar queue, as the general path. The software DGE queue (GpSimd) is about
    5 % faster standalone, but no serving run has used it yet.

    All static paths split the output update over the cores by columns, for the
    128-row tiles and for the 256-row blocks: core c updates the columns
    ``[c H / 2, (c + 1) H / 2)`` of every row. Step p computes the
    ``HALF_CHUNK`` chunks p and p + H / (2 HALF_CHUNK), and each core sends its
    partial of the chunk of the other core. A B tile has one old-row gather and
    one store of H / 2 contiguous columns for each row. After the zero fill and its barrier, each
    core reads and writes only its own output columns. So the static paths
    have no core barrier, and no core barrier is inside a dynamic loop. The
    first static-path kernel had one barrier after each expert inside the
    0/1-iteration path loops, and it hung in the 64-rank serving graph. A
    standalone run did not reproduce the hang. The barriers in the
    device-conditional loops are the suspect.

    A larger T compiles only the general path above, with the instructions of
    the general path before the static paths were added.

Measured gain
    At the served shape (32,768 tokens, 8 experts, median rank) the general path
    takes 3.41 ms against 6.43 ms for ``shard_on_i_hybrid`` (hot rank: 4.73 ms
    against 9.78 ms). In the 78-layer 1.04M-token prefill, the kernel cut the
    TTFT from 130.6 s to 112.7 s.

    Standalone device time of one call, EP16 x TP4 rank (16 local experts,
    H=6144, I_TP=512, B=256), top-8 routing over 256 experts, against the
    general path: 4,096 rows with 2,048 uniform tokens 0.89 ms (all-128 path)
    against 1.90 ms; 3,840 uniform tokens 1.22 ms (tile path) against 1.93 ms;
    3,840 tokens with one expert at 473 rows 1.32 ms against 1.98 ms, at 900 rows
    1.45 ms against 2.06 ms, two experts at 400 rows 1.42 ms against 2.03 ms.
    16,384 and 32,768 rows: the general path, no change.

Exactness
    Each path processes the same blocks in the same expert order as
    ``shard_on_i_hybrid``. The per-row arithmetic is the same: the same matmul
    operands (an FP8 value is exact in BF16), the same PSUM accumulation order
    over H and over the I tiles of a core, the same FP32 scale multiplies, the
    same BF16 roundings, the same BF16 add of the two core partials and the same
    ``new * affinity + old`` update. A 128-row tile computes each row as a
    256-row block does: a matmul column or row does not depend on the other
    columns or rows. The output is bitwise equal to the output of
    ``shard_on_i_hybrid`` in the NKI simulator, and to the output of the general
    path on the device.

Preconditions (``build_blockwise_mapping`` guarantees them)
    ``block_to_expert`` does not decrease, and the active blocks
    (``conditions == 1``) are a prefix. The rows of an expert are a prefix of
    its blocks (an empty position holds -1). Thus the blocks of expert e are the
    ``count_e`` blocks that follow the blocks of the experts before e, and only
    the last block of an expert can have an empty position 128.

This module imports no torch code at import time, so a standalone harness can
load it by path.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.moe.moe_cte.bwmm_shard_on_I import (
    DimensionSizes,
    check_blockwise_mm_shard_I_kernel_compatibility,
    create_block_hidden_states,
)
from nkilib.core.moe.moe_cte.moe_cte_utils import (
    PSUM_SIZE,
    TILE_SIZE,
    ActivationQuantMode,
    Configs,
    SkipMode,
    calculate_expert_affinities,
    compute_intermediate_states,
    div_ceil,
    stream_shuffle_broadcast,
)
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from nkilib.core.utils.kernel_assert import kernel_assert

# The largest local expert count that the kernel accepts.
MAX_LOCAL_EXPERTS = 16

# The blocks in each iteration of the grouped block loop of an expert.
BLOCKS_PER_ITER = 2
# The 1024-column chunks of the output that one store DMA writes.
STORE_GROUP = 2
# The static DMA queue of the expert weights and scales (hardware DGE of the Scalar engine).
WEIGHT_QUEUE = "scalar"
# The largest T that compiles the static paths (see "Static paths" in the module docstring).
# A larger T compiles only the per-expert loops, with the schedule of the serving kernel.
STATIC_PATH_MAX_ROWS = 4096
# The weight and the zero-fill queues of a kernel that has the static paths: the queues of
# the general path, which serving has used. "gpsimd" (the software DGE) is ~5 % faster
# standalone but untested in serving. (The Sync weight queue of the first static-path
# kernel is a hang suspect in the serving graph; see the module docstring.)
STATIC_WEIGHT_QUEUE = "scalar"
STATIC_ZERO_QUEUE = "sync"
# The queue of the FP8 gate/up weights on the static paths (None: the weight queue).
STATIC_GUP_QUEUE = None
# The output columns of one exchange step of the column split (static paths).
HALF_CHUNK = 1024


def _hwdge_engine(queue: str):
    """Return the engine that generates the hardware DGE descriptors of a static DMA queue."""
    kernel_assert(
        queue in ("sync", "scalar"),
        f"a hardware DGE queue is 'sync' or 'scalar', got {queue!r}",
    )
    return nisa.engine.scalar if queue == "scalar" else nisa.engine.sync


def _static_dma(dst, src, queue: str = "sync"):
    """A static DMA on ``queue``.

    ``queue`` "sync" (the default) or "scalar" selects the hardware DGE of that
    engine. "gpsimd" selects the software DGE (the GpSimd engine writes the
    descriptors).
    """
    if queue == "gpsimd":
        nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.swdge)
    else:
        nisa.dma_copy(
            dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=_hwdge_engine(queue)
        )


def _zero_output_half(output, shard_id, queue="sync"):
    """Zero the output rows of this core: the first half of the 128-row tiles on core 0, the rest on core 1.

    The zero tile comes from the Vector engine. The DMAs run on the Sync queue.
    """
    T, H = output.shape
    n_tiles = div_ceil(T, TILE_SIZE)
    zeros = nl.ndarray((TILE_SIZE, H), dtype=output.dtype, buffer=nl.sbuf)
    nisa.memset(dst=zeros, value=0.0, engine=nisa.vector_engine)
    half = div_ceil(n_tiles, 2)
    lo = 0 if shard_id == 0 else half
    hi = half if shard_id == 0 else n_tiles
    for tile_idx in range(lo, hi):
        rows = min(TILE_SIZE, T - tile_idx * TILE_SIZE)
        _static_dma(
            output[nl.ds(tile_idx * TILE_SIZE, rows), 0:H], zeros[0:rows, 0:H], queue
        )


def _group_ends(counts, group):
    """Return one ``[1, 1]`` int32 SBUF tensor for each count: the count rounded down to a multiple of ``group``.

    ``group`` is a power of 2. The block loop of an expert runs the blocks before this end in
    groups of ``group`` blocks, and the remaining 0 to ``group - 1`` blocks one at a time.
    """
    shift = group.bit_length() - 1
    kernel_assert(
        group >= 2 and (1 << shift) == group,
        f"the block group ({group}) must be 2, 4 or 8",
    )
    ends = []
    for cnt_i in counts:
        end_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=end_i, data=cnt_i, op0=nl.right_shift, operand0=shift)
        nisa.tensor_scalar(dst=end_i, data=end_i, op0=nl.multiply, operand0=group)
        ends.append(end_i)
    return ends


def _expert_block_counts(
    conditions, block_to_expert, N, E, token_position_to_id=None, B=0
):
    """Return E ``[1, 1]`` int32 SBUF tensors: the active blocks of each expert.

    The two input loads use the software DGE, so that the Sync queue holds only
    the output zero fill. If ``token_position_to_id`` is given, also return E
    ``[1, 1]`` int32 tensors: 1 if the last block of the expert has at most 128
    rows (position 128 of the block is empty), else 0.
    """
    b2e_i = nl.ndarray((1, N), dtype=nl.int32, buffer=nl.sbuf)
    _static_dma(b2e_i, block_to_expert.ap(pattern=[[N, 1], [1, N]], offset=0), "gpsimd")
    cond_i = nl.ndarray((1, N), dtype=nl.int32, buffer=nl.sbuf)
    _static_dma(cond_i, conditions.ap(pattern=[[N, 1], [1, N]], offset=0), "gpsimd")
    b2e_f = nl.ndarray((1, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=b2e_f, src=b2e_i)
    cond_f = nl.ndarray((1, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cond_f, src=cond_i)
    # key = block_to_expert for an active block and -1 for an empty block (exact in FP32).
    key = nl.ndarray((1, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=key, data1=b2e_f, data2=cond_f, op=nl.multiply)
    nisa.scalar_tensor_tensor(
        dst=key, data=cond_f, op0=nl.add, operand0=-1.0, op1=nl.add, operand1=key
    )
    counts = []
    hit = nl.ndarray((1, N), dtype=nl.float32, buffer=nl.sbuf)
    for e in range(E):
        cnt_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar_reduce(
            dst=hit,
            data=key,
            op0=nl.equal,
            operand0=float(e),
            reduce_op=nl.add,
            reduce_res=cnt_f,
        )
        cnt_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cnt_i, src=cnt_f)
        counts.append(cnt_i)
    if token_position_to_id is None:
        return counts
    # The rows of an expert are a prefix of its blocks, so only its last block can
    # have an empty position 128. hkey = block_to_expert for an active block with an
    # empty position 128, else -1.
    mid_i = nl.ndarray((1, N), dtype=nl.int32, buffer=nl.sbuf)
    _static_dma(
        mid_i,
        token_position_to_id.ap(pattern=[[N * B, 1], [B, N]], offset=TILE_SIZE),
        "gpsimd",
    )
    mid_f = nl.ndarray((1, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=mid_f, src=mid_i)
    empty_f = nl.ndarray((1, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=empty_f, data=mid_f, op0=nl.less, operand0=0.0)
    nisa.tensor_tensor(dst=empty_f, data1=empty_f, data2=cond_f, op=nl.multiply)
    hkey = nl.ndarray((1, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=hkey, data=b2e_f, op0=nl.add, operand0=1.0)
    nisa.tensor_tensor(dst=hkey, data1=hkey, data2=empty_f, op=nl.multiply)
    nisa.tensor_scalar(dst=hkey, data=hkey, op0=nl.add, operand0=-1.0)
    halves = []
    hhit = nl.ndarray((1, N), dtype=nl.float32, buffer=nl.sbuf)
    for e in range(E):
        h_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar_reduce(
            dst=hhit,
            data=hkey,
            op0=nl.equal,
            operand0=float(e),
            reduce_op=nl.add,
            reduce_res=h_f,
        )
        h_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=h_i, src=h_f)
        halves.append(h_i)
    return counts, halves


class _Resident(nl.NKIObject):
    """SBUF tensors that hold the weights and scales of the current expert(s).

    ``gup_w``, ``dp_w``, ``gup_scale`` and ``block_expert`` have one set for each
    weight buffer (expert e uses set ``e % n_buf``). ``dp_scale`` has one set.
    Each set is one tensor of each kind, so that one DMA fills it:
    ``gup_w[s]`` is ``[128, H / 128, 2, I_sh]``, ``dp_w[s]`` is ``[128, I_sh / 128, H]``
    and ``gup_scale[s]`` is ``[128, 2 * I_sh / 128]`` (column ``2 * t + g``).
    """

    gup_w: list
    dp_w: list
    gup_scale: list
    block_expert: list
    dp_scale: object


def _gup_stationary(res, buf, h_outer_idx, h_inner_idx, gate_or_up, i_start, num_i):
    """The ``[128, num_i]`` FP8 gate/up weight tile of H tile ``(h_outer, h_inner)``."""
    h_lin = h_outer_idx * (PSUM_SIZE // TILE_SIZE) + h_inner_idx
    return res.gup_w[buf][0:TILE_SIZE, h_lin, gate_or_up, i_start : i_start + num_i]


def _gup_scale(res, buf, i_tile_idx, gate_or_up):
    """The ``[128, 1]`` FP32 gate or up scale of I tile ``i_tile_idx``."""
    c = 2 * i_tile_idx + gate_or_up
    return res.gup_scale[buf][0:TILE_SIZE, c : c + 1]


def _dp_moving(res, buf, i_i, num_i, h_off, num_h):
    """The ``[num_i, num_h]`` FP8 down weight tile of I tile ``i_i``."""
    return res.dp_w[buf][0:num_i, i_i, h_off : h_off + num_h]


def _alloc_resident(H, I_TP_sharded, mm_dtype, n_buf):
    n_i = div_ceil(I_TP_sharded, TILE_SIZE)
    n_h = div_ceil(H, TILE_SIZE)
    res = _Resident()
    res.gup_w = []
    res.dp_w = []
    res.gup_scale = []
    res.block_expert = []
    for _ in range(n_buf):
        res.gup_w.append(
            nl.ndarray(
                (TILE_SIZE, n_h, 2, I_TP_sharded), dtype=mm_dtype, buffer=nl.sbuf
            )
        )
        res.dp_w.append(nl.ndarray((TILE_SIZE, n_i, H), dtype=mm_dtype, buffer=nl.sbuf))
        res.gup_scale.append(
            nl.ndarray((TILE_SIZE, 2 * n_i), dtype=nl.float32, buffer=nl.sbuf)
        )
        res.block_expert.append(nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf))
    res.dp_scale = nl.ndarray((TILE_SIZE, H), dtype=nl.float32, buffer=nl.sbuf)
    return res


def _load_expert_weights(
    e, buf, res, inps_w, dims, shard_id, queue=WEIGHT_QUEUE, gup_queue=None
):
    """Load the FP8 weights, the gate/up scales and the index of expert e (this core) into set ``buf``.

    3 static DMAs on ``queue``: ``gup_w[p, j, g, i] = W[e, 128 j + p, g, i_off + i]``,
    ``dp_w[p, t, h] = D[e, i_off + 128 t + p, h]`` and ``gup_scale[p, 2 t + g] = S[e, g I + i_off + 128 t + p]``.
    """
    gate_up_proj_weight, down_proj_weight, gate_up_proj_scale, _ = inps_w
    H, I_TP, I_sh = dims.H, dims.I_TP, dims.I_TP_sharded
    n_h = div_ceil(H, TILE_SIZE)
    n_i = div_ceil(I_sh, TILE_SIZE)
    i_off = shard_id * I_sh
    _static_dma(
        res.gup_w[buf][0:TILE_SIZE, 0:n_h, 0:2, 0:I_sh],
        gate_up_proj_weight.ap(
            pattern=[
                [2 * I_TP, TILE_SIZE],
                [TILE_SIZE * 2 * I_TP, n_h],
                [I_TP, 2],
                [1, I_sh],
            ],
            offset=e * H * 2 * I_TP + i_off,
        ),
        gup_queue if gup_queue is not None else queue,
    )
    _static_dma(
        res.dp_w[buf][0:TILE_SIZE, 0:n_i, 0:H],
        down_proj_weight.ap(
            pattern=[[H, TILE_SIZE], [TILE_SIZE * H, n_i], [1, H]],
            offset=e * I_TP * H + i_off * H,
        ),
        queue,
    )
    _static_dma(
        res.gup_scale[buf][0:TILE_SIZE, 0 : 2 * n_i],
        gate_up_proj_scale.ap(
            pattern=[[1, TILE_SIZE], [TILE_SIZE, n_i], [I_TP, 2]],
            offset=e * 2 * I_TP + i_off,
        ),
        queue,
    )
    nisa.memset(dst=res.block_expert[buf], value=e)


def _load_expert_down_scale(e, res, down_proj_scale, H, queue=WEIGHT_QUEUE):
    """Broadcast the per-channel down scale of expert e to the 128 partitions with one DMA."""
    _static_dma(
        res.dp_scale[0:TILE_SIZE, 0:H],
        down_proj_scale.ap(pattern=[[0, TILE_SIZE], [1, H]], offset=e * H),
        queue,
    )


def _load_token_indices(dst, token_position_to_id, block_idx, dims):
    """nkilib ``load_token_indices_dynamic_block`` (skip_token) into the given ``[128, B/128]`` tensor."""
    total_size = int(token_position_to_id.shape[0])
    reshaped = token_position_to_id.reshape((total_size // dims.B, dims.B))
    for b_tile_idx in range(dims.NUM_B_TILES):
        nisa.dma_copy(
            dst=dst[0:TILE_SIZE, b_tile_idx],
            src=reshaped.ap(
                pattern=[[1, TILE_SIZE], [1, 1]],
                offset=TILE_SIZE * b_tile_idx,
                scalar_offset=block_idx,
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.skip,
        )


def _load_hidden_states(
    hidden_states, block_hidden_states, token_indices, n_tiles, idx_bufs
):
    """nkilib ``load_hidden_states`` (skip_token) without the zero fill of the tiles.

    A skipped token keeps the row of an earlier block (finite BF16 values). The
    transposes are bit-accurate (``is_transpose``), and the skipped positions are
    never stored, so the stored rows do not change. The kernel zeroes the tiles
    one time before the first block. Tile ``t`` uses the index tensor
    ``idx_bufs[t]``, which has a fixed SBUF address.
    """
    _, H = hidden_states.shape
    for tile_idx in range(n_tiles):
        tmp_vector_index = idx_bufs[tile_idx]
        nisa.tensor_copy(dst=tmp_vector_index, src=token_indices[0:TILE_SIZE, tile_idx])
        nisa.dma_copy(
            src=hidden_states.ap(
                [[H, TILE_SIZE], [1, H]],
                offset=0,
                vector_offset=tmp_vector_index,
                indirect_dim=0,
            ),
            dst=block_hidden_states[tile_idx][0:TILE_SIZE, 0:H],
            oob_mode=nisa.oob_mode.skip,
        )


def _alloc_hidden_T(H, B, compute_dtype):
    """One ``[128, H / 128, B]`` tensor: the transposed H tile ``j`` of the block is ``[:, j, 0:B]``."""
    return nl.ndarray(
        (TILE_SIZE, div_ceil(H, TILE_SIZE), B), dtype=compute_dtype, buffer=nl.sbuf
    )


def _transpose_hidden_states(block_hidden_states, H, B, compute_dtype, dst):
    """Transpose the hidden-state tiles of a block into ``dst`` (``_alloc_hidden_T``).

    One PSUM tile holds the transposes of ``G = 1024 / B`` H tiles (``G * B`` BF16 =
    one bank), and one copy on the Scalar engine evicts it. The transposes are
    bit-accurate (``is_transpose``), so the values do not change.
    """
    n_h = div_ceil(H, TILE_SIZE)
    n_b = B // TILE_SIZE
    G = max(1, (2 * PSUM_SIZE) // B)
    kernel_assert(
        B % TILE_SIZE == 0 and G * B <= 2 * PSUM_SIZE,
        f"the transpose layout needs B ({B}) <= {2 * PSUM_SIZE}",
    )
    psum_dtype = (
        block_hidden_states[0].dtype
        if nisa.get_nc_version() >= nisa.nc_version.gen3
        else nl.float32
    )
    identity_sbuf = nl.shared_identity_matrix(TILE_SIZE, dtype=compute_dtype)
    for g0 in range(0, n_h, G):
        g_n = min(G, n_h - g0)
        tmp_res = nl.ndarray((TILE_SIZE, G * B), dtype=psum_dtype, buffer=nl.psum)
        for j in range(g_n):
            f0 = TILE_SIZE * (g0 + j)
            for b_tile_idx in range(n_b):
                off = j * B + TILE_SIZE * b_tile_idx
                nisa.nc_matmul(
                    stationary=block_hidden_states[b_tile_idx][
                        0:TILE_SIZE, f0 : f0 + TILE_SIZE
                    ],
                    moving=identity_sbuf[0:TILE_SIZE, 0:TILE_SIZE],
                    dst=tmp_res[0:TILE_SIZE, off : off + TILE_SIZE],
                    is_transpose=True,
                )
        nisa.tensor_copy(
            src=tmp_res[0:TILE_SIZE, 0 : g_n * B],
            dst=dst[0:TILE_SIZE, g0 : g0 + g_n, 0:B],
            engine=nisa.scalar_engine,
        )
    return dst


def _hT_moving(block_hidden_states_T, h_outer_idx, h_inner_idx, b_psum_idx, free_size):
    """The ``[128, free_size]`` BF16 moving tile of H tile ``(h_outer, h_inner)`` and PSUM tile ``b_psum``."""
    h_lin = h_outer_idx * (PSUM_SIZE // TILE_SIZE) + h_inner_idx
    c0 = PSUM_SIZE * b_psum_idx
    return block_hidden_states_T[0:TILE_SIZE, h_lin, c0 : c0 + free_size]


def _gate_up(block_hidden_states_T, res, buf, dims, limit=0.0):
    """nkilib per-channel gate/up projection (fused load, no PSUM cap) with the resident weights ``buf``.

    The compiler selects the engine of the FP32 per-channel scale multiply of the PSUM tiles
    (the Vector engine in the served build).
    """
    N_PSUM_TILE = div_ceil(dims.B, PSUM_SIZE)
    GUP_N_TILES = div_ceil(dims.I_TP_sharded, TILE_SIZE)
    h_inner_tripcount = PSUM_SIZE // TILE_SIZE
    free_size = min(PSUM_SIZE, dims.B)
    h_outer_tripcount = div_ceil(dims.H, PSUM_SIZE)
    linearized_h_tripcount = div_ceil(dims.H, TILE_SIZE)
    # DSv4.1 (I_TP = 2304 -> 9 tiles a core): the I tiles run in groups that fit the 8 PSUM banks
    I_GROUP = max(1, 8 // N_PSUM_TILE)

    out = []
    for _ in range(2):
        psum_lst = []
        for _ in range(N_PSUM_TILE):
            i_lst = []
            for _ in range(GUP_N_TILES):
                i_lst.append(
                    nl.ndarray((TILE_SIZE, free_size), dtype=nl.float32, buffer=nl.sbuf)
                )
            psum_lst.append(i_lst)
        out.append(psum_lst)

    for gate_or_up, i_g0 in [(g, i0) for g in range(2) for i0 in range(0, GUP_N_TILES, I_GROUP)]:
        i_tiles = list(range(i_g0, min(GUP_N_TILES, i_g0 + I_GROUP)))
        grid_psum = []
        for _ in range(N_PSUM_TILE):
            grid_row = {}
            for i_t in i_tiles:
                grid_row[i_t] = nl.ndarray((TILE_SIZE, free_size), dtype=nl.float32, buffer=nl.psum)
            grid_psum.append(grid_row)
        for i_tile_idx in i_tiles:
            i_start = TILE_SIZE * i_tile_idx
            num_i_tile = min(TILE_SIZE, dims.I_TP_sharded - TILE_SIZE * i_tile_idx)
            for h_outer_idx in range(h_outer_tripcount):
                for h_inner_idx in range(h_inner_tripcount):
                    if (
                        h_outer_idx * h_inner_tripcount + h_inner_idx
                        >= linearized_h_tripcount
                    ):
                        continue
                    for b_psum_idx in range(N_PSUM_TILE):
                        nisa.nc_matmul(
                            dst=grid_psum[b_psum_idx][i_tile_idx][
                                0:num_i_tile, 0:free_size
                            ],
                            stationary=_gup_stationary(
                                res,
                                buf,
                                h_outer_idx,
                                h_inner_idx,
                                gate_or_up,
                                i_start,
                                num_i_tile,
                            ),
                            moving=_hT_moving(
                                block_hidden_states_T,
                                h_outer_idx,
                                h_inner_idx,
                                b_psum_idx,
                                free_size,
                            ),
                        )
        for psum_tile_idx in range(N_PSUM_TILE):
            for i_tile_idx in i_tiles:
                dst = out[gate_or_up][psum_tile_idx][i_tile_idx][0:TILE_SIZE, 0:free_size]
                if limit:
                    # Hy4's SwiGLU clamp: gate <= L, |up| <= L (after the scale)
                    nisa.tensor_scalar(
                        data=grid_psum[psum_tile_idx][i_tile_idx][0:TILE_SIZE, 0:free_size],
                        op0=nl.multiply,
                        operand0=_gup_scale(res, buf, i_tile_idx, gate_or_up),
                        op1=nl.minimum,
                        operand1=float(limit),
                        dst=dst,
                        engine=nisa.unknown_engine,
                    )
                    if gate_or_up == 1:
                        nisa.tensor_scalar(data=dst, op0=nl.maximum, operand0=-float(limit), dst=dst,
                                           engine=nisa.unknown_engine)
                    continue
                nisa.tensor_scalar(
                    data=grid_psum[psum_tile_idx][i_tile_idx][0:TILE_SIZE, 0:free_size],
                    op0=nl.multiply,
                    operand0=_gup_scale(res, buf, i_tile_idx, gate_or_up),
                    dst=dst,
                    engine=nisa.unknown_engine,
                )
    return out


def _down_and_store(
    intermediate_states,
    res,
    buf,
    dims,
    expert_affinity,
    block_old,
    output,
    shard_id,
    mapping_bufs,
):
    """nkilib per-channel down projection, POST_SCALE, accumulating, then the store of this core's rows.

    The per-element arithmetic is that of ``compute_down_proj_shard_on_intermediate``
    followed by ``store_block_output_shard_over_block_size``: the matmuls over the two
    I tiles of this core in order, the FP32 scale multiply to BF16, the exchange of the
    partial tile with the other core, the BF16 add, ``new * affinity + old`` and the
    store. The exchange, the add and the update run for each 1024-column chunk as soon
    as it is ready, so they overlap the matmuls of the next chunk. One DMA stores
    ``STORE_GROUP`` chunks; it starts after the update of the last chunk of the group.
    ``block_old[b]`` is the old output tile ``b + NUM_B_TILES_SHARDED * shard_id``. The
    stores use the index tensors ``mapping_bufs[b]`` that ``_load_old_tiles`` filled for
    this block.
    """
    H = dims.H
    io_dtype = output.dtype
    block_new_lst = []
    recv_lst = []
    for _ in range(dims.NUM_B_TILES):
        block_new_lst.append(nl.ndarray((TILE_SIZE, H), dtype=io_dtype, buffer=nl.sbuf))
    for _ in range(dims.NUM_B_TILES_SHARDED):
        recv_lst.append(nl.ndarray((TILE_SIZE, H), dtype=io_dtype, buffer=nl.sbuf))
    n_b_off = dims.NUM_B_TILES_SHARDED * shard_id
    mapping_lst = []
    for b in range(dims.NUM_B_TILES_SHARDED):
        mapping_lst.append(mapping_bufs[b])

    def _store(c0, csz):
        for b in range(dims.NUM_B_TILES_SHARDED):
            nisa.dma_copy(
                dst=output.ap(
                    pattern=[[H, TILE_SIZE], [1, csz]],
                    offset=c0,
                    vector_offset=mapping_lst[b],
                    indirect_dim=0,
                ),
                src=recv_lst[b][0:TILE_SIZE, c0 : c0 + csz],
                oob_mode=nisa.oob_mode.skip,
            )

    def _tail(c0, csz):
        for b in range(dims.NUM_B_TILES_SHARDED):
            nisa.sendrecv(
                src=block_new_lst[b + dims.NUM_B_TILES_SHARDED * (1 - shard_id)][
                    0:TILE_SIZE, c0 : c0 + csz
                ],
                dst=recv_lst[b][0:TILE_SIZE, c0 : c0 + csz],
                send_to_rank=(1 - shard_id),
                recv_from_rank=(1 - shard_id),
                pipe_id=0,
            )
            nisa.tensor_tensor(
                data1=block_new_lst[b + n_b_off][0:TILE_SIZE, c0 : c0 + csz],
                data2=recv_lst[b][0:TILE_SIZE, c0 : c0 + csz],
                op=nl.add,
                dst=recv_lst[b][0:TILE_SIZE, c0 : c0 + csz],
                engine=nisa.unknown_engine,
            )
        for b in range(dims.NUM_B_TILES_SHARDED):
            nisa.scalar_tensor_tensor(
                data=recv_lst[b][0:TILE_SIZE, c0 : c0 + csz],
                op0=nl.multiply,
                operand0=expert_affinity[b + n_b_off][0:TILE_SIZE, 0],
                op1=nl.add,
                operand1=block_old[b][0:TILE_SIZE, c0 : c0 + csz],
                dst=recv_lst[b][0:TILE_SIZE, c0 : c0 + csz],
            )

    GUP_N_TILES = div_ceil(dims.I_TP_sharded, TILE_SIZE)
    H_tile_size = min(1024, H)
    h_i_upper = div_ceil(H, H_tile_size)
    group_c0 = 0
    for H_tile1024_idx in range(h_i_upper):
        c0 = H_tile_size * H_tile1024_idx
        actual_H_tile_size = min(H_tile_size, H - c0)
        num_h_tiles = div_ceil(actual_H_tile_size, PSUM_SIZE)
        down_proj_lst = []
        for _ in range(num_h_tiles):
            down_proj_h_lst = []
            for _ in range(dims.NUM_B_TILES):
                down_proj_h_lst.append(
                    nl.ndarray((TILE_SIZE, PSUM_SIZE), dtype=nl.float32, buffer=nl.psum)
                )
            down_proj_lst.append(down_proj_h_lst)
        for B_tile_idx in range(dims.NUM_B_TILES):
            for h_j in range(num_h_tiles):
                h_off = c0 + PSUM_SIZE * h_j
                num_h_elems = min(PSUM_SIZE, H - h_off)
                for i_i in range(GUP_N_TILES):
                    num_i_elems = min(TILE_SIZE, dims.I_TP_sharded - TILE_SIZE * i_i)
                    nisa.nc_matmul(
                        dst=down_proj_lst[h_j][B_tile_idx][0:TILE_SIZE, 0:num_h_elems],
                        stationary=intermediate_states[i_i][
                            0:num_i_elems,
                            TILE_SIZE * B_tile_idx : TILE_SIZE * B_tile_idx + TILE_SIZE,
                        ],
                        moving=_dp_moving(
                            res, buf, i_i, num_i_elems, h_off, num_h_elems
                        ),
                    )
                nisa.tensor_tensor(
                    dst=block_new_lst[B_tile_idx][
                        0:TILE_SIZE, h_off : h_off + num_h_elems
                    ],
                    data1=down_proj_lst[h_j][B_tile_idx][0:TILE_SIZE, 0:num_h_elems],
                    data2=res.dp_scale[0:TILE_SIZE, h_off : h_off + num_h_elems],
                    op=nl.multiply,
                )
        _tail(c0, actual_H_tile_size)
        if (H_tile1024_idx + 1) % STORE_GROUP == 0 or H_tile1024_idx == h_i_upper - 1:
            _store(group_c0, c0 + actual_H_tile_size - group_c0)
            group_c0 = c0 + actual_H_tile_size


class _HalfDims(nl.NKIObject):
    """The dimensions that ``_gate_up`` reads, for a 128-row tile."""

    B: int
    H: int
    I_TP_sharded: int


def _half_dims(dims):
    hd = _HalfDims()
    hd.B = TILE_SIZE
    hd.H = dims.H
    hd.I_TP_sharded = dims.I_TP_sharded
    return hd


def _load_old_half(
    output, token_indices, shard_id, old_tile, mapping, n_bt=1, mapping2=None
):
    """The old rows of the B tiles of a block for the output columns of this core.

    Core c owns the columns ``[c * H / 2, (c + 1) * H / 2)``. ``old_tile[:, bt * H/2 : (bt + 1) * H/2]``
    gets the rows of B tile ``bt`` (one gather, H / 2 contiguous columns for each row).
    ``mapping`` (and ``mapping2`` for B tile 1) gets the old-row and store index of the tile.
    """
    H = output.shape[-1]
    half_w = H // 2
    maps = [mapping, mapping2]
    for bt in range(n_bt):
        nisa.tensor_copy(dst=maps[bt], src=token_indices[0:TILE_SIZE, bt : bt + 1])
        nisa.dma_copy(
            dst=old_tile[0:TILE_SIZE, half_w * bt : half_w * (bt + 1)],
            src=output.ap(
                pattern=[[H, TILE_SIZE], [1, half_w]],
                offset=half_w * shard_id,
                vector_offset=maps[bt],
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.skip,
        )


def _down_and_store_half(
    intermediate_states,
    res,
    buf,
    dims,
    expert_affinity,
    old_tile,
    output,
    shard_id,
    mapping,
    n_bt=1,
    mapping2=None,
):
    """The down projection and the store of the B tiles of a block, split over the cores by columns.

    Core c owns the columns ``[c * H / 2, (c + 1) * H / 2)``: the ``HALF_CHUNK`` chunks
    ``p + c * n_own`` for p < n_own. Step p computes the chunks p and p + n_own of B tile bt,
    sends the partial of the chunk of the other core and receives the partial of its own chunk.
    The per-element arithmetic is that of ``_down_and_store``: the matmuls over the two I
    tiles of this core in order, the FP32 scale multiply to BF16, the BF16 add of the two core
    partials, ``new * affinity + old``. One store for each B tile writes H / 2 contiguous
    columns of each row.
    """
    H = dims.H
    io_dtype = output.dtype
    GUP_N_TILES = div_ceil(dims.I_TP_sharded, TILE_SIZE)
    n_sub = HALF_CHUNK // PSUM_SIZE
    n_own = H // (2 * HALF_CHUNK)
    half_w = n_own * HALF_CHUNK
    maps = [mapping, mapping2]
    upd = []
    for _ in range(n_bt):
        upd.append(nl.ndarray((TILE_SIZE, half_w), dtype=io_dtype, buffer=nl.sbuf))
    for pair, bt in [(pp, bb) for pp in range(n_own) for bb in range(n_bt)]:
        new_lst = []
        for k in range(2):
            c0 = HALF_CHUNK * (pair + k * n_own)
            new_t = nl.ndarray((TILE_SIZE, HALF_CHUNK), dtype=io_dtype, buffer=nl.sbuf)
            for h_j in range(n_sub):
                h_off = c0 + PSUM_SIZE * h_j
                ps = nl.ndarray(
                    (TILE_SIZE, PSUM_SIZE), dtype=nl.float32, buffer=nl.psum
                )
                for i_i in range(GUP_N_TILES):
                    num_i_elems = min(TILE_SIZE, dims.I_TP_sharded - TILE_SIZE * i_i)
                    nisa.nc_matmul(
                        dst=ps[0:TILE_SIZE, 0:PSUM_SIZE],
                        stationary=intermediate_states[i_i][
                            0:num_i_elems, TILE_SIZE * bt : TILE_SIZE * (bt + 1)
                        ],
                        moving=_dp_moving(res, buf, i_i, num_i_elems, h_off, PSUM_SIZE),
                    )
                nisa.tensor_tensor(
                    dst=new_t[0:TILE_SIZE, PSUM_SIZE * h_j : PSUM_SIZE * (h_j + 1)],
                    data1=ps[0:TILE_SIZE, 0:PSUM_SIZE],
                    data2=res.dp_scale[0:TILE_SIZE, h_off : h_off + PSUM_SIZE],
                    op=nl.multiply,
                )
            new_lst.append(new_t)
        r0 = HALF_CHUNK * pair
        o0 = half_w * bt + r0
        nisa.sendrecv(
            src=new_lst[1 - shard_id][0:TILE_SIZE, 0:HALF_CHUNK],
            dst=upd[bt][0:TILE_SIZE, r0 : r0 + HALF_CHUNK],
            send_to_rank=(1 - shard_id),
            recv_from_rank=(1 - shard_id),
            pipe_id=0,
        )
        nisa.tensor_tensor(
            data1=new_lst[shard_id][0:TILE_SIZE, 0:HALF_CHUNK],
            data2=upd[bt][0:TILE_SIZE, r0 : r0 + HALF_CHUNK],
            op=nl.add,
            dst=upd[bt][0:TILE_SIZE, r0 : r0 + HALF_CHUNK],
            engine=nisa.unknown_engine,
        )
        nisa.scalar_tensor_tensor(
            data=upd[bt][0:TILE_SIZE, r0 : r0 + HALF_CHUNK],
            op0=nl.multiply,
            operand0=expert_affinity[bt][0:TILE_SIZE, 0],
            op1=nl.add,
            operand1=old_tile[0:TILE_SIZE, o0 : o0 + HALF_CHUNK],
            dst=upd[bt][0:TILE_SIZE, r0 : r0 + HALF_CHUNK],
        )
        if pair == n_own - 1:
            nisa.dma_copy(
                dst=output.ap(
                    pattern=[[H, TILE_SIZE], [1, half_w]],
                    offset=half_w * shard_id,
                    vector_offset=maps[bt],
                    indirect_dim=0,
                ),
                src=upd[bt][0:TILE_SIZE, 0:half_w],
                oob_mode=nisa.oob_mode.skip,
            )


def _alloc_old_tiles(output, dims):
    """The ``NUM_B_TILES_SHARDED`` ``[128, H]`` old-row tiles of this core."""
    H = output.shape[-1]
    tiles = []
    for _ in range(dims.NUM_B_TILES_SHARDED):
        tiles.append(nl.ndarray((TILE_SIZE, H), dtype=output.dtype, buffer=nl.sbuf))
    return tiles


def _load_old_tiles(output, token_indices, dims, shard_id, old_tiles, idx_bufs):
    """nkilib ``load_old_block`` (skip_token) for the B tiles that this core updates only.

    The load fills the given tiles (``_alloc_old_tiles``) without a zero fill: the
    rows of skipped tokens keep earlier values, and these rows are never stored.
    ``idx_bufs[b]`` gets the old-row and store index of B tile ``b`` of this core.
    """
    H = output.shape[-1]
    offset = dims.NUM_B_TILES_SHARDED * shard_id
    tiles = []
    for b in range(dims.NUM_B_TILES_SHARDED):
        tile = old_tiles[b]
        mapping = idx_bufs[b]
        nisa.tensor_copy(
            dst=mapping, src=token_indices[0:TILE_SIZE, offset + b : offset + b + 1]
        )
        nisa.dma_copy(
            dst=tile[0:TILE_SIZE, 0:H],
            src=output.ap(
                pattern=[[H, TILE_SIZE], [1, H]],
                offset=0,
                vector_offset=mapping,
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.skip,
        )
        tiles.append(tile)
    return tiles


def moe_fp8_weights_outer(
    conditions,
    hidden_states,
    expert_affinities_masked,
    gate_up_proj_weight,
    down_proj_weight,
    gate_up_proj_scale,
    down_proj_scale,
    token_position_to_id,
    block_to_expert,
    block_size: int,
    limit: float = 0.0,
):
    """FP8 per-channel routed experts, weights-outer order. LNC2 (2 cores, shard on I).

    The arguments are those of ``shard_on_i_hybrid`` with the served GLM FP8
    options fixed (SiLU, POST_SCALE, skip_token, accumulating, BF16 compute).
    See the module docstring for the schedule.

    Args:
        conditions: [N] or [N+1] int32, 1 for an active block (a prefix of the blocks).
        hidden_states: [T, H] BF16.
        expert_affinities_masked: [T * E, 1] BF16.
        gate_up_proj_weight: [E, H, 2, I_TP] FP8 E4M3.
        down_proj_weight: [E, I_TP, H] FP8 E4M3.
        gate_up_proj_scale: [E, 1, 2 * I_TP] FP32 per-output-channel scales.
        down_proj_scale: [E, 1, H] FP32 per-output-channel scales.
        token_position_to_id: [N * B] int32, -1 for an empty position.
        block_to_expert: [N] int32, does not decrease.
        block_size: B, a multiple of 256.

    Returns:
        [T, H] BF16 output (the routed partial of this EP rank).

    Example:
        >>> out = moe_fp8_weights_outer_kernel[2](x, aff, gu, dn, tpti, b2e, cond, gus, dns, 256)  # doctest: +SKIP
    """
    T, H = hidden_states.shape
    B = block_size
    E, I_TP, _ = down_proj_weight.shape
    N = token_position_to_id.shape[0] // B
    shard_id = nl.program_id(axis=0)
    dims = DimensionSizes(T=T, H=H, B=B, E=E, N=N, I_TP=I_TP)
    dims.derive_all_dims()
    kernel_assert(dims.NUM_SHARDS == 2, "moe_fp8_weights_outer runs on 2 cores (LNC2)")
    kernel_assert(H % PSUM_SIZE == 0, f"H ({H}) must be a multiple of {PSUM_SIZE}")
    kernel_assert(
        dims.I_TP_sharded % TILE_SIZE == 0,
        f"I_TP ({I_TP}) must be a multiple of {2 * TILE_SIZE}",
    )
    kernel_assert(
        E <= MAX_LOCAL_EXPERTS, f"E ({E}) must be at most {MAX_LOCAL_EXPERTS}"
    )
    kernel_assert(conditions.shape[0] >= N, "conditions needs one entry for each block")
    kernel_assert(
        gate_up_proj_scale != None and down_proj_scale != None,
        "the FP8 scales are required",
    )  # noqa: E711

    cfg = Configs(
        skip_dma=SkipMode(skip_token=True, skip_weight=False),
        compute_dtype=nl.bfloat16,
        scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        weight_dtype=gate_up_proj_weight.dtype,
        io_dtype=hidden_states.dtype,
        is_tensor_update_accumulating=True,
        use_dynamic_while=True,
        linear_bias=False,
        activation_function=ActFnType.SiLU,
        is_quant=True,
        fuse_gate_and_up_load=True,
        gate_clamp_upper_limit=None,
        gate_clamp_lower_limit=None,
        up_clamp_lower_limit=None,
        up_clamp_upper_limit=None,
        quant_activation_mode=ActivationQuantMode.NONE,
        quant_is_per_tensor=False,
        is_block_quant=False,
        accumulation_dtype=hidden_states.dtype,
    )
    check_blockwise_mm_shard_I_kernel_compatibility(dims, cfg)
    memset_engine = nisa.gpsimd_engine
    mm_dtype = gate_up_proj_weight.dtype
    n_buf = 2 if E > 1 else 1

    output = nl.ndarray((T, H), dtype=hidden_states.dtype, buffer=nl.shared_hbm, name="moe_wo_output")
    # The static paths need an empty block N-1 when no expert has more than one block
    # (at most E active blocks, so N > E), and two weight sets.
    # The column split of the static paths needs H to be a multiple of 2 * HALF_CHUNK.
    use_one = (
        T <= STATIC_PATH_MAX_ROWS
        and E > 1
        and N > E
        and B == 2 * TILE_SIZE
        and H % (2 * HALF_CHUNK) == 0
    )
    use_all_half = use_one
    w_queue = STATIC_WEIGHT_QUEUE if use_one else WEIGHT_QUEUE
    gup_q = STATIC_GUP_QUEUE if use_one else None
    z_queue = STATIC_ZERO_QUEUE if use_one else "sync"
    # The static paths issue the down scale of expert e before the weights of expert e+1.
    dscale_first = use_one
    if use_all_half:
        counts, halves = _expert_block_counts(
            conditions, block_to_expert, N, E, token_position_to_id, B
        )
        # full_e = count_e - half_e: the blocks of expert e that run as 256-row blocks.
        fulls = []
        for e in range(E):
            full_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_tensor(
                dst=full_i, data1=counts[e], data2=halves[e], op=nl.subtract
            )
            fulls.append(full_i)
    else:
        counts = _expert_block_counts(conditions, block_to_expert, N, E)
        fulls = counts
    # The end of the grouped blocks of each expert (the count rounded down to a multiple of BLOCKS_PER_ITER).
    group_ends = _group_ends(counts, BLOCKS_PER_ITER)
    res = _alloc_resident(H, dims.I_TP_sharded, mm_dtype, n_buf)
    half_dims = _half_dims(dims)
    inps_w = (
        gate_up_proj_weight,
        down_proj_weight,
        gate_up_proj_scale,
        down_proj_scale,
    )

    # Runtime path choice: half_i = 1 if no active block has more than 128 rows (the
    # all-128 path, one static pass); else the tile path. Both cores compute the flags from
    # the same inputs with the same instructions, so they take the same path.
    if use_one:
        start_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=start_f, value=0.0)
        # blk_e: the block of expert e on the all-128 path (block N-1, an empty block, if
        # the expert has no rows). That path has at most E active blocks, and N > E, so
        # block N-1 is empty.
        blk = []
        for e in range(E):
            cnt_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=cnt_f, src=counts[e])
            valid_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=valid_f, data=cnt_f, op0=nl.greater, operand0=0.5)
            b_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=b_f, data=start_f, op0=nl.add, operand0=-float(N - 1)
            )
            nisa.tensor_tensor(dst=b_f, data1=b_f, data2=valid_f, op=nl.multiply)
            nisa.tensor_scalar(dst=b_f, data=b_f, op0=nl.add, operand0=float(N - 1))
            b_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=b_i, src=b_f)
            blk.append(b_i)
            nisa.tensor_tensor(dst=start_f, data1=start_f, data2=cnt_f, op=nl.add)
        # half_i = 1 if no expert has a block of more than 128 rows (sum of full_e = 0).
        fsum_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=fsum_f, value=0.0)
        for e in range(E):
            ff = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ff, src=fulls[e])
            nisa.tensor_tensor(dst=fsum_f, data1=fsum_f, data2=ff, op=nl.add)
        half_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=half_f, data=fsum_f, op0=nl.less, operand0=0.5)
        half_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=half_i, src=half_f)
        blk_last = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(dst=blk_last, value=N - 1)

    block_idx = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)
    if use_one:
        # The first block: blk_0 on the all-128 path, block 0 (tile 0) on the tile path.
        nisa.tensor_tensor(dst=block_idx, data1=blk[0], data2=half_i, op=nl.multiply)
    else:
        nisa.memset(block_idx, value=0)
    # Loop-carried block state: the token indices and the hidden states of the next block.
    tok_next = nl.ndarray(
        (TILE_SIZE, dims.NUM_B_TILES), dtype=token_position_to_id.dtype, buffer=nl.sbuf
    )
    hidden_buf = create_block_hidden_states(H, dims.NUM_B_TILES, cfg.compute_dtype)
    next_idx = nl.ndarray((1, 1), buffer=nl.sbuf, dtype=nl.int32)
    # Loop-carried transposes of the next block.
    hidden_T = _alloc_hidden_T(H, B, cfg.compute_dtype)
    # The token-index tensors of a block, one SBUF address each.
    tok_fixed = nl.ndarray(
        (TILE_SIZE, dims.NUM_B_TILES), dtype=token_position_to_id.dtype, buffer=nl.sbuf
    )
    gather_idx = []
    for _ in range(dims.NUM_B_TILES):
        gather_idx.append(
            nl.ndarray((TILE_SIZE, 1), dtype=token_position_to_id.dtype, buffer=nl.sbuf)
        )
    cur_idx = []
    for _ in range(dims.NUM_B_TILES_SHARDED):
        cur_idx.append(
            nl.ndarray((TILE_SIZE, 1), dtype=token_position_to_id.dtype, buffer=nl.sbuf)
        )
    # The index tensor of B tile 1 for the column-split store of a 256-row block.
    idx_bt1 = nl.ndarray(
        (TILE_SIZE, 1), dtype=token_position_to_id.dtype, buffer=nl.sbuf
    )
    # Loop-carried old-row tiles. The zero fills of the block buffers run one time.
    old_tiles = _alloc_old_tiles(output, dims)
    for tile in old_tiles:
        nisa.memset(value=0, dst=tile, engine=memset_engine)
    for tile in hidden_buf:
        nisa.memset(dst=tile, value=0, engine=memset_engine)

    def _fetch_block(tok, idx):
        _load_token_indices(tok, token_position_to_id, idx, dims)
        _load_hidden_states(
            hidden_states, hidden_buf, tok, dims.NUM_B_TILES, gather_idx
        )

    # Everything that the first block needs is issued before the zero fill in program
    # order (so no tensor of it reuses the SBUF of the zero tile, which would wait for
    # the zero fill), and on other queues than the Sync queue. The Sync queue then holds
    # only the zero fill, which reads no input, so it can start at the kernel entry.
    # Nothing here reads the output.
    _load_expert_weights(0, 0, res, inps_w, dims, shard_id, w_queue, gup_q)
    if dscale_first:
        _load_expert_down_scale(0, res, down_proj_scale, H, w_queue)
    if E > 1:
        _load_expert_weights(1, 1, res, inps_w, dims, shard_id, w_queue, gup_q)
    if not dscale_first:
        _load_expert_down_scale(0, res, down_proj_scale, H, w_queue)
    _fetch_block(tok_next, block_idx)
    _transpose_hidden_states(hidden_buf, H, B, cfg.compute_dtype, hidden_T)
    _zero_output_half(output, shard_id, z_queue)
    nisa.core_barrier(output, (0, 1))

    def _block_work(buf, next_src, step=None, cols=False, early_t=False):
        """The work of the block at ``block_idx``; the gather of block ``next_src``; then ``block_idx`` + 1.

        If ``step`` (a ``[1, 1]`` int32 tensor, 0 or 1) is given, the next block is
        ``block_idx + step`` and ``block_idx`` moves by ``step``. A step of 0 also masks
        the token indices of this block to -1: the block then reads and writes no
        output row, and the next unit runs the same block again.
        """
        tok_cur = tok_fixed
        nisa.tensor_copy(dst=tok_cur, src=tok_next)
        if step is not None:
            step_b = nl.ndarray((TILE_SIZE, 1), dtype=nl.int32, buffer=nl.sbuf)
            stream_shuffle_broadcast(step, step_b)
            step_f = nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=step_f, src=step_b)
            nisa.tensor_scalar(
                dst=tok_cur,
                data=tok_cur,
                op0=nl.add,
                operand0=1,
                op1=nl.multiply,
                operand1=step_f,
            )
            nisa.tensor_scalar(dst=tok_cur, data=tok_cur, op0=nl.add, operand0=-1)
        expert_affinity = calculate_expert_affinities(
            expert_affinities_masked,
            tok_cur,
            res.block_expert[buf],
            E,
            dims.NUM_B_TILES,
            cfg.compute_dtype,
            cfg.skip_dma,
            cast_to_f32=False,
        )
        if cols:
            # Column split: this core updates its column chunks of all rows of the block.
            _load_old_half(
                output,
                tok_cur,
                shard_id,
                old_tiles[0],
                cur_idx[0],
                dims.NUM_B_TILES,
                idx_bt1,
            )
        else:
            block_old = _load_old_tiles(
                output, tok_cur, dims, shard_id, old_tiles, cur_idx
            )
        if step is not None:
            nisa.tensor_tensor(dst=next_idx, data1=block_idx, data2=step, op=nl.add)
        elif next_src is None:
            nisa.tensor_scalar(dst=next_idx, data=block_idx, op0=nl.add, operand0=1)
        else:
            nisa.tensor_copy(dst=next_idx, src=next_src)
        _fetch_block(tok_next, next_idx)
        gate_and_up = _gate_up(hidden_T, res, buf, dims, limit)
        if early_t:
            # The transposes of the next block fill the Tensor engine while the activation of
            # this block runs (hidden_T is free after the gate/up matmuls).
            _transpose_hidden_states(hidden_buf, H, B, cfg.compute_dtype, hidden_T)
        intermediate_states = compute_intermediate_states(
            gate_and_up_proj_states=gate_and_up,
            B=B,
            I_TP=dims.I_TP_sharded,
            dtype=cfg.compute_dtype,
            activation_function=cfg.activation_function,
            expert_affinity_T_broadcasted=None,
            gup_scale=None,
            expert_affinity_multiply_on_I=False,
            skip_gate_proj=False,
        )
        if cols:
            _down_and_store_half(
                intermediate_states,
                res,
                buf,
                dims,
                expert_affinity,
                old_tiles[0],
                output,
                shard_id,
                cur_idx[0],
                dims.NUM_B_TILES,
                idx_bt1,
            )
        else:
            _down_and_store(
                intermediate_states,
                res,
                buf,
                dims,
                expert_affinity,
                block_old,
                output,
                shard_id,
                cur_idx,
            )
        if not early_t:
            # The next block (gathered above): GpSimd and the DMAs finish this block meanwhile.
            _transpose_hidden_states(hidden_buf, H, B, cfg.compute_dtype, hidden_T)
        if step is not None:
            nisa.tensor_tensor(dst=block_idx, data1=block_idx, data2=step, op=nl.add)
        else:
            nisa.tensor_scalar(dst=block_idx, data=block_idx, op0=nl.add, operand0=1)

    def _expert_loads(e):
        if e > 0:
            if dscale_first:
                # The blocks of expert e need the down scale before the weights of e+1.
                _load_expert_down_scale(e, res, down_proj_scale, H, w_queue)
            if e + 1 < E:
                # Set (e+1) % 2 was last read by the blocks of expert e-1, which are done.
                _load_expert_weights(
                    e + 1, (e + 1) % 2, res, inps_w, dims, shard_id, w_queue, gup_q
                )
            if not dscale_first:
                _load_expert_down_scale(e, res, down_proj_scale, H, w_queue)

    def _general_path():
        for e in range(E):
            buf = e % n_buf
            _expert_loads(e)
            n_blocks = nisa.register_alloc()
            nisa.register_load(n_blocks, counts[e])

            def _block_body(i):
                _block_work(buf, None)

            def _group_body(i):
                # BLOCKS_PER_ITER blocks in one iteration: one loop-end drain for these blocks.
                for _ in range(BLOCKS_PER_ITER):
                    _block_work(buf, None)

            group_end = nisa.register_alloc()
            nisa.register_load(group_end, group_ends[e])
            nl.fori_loop(0, group_end, _group_body, step=BLOCKS_PER_ITER)
            nl.fori_loop(group_end, n_blocks, _block_body)
            # The next expert reads old rows that both cores wrote in the blocks of this expert.
            nisa.core_barrier(output, (0, 1))

    def _fetch_half(tok, idx):
        total_size = int(token_position_to_id.shape[0])
        reshaped = token_position_to_id.reshape((total_size // B, B))
        nisa.dma_copy(
            dst=tok[0:TILE_SIZE, 0],
            src=reshaped.ap(
                pattern=[[1, TILE_SIZE], [1, 1]],
                offset=0,
                scalar_offset=idx,
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.skip,
        )
        _load_hidden_states(hidden_states, hidden_buf, tok, 1, gather_idx)

    def _half_one(buf, next_src):
        """A block of at most 128 rows (B tile 0): the 128-row tile work, then the gather of block ``next_src``."""
        tok_cur = tok_fixed
        nisa.tensor_copy(dst=tok_cur[0:TILE_SIZE, 0:1], src=tok_next[0:TILE_SIZE, 0:1])
        expert_affinity = calculate_expert_affinities(
            expert_affinities_masked,
            tok_cur,
            res.block_expert[buf],
            E,
            1,
            cfg.compute_dtype,
            cfg.skip_dma,
            cast_to_f32=False,
        )
        _load_old_half(output, tok_cur, shard_id, old_tiles[0], cur_idx[0])
        nisa.tensor_copy(dst=next_idx, src=next_src)
        _fetch_half(tok_next, next_idx)
        gate_and_up = _gate_up(hidden_T, res, buf, half_dims, limit)
        intermediate_states = compute_intermediate_states(
            gate_and_up_proj_states=gate_and_up,
            B=TILE_SIZE,
            I_TP=dims.I_TP_sharded,
            dtype=cfg.compute_dtype,
            activation_function=cfg.activation_function,
            expert_affinity_T_broadcasted=None,
            gup_scale=None,
            expert_affinity_multiply_on_I=False,
            skip_gate_proj=False,
        )
        _down_and_store_half(
            intermediate_states,
            res,
            buf,
            dims,
            expert_affinity,
            old_tiles[0],
            output,
            shard_id,
            cur_idx[0],
        )
        _transpose_hidden_states(hidden_buf, H, TILE_SIZE, cfg.compute_dtype, hidden_T)

    if use_all_half:

        def _all_half_body(i):
            for e in range(E):
                _expert_loads(e)
                _half_one(e % n_buf, blk[e + 1] if e + 1 < E else blk_last)

        half_reg = nisa.register_alloc()
        nisa.register_load(half_reg, half_i)
        nl.fori_loop(0, half_reg, _all_half_body)

    if use_one:
        # Tile path: some active block has more than 128 rows. Each expert runs its first
        # 128-row tile in the static pass (masked if the expert has no rows), then a dynamic
        # loop over its other 128-row tiles. Tile t holds the positions 128 t ... 128 t + 127
        # of the token map, so block b holds the tiles 2 b and 2 b + 1, and the tiles of an
        # expert are contiguous. The rows and their expert order are those of the general path.
        tile_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        tile_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)

        def _fetch_tile(tok, idx):
            total_size = int(token_position_to_id.shape[0])
            reshaped = token_position_to_id.reshape(
                (total_size // TILE_SIZE, TILE_SIZE)
            )
            nisa.dma_copy(
                dst=tok[0:TILE_SIZE, 0],
                src=reshaped.ap(
                    pattern=[[1, TILE_SIZE], [1, 1]],
                    offset=0,
                    scalar_offset=idx,
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.skip,
            )
            _load_hidden_states(hidden_states, hidden_buf, tok, 1, gather_idx)

        def _tile_step(buf, end_f, fnext_f, step=None):
            """The 128-row tile at ``tile_f``; then the gather of the next tile of this
            expert, or of the first tile of the next expert (``fnext_f``) after the last one.
            With ``step`` = 0 the tile is masked and the next tile is the same tile."""
            tok_cur = tok_fixed
            nisa.tensor_copy(
                dst=tok_cur[0:TILE_SIZE, 0:1], src=tok_next[0:TILE_SIZE, 0:1]
            )
            if step is not None:
                step_b = nl.ndarray((TILE_SIZE, 1), dtype=nl.int32, buffer=nl.sbuf)
                stream_shuffle_broadcast(step, step_b)
                step_bf = nl.ndarray((TILE_SIZE, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=step_bf, src=step_b)
                nisa.tensor_scalar(
                    dst=tok_cur[0:TILE_SIZE, 0:1],
                    data=tok_cur[0:TILE_SIZE, 0:1],
                    op0=nl.add,
                    operand0=1,
                    op1=nl.multiply,
                    operand1=step_bf,
                )
                nisa.tensor_scalar(
                    dst=tok_cur[0:TILE_SIZE, 0:1],
                    data=tok_cur[0:TILE_SIZE, 0:1],
                    op0=nl.add,
                    operand0=-1,
                )
            expert_affinity = calculate_expert_affinities(
                expert_affinities_masked,
                tok_cur,
                res.block_expert[buf],
                E,
                1,
                cfg.compute_dtype,
                cfg.skip_dma,
                cast_to_f32=False,
            )
            _load_old_half(output, tok_cur, shard_id, old_tiles[0], cur_idx[0])
            # next = t + 1, or fnext if t + 1 >= end (the last tile of the expert).
            nx_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=nx_f, data=tile_f, op0=nl.add, operand0=1.0)
            ge_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=ge_f, data1=nx_f, data2=end_f, op=nl.greater_equal)
            d_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=d_f, data1=fnext_f, data2=nx_f, op=nl.subtract)
            nisa.tensor_tensor(dst=d_f, data1=d_f, data2=ge_f, op=nl.multiply)
            nisa.tensor_tensor(dst=tile_f, data1=nx_f, data2=d_f, op=nl.add)
            nisa.tensor_copy(dst=tile_i, src=tile_f)
            _fetch_tile(tok_next, tile_i)
            gate_and_up = _gate_up(hidden_T, res, buf, half_dims, limit)
            intermediate_states = compute_intermediate_states(
                gate_and_up_proj_states=gate_and_up,
                B=TILE_SIZE,
                I_TP=dims.I_TP_sharded,
                dtype=cfg.compute_dtype,
                activation_function=cfg.activation_function,
                expert_affinity_T_broadcasted=None,
                gup_scale=None,
                expert_affinity_multiply_on_I=False,
                skip_gate_proj=False,
            )
            _down_and_store_half(
                intermediate_states,
                res,
                buf,
                dims,
                expert_affinity,
                old_tiles[0],
                output,
                shard_id,
                cur_idx[0],
            )
            _transpose_hidden_states(
                hidden_buf, H, TILE_SIZE, cfg.compute_dtype, hidden_T
            )

        def _tile_body(i):
            nisa.memset(dst=tile_f, value=0.0)
            start = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=start, value=0.0)
            for e in range(E):
                buf = e % n_buf
                _expert_loads(e)
                cnt = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=cnt, src=counts[e])
                hlf = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=hlf, src=halves[e])
                # tiles = 2 count - half; end = 2 start + tiles; fnext = 2 (start + count).
                tiles = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=tiles, data=cnt, op0=nl.multiply, operand0=2.0)
                nisa.tensor_tensor(dst=tiles, data1=tiles, data2=hlf, op=nl.subtract)
                end_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=end_f, data=start, op0=nl.multiply, operand0=2.0)
                nisa.tensor_tensor(dst=end_f, data1=end_f, data2=tiles, op=nl.add)
                nisa.tensor_tensor(dst=start, data1=start, data2=cnt, op=nl.add)
                fnext_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(
                    dst=fnext_f, data=start, op0=nl.multiply, operand0=2.0
                )
                step_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_scalar(
                    dst=step_i, data=counts[e], op0=nl.minimum, operand0=1
                )
                stp_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=stp_f, src=step_i)
                extra_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(
                    dst=extra_f, data1=tiles, data2=stp_f, op=nl.subtract
                )
                extra_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=extra_i, src=extra_f)
                _tile_step(buf, end_f, fnext_f, step_i)
                n_extra = nisa.register_alloc()
                nisa.register_load(n_extra, extra_i)

                def _extra_body(j):
                    _tile_step(buf, end_f, fnext_f)

                nl.fori_loop(0, n_extra, _extra_body)

        tile_path_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        hb = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hb, src=half_i)
        nisa.tensor_scalar(
            dst=tile_path_f,
            data=hb,
            op0=nl.multiply,
            operand0=-1.0,
            op1=nl.add,
            operand1=1.0,
        )
        tile_path_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tile_path_i, src=tile_path_f)
        tile_reg = nisa.register_alloc()
        nisa.register_load(tile_reg, tile_path_i)
        nl.fori_loop(0, tile_reg, _tile_body)
    else:
        _general_path()
    return output


@nki.jit(mode="trace")
def moe_fp8_weights_outer_kernel(
    hidden_states,
    expert_affinities_masked,
    gate_up_proj_weight,
    down_proj_weight,
    token_position_to_id,
    block_to_expert,
    conditions,
    gate_up_proj_scale,
    down_proj_scale,
    block_size: int,
    limit: float = 0.0,
):
    """``moe_fp8_weights_outer`` for ``wrap_nki`` (torch tracing).

    Example:
        >>> out = wrap_nki(moe_fp8_weights_outer_kernel)[2](  # doctest: +SKIP
        ...     hidden_states=x, expert_affinities_masked=aff, gate_up_proj_weight=gu,
        ...     down_proj_weight=dn, token_position_to_id=tpti, block_to_expert=b2e,
        ...     conditions=cond, gate_up_proj_scale=gus, down_proj_scale=dns, block_size=256,
        ... )
    """
    return moe_fp8_weights_outer(
        conditions=conditions,
        hidden_states=hidden_states,
        expert_affinities_masked=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight,
        down_proj_weight=down_proj_weight,
        gate_up_proj_scale=gate_up_proj_scale,
        down_proj_scale=down_proj_scale,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        block_size=block_size,
        limit=limit,
    )


__all__ = ["MAX_LOCAL_EXPERTS", "moe_fp8_weights_outer", "moe_fp8_weights_outer_kernel"]
