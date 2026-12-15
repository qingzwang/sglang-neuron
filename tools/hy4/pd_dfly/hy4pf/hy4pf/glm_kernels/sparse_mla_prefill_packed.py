# SPDX-License-Identifier: Apache-2.0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sparse absorbed-MLA prefill attention on the packed FP8 context (Trn2, LNC2).

This is the kernel of ``sparse_mla_prefill.py`` for the FP8-only prefill KV
cache (``neuron_config.glm52_prefill_fp8_kv``). The context rows are the packed
640-byte decode rows of ``gk_kv_pack`` (the byte map of ``kv_row_layout``), as
``[Kpad, 320]`` bf16 words:

    words [0, 64)     k_pe / kv_scale, BF16
    words [64, 320)   latent / kv_scale, E4M3 bytes in the permuted order of
                      ``kv_row_layout.latent_byte_offset``

The kernel gives the result of ``sparse_mla_prefill`` on the dequantized rows
(``gk_kv_pack.unpack_rows``). It reads the packed rows with the read path of
the decode kernel (``mla_decode_attention.py``). It has no dequantization pass:

* The gather of a query moves 2048 rows of 640 bytes (1152 bytes before).
* The key transposes move bf16 WORDS: one RoPE tile of 64 words and two latent
  tiles of 128 words for each key tile (five tiles of 576 BF16 values before).
  The latent words are arbitrary bit patterns, for example BF16 subnormal
  patterns, so their PSUM evictions run on the Vector Engine. The PE
  transpose is bit-accurate on NeuronCore-v3 (Trn2).
* The latent QK matmuls read an E4M3 view of the transposed words with a step
  of 2. Partition ``p`` of chunk ``ci = 2 j + b`` then holds latent dim
  ``128 ci + p``, so the query layout does not change.
* The scores are in units of ``1 / kv_scale``. The softmax scale is
  ``softmax_scale * kv_scale``. ``kv_scale`` is a power of two, so the scores
  and the softmax are bit for bit those of the dequantized rows.
* The PV matmuls read the E4M3 latent bytes of the gathered rows directly. The
  PSUM columns are in byte order. Four strided evictions put them back in
  latent order and multiply by ``kv_scale``.

The schedule, the PE column bands and the context layout are those of
``sparse_mla_prefill.py``. See the docstring of that module.

Each ``@nki.jit`` entry has its own NKI cache key. The key does not include
the kernel source, so use a new compile-cache directory after a change of
this file.
"""

import math

import nki
import nki.isa as nisa
import nki.language as nl
import torch
from torch_neuronx.nki_hop import wrap_nki

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast
from hy4pf.glm_kernels._compat import can_run_kernel

_P = 128
_LNC = 2
_HEADS = 64
_LAT = 512
_ROPE = 64
# A packed row: 640 bytes, 320 bf16 words (gk_kv_pack, kv_row_layout).
_ROW_B = 640
_ROPE_B = 2 * _ROPE
_ROW_W = _ROW_B // 2
_K = 2048
_KT = 128
_NKT = _K // _KT
_ST = 512
_NST = _K // _ST
_NLB = _LAT // _P
_MASK = -1.0e30
_MAX_FLOOR = -1.0e20
_SUM_FLOOR = 1.0e-30
# The word tiles of the key transposes: (first word, words, on Scalar). The
# RoPE words are real BF16 values, so the Scalar Engine evicts them. The latent
# words are E4M3 byte pairs. The Vector Engine evicts them bit for bit.
_KEY_TILES = ((0, _ROPE, True), (_ROPE, _P, False), (_ROPE + _P, _P, False))
#: The E4M3 format of the latent bytes on Trn2 (legacy E4M3, max 240).
_FP8 = nl.float8_e4m3
#: The head counts of one kernel call. A PE column band holds the heads of one query.
HEAD_COUNTS = (32, 64)
# Queries in one group (one PE column band each).
_GROUP = 2
# The gathers of the selected rows run this many queries ahead.
_LOOKAHEAD = 2
# Gather buffers: the lookahead and the queries of two groups in flight.
_NBUF = _LOOKAHEAD + 2 * _GROUP


def _log2(value: int) -> int:
    shift = 0
    while (1 << shift) < value:
        shift += 1
    return shift


def _is_power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def _is_power_of_two_scale(value: float) -> bool:
    """Return True if ``value`` is ``2 ** n`` for an integer ``n``."""
    if not value > 0.0:
        return False
    mantissa, _ = math.frexp(float(value))
    return mantissa == 0.5


def _tp_shard_fields(
    cp: int, block: int, shards: int, pieces: int, per_piece: int
) -> tuple:
    """Return the bit fields ``(source_low, width, row_low)`` of the context row map.

    The row of logical position ``x`` is the sum, over the fields, of the
    ``width`` bits of ``x`` from bit ``source_low``, put at bit ``row_low``.
    A field of width 0 is not in the result.

    Example:
        >>> _tp_shard_fields(32, 32, 4, 2, 512)
        ((0, 3, 0), (10, 9, 3), (5, 5, 12), (3, 2, 17), (19, 1, 19))
    """
    lb = _log2(block)
    lt = _log2(shards)
    lc = _log2(cp)
    lp = _log2(pieces)
    lj = _log2(per_piece)
    ls = lb - lt
    fields = (
        (0, ls, 0),  # row inside the sub-block
        (lb + lc, lj, ls),  # block of the piece
        (lb, lc, ls + lj),  # CP rank
        (ls, lt, ls + lj + lc),  # TP rank (sub-block)
        (lb + lc + lj, lp, ls + lj + lc + lt),  # piece
    )
    return tuple(f for f in fields if f[1] > 0)


def _sparse_mla_prefill_body(
    combined_context,
    selected_positions,
    q_absorbed,
    q_rope,
    query_positions,
    query_valid,
    valid_context_size,
    query_lower,
    softmax_scale,
    kv_scale,
    context_cp,
    context_block,
    context_tp_shard,
    context_pieces,
):
    """The kernel body of :func:`sparse_mla_prefill_packed`. See the module docstring."""
    query_count = q_absorbed.shape[0]
    ht = q_absorbed.shape[1]
    kpad = combined_context.shape[0]
    kernel_assert(
        nl.num_programs(axes=0) == _LNC, "sparse_mla_prefill requires an LNC2 launch"
    )
    kernel_assert(query_count % _LNC == 0, "query count must divide evenly across LNC2")
    kernel_assert(
        combined_context.shape[1] == _ROW_W,
        "combined_context rows must be 320 bf16 words (640 packed bytes)",
    )
    kernel_assert(
        combined_context.dtype == nl.bfloat16,
        "combined_context must be bfloat16 words",
    )
    kernel_assert(
        selected_positions.shape == (query_count, _K),
        "selected_positions must be [Qcp, 2048]",
    )
    kernel_assert(
        selected_positions.dtype == nl.int32, "selected_positions must be int32"
    )
    kernel_assert(ht == 32 or ht == 64, "PE column bands need Ht = 32 or Ht = 64")
    kernel_assert(
        q_absorbed.shape == (query_count, ht, _LAT), "q_absorbed must be [Qcp, Ht, 512]"
    )
    kernel_assert(
        q_rope.shape == (query_count, ht, _ROPE), "q_rope must be [Qcp, Ht, 64]"
    )
    kernel_assert(
        query_positions.shape == (query_count,), "query_positions must be [Qcp]"
    )
    kernel_assert(query_valid.shape == (query_count,), "query_valid must be [Qcp]")
    kernel_assert(valid_context_size.shape == (1,), "valid_context_size must be [1]")
    kernel_assert(
        query_lower.shape == (query_count,), "query_lower must be [query_count]"
    )
    kernel_assert(softmax_scale > 0.0, "softmax_scale must be positive")
    kernel_assert(_is_power_of_two_scale(kv_scale), "kv_scale must be a power of two")
    # The scores are in units of 1 / kv_scale (see the module docstring).
    score_scale = softmax_scale * kv_scale
    kernel_assert(
        kpad > 0 and kpad < (1 << 24),
        "Kpad must be in (0, 2**24) for exact FP32 offsets",
    )

    # A band holds the Ht stationary columns of one query and nothing else, so
    # the slot of a query is Ht columns wide.
    slot = ht
    g_size = _GROUP
    qpp = query_count // _LNC
    kernel_assert(
        qpp % g_size == 0, "queries per program must divide by the group size"
    )
    pb_size = qpp if qpp < _P else _P
    kernel_assert(
        qpp % pb_size == 0, "queries per program must divide by the position block"
    )
    n_pb = qpp // pb_size
    n_groups = qpp // g_size
    n_gl = pb_size // g_size
    rows = g_size * ht
    sm_rows = g_size * slot
    n_buf = _NBUF
    kernel_assert(
        context_cp >= 1 and (1 << _log2(context_cp)) == context_cp,
        "context_cp must be a power of two",
    )
    kernel_assert(
        context_block > 0 and (1 << _log2(context_block)) == context_block,
        "context_block must be a power of two",
    )
    kernel_assert(
        context_tp_shard >= 1
        and (1 << _log2(context_tp_shard)) == context_tp_shard
        and context_tp_shard <= context_block,
        "context_tp_shard must be a power of two that is not above context_block",
    )
    kernel_assert(
        context_pieces >= 1 and (1 << _log2(context_pieces)) == context_pieces,
        "context_pieces must be a power of two",
    )
    kernel_assert(
        kpad % (context_cp * context_block * context_pieces) == 0,
        "Kpad must divide by context_cp * context_block * context_pieces",
    )
    per_piece = kpad // (context_cp * context_block * context_pieces)
    kernel_assert(
        (1 << _log2(per_piece)) == per_piece, "blocks per piece must be a power of two"
    )
    shard_fields = _tp_shard_fields(
        context_cp, context_block, context_tp_shard, context_pieces, per_piece
    )

    pid = nl.program_id(0)
    q_base = pid * qpp

    output = nl.ndarray(
        (query_count, ht, _LAT), dtype=nl.bfloat16, buffer=nl.shared_hbm
    )

    # ------------------------------------------------------------------ constants
    vcs_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=vcs_i, src=valid_context_size.reshape((1, 1)))
    vcs_ib = nl.ndarray((_P, 1), dtype=nl.int32, buffer=nl.sbuf)
    stream_shuffle_broadcast(vcs_i, vcs_ib)
    vcs_f = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=vcs_f, src=vcs_ib)

    # The group selector gsel[p, gl, c] is 1 when p == gl * G + c // slot and
    # c % slot < Ht. One matmul then adds the bias row of each query of a group
    # to its Ht score rows.
    gsel = nl.ndarray((_P, n_gl, sm_rows), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=gsel, value=0.0)
    gsel_iota = nl.ndarray((_P, n_gl, g_size, ht), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(
        dst=gsel_iota,
        pattern=[[-g_size, n_gl], [-1, g_size], [0, ht]],
        offset=0,
        channel_multiplier=1,
    )
    nisa.tensor_scalar(
        dst=gsel.reshape_dim(2, (g_size, slot))[0:_P, 0:n_gl, 0:g_size, 0:ht],
        data=gsel_iota,
        op0=nl.equal,
        operand0=0.0,
    )

    # QK stationaries, two sets by group parity, zero padded, one for each
    # query of a group. Query j owns the columns [j * slot, j * slot + Ht).
    # The other columns stay zero, so the G queries of a group accumulate into
    # one score tile without a change in value.
    qpad = []
    rpad = []
    for _par in range(2):
        qrow = []
        rrow = []
        for _j in range(g_size):
            tq = nl.ndarray((_P, _NLB, sm_rows), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.memset(dst=tq, value=0.0)
            tr = nl.ndarray((_ROPE, sm_rows), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.memset(dst=tr, value=0.0)
            qrow.append(tq)
            rrow.append(tr)
        qpad.append(qrow)
        rpad.append(rrow)

    # ------------------------------------------------------------------ positions
    # For each block of pb_size queries:
    #   bias[q, k]         BF16 0 (valid) or -1e30 (invalid); column k = selected index k
    #   index[a, q, b]     UINT32 gather rows, arranged so that gathered[p, t] holds key 128 t + p
    bias_blocks = []
    index_blocks = []
    for pb in range(n_pb):
        q0 = q_base + pb * pb_size
        sel_i = nl.ndarray((pb_size, _K), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=sel_i,
            src=selected_positions.ap(pattern=[[_K, pb_size], [1, _K]], offset=q0 * _K),
        )
        qpos_i = nl.ndarray((pb_size, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=qpos_i,
            src=query_positions.ap(pattern=[[1, pb_size], [1, 1]], offset=q0),
        )
        qv_i = nl.ndarray((pb_size, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=qv_i, src=query_valid.ap(pattern=[[1, pb_size], [1, 1]], offset=q0)
        )
        qlow_i = nl.ndarray((pb_size, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=qlow_i, src=query_lower.ap(pattern=[[1, pb_size], [1, 1]], offset=q0)
        )
        qlow_f = nl.ndarray((pb_size, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qlow_f, src=qlow_i)

        # lim = min(qpos + 1, Kpad, valid_context_size) * (query_valid == 1)
        lim = nl.ndarray((pb_size, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=lim,
            data=qpos_i,
            op0=nl.add,
            operand0=1.0,
            op1=nl.minimum,
            operand1=float(kpad),
        )
        nisa.tensor_tensor(
            dst=lim, data1=lim, data2=vcs_f[0:pb_size, 0:1], op=nl.minimum
        )
        qv_f = nl.ndarray((pb_size, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=qv_f, data=qv_i, op0=nl.equal, operand0=1.0)
        nisa.tensor_tensor(dst=lim, data1=lim, data2=qv_f, op=nl.multiply)

        # valid = (sel >= query_lower) * (sel < lim). query_lower >= 0, so this
        # also masks the -1 positions.
        ge0 = nl.ndarray((pb_size, _K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ge0, data=sel_i, op0=nl.greater_equal, operand0=qlow_f)
        valid = nl.ndarray((pb_size, _K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=valid,
            data=sel_i,
            op0=nl.less,
            operand0=lim,
            op1=nl.multiply,
            operand1=ge0,
        )

        bias = nl.ndarray((pb_size, _K), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=bias,
            data=valid,
            op0=nl.add,
            operand0=-1.0,
            op1=nl.multiply,
            operand1=-_MASK,
        )
        bias_blocks.append(bias)

        # Gather rows: the row of a logical position is the sum of its bit fields.
        row_i = nl.ndarray((pb_size, _K), dtype=nl.int32, buffer=nl.sbuf)
        part_i = nl.ndarray((pb_size, _K), dtype=nl.int32, buffer=nl.sbuf)
        for f, (src_lo, width, dst_lo) in enumerate(shard_fields):
            dst = row_i if f == 0 else part_i
            mask = (1 << width) - 1
            if dst_lo <= src_lo:
                nisa.tensor_scalar(
                    dst=dst,
                    data=sel_i,
                    op0=nl.right_shift,
                    operand0=src_lo - dst_lo,
                    op1=nl.bitwise_and,
                    operand1=mask << dst_lo,
                )
            else:
                nisa.tensor_scalar(
                    dst=dst,
                    data=sel_i,
                    op0=nl.bitwise_and,
                    operand0=mask << src_lo,
                    op1=nl.left_shift,
                    operand1=dst_lo - src_lo,
                )
            if f > 0:
                nisa.tensor_tensor(dst=row_i, data1=row_i, data2=part_i, op=nl.add)
        row_f = nl.ndarray((pb_size, _K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=row_f, src=row_i)
        # safe = valid ? row : Kpad. Kpad is out of bounds, so the DMA skips it.
        safe = nl.ndarray((pb_size, _K), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=safe,
            data=row_f,
            op0=nl.subtract,
            operand0=float(kpad),
            op1=nl.multiply,
            operand1=valid,
        )
        nisa.tensor_scalar(dst=safe, data=safe, op0=nl.add, operand0=float(kpad))

        # The batched gather reads its [128, 16] offsets column-major and writes
        # rows in order, so gathered[p, t] receives offset x[16 p + t]. Set
        # x[16 p + t] = safe[128 t + p] to put key 128 t + p in gathered[p, t].
        x_perm = nl.ndarray((pb_size, _P, _NKT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=x_perm, src=safe.reshape_dim(1, (_NKT, _P)).permute((0, 2, 1))
        )
        x_view = x_perm.reshape((pb_size, _P * _NKT)).reshape_dim(1, (_NKT, _P))
        index = nl.ndarray((_P, pb_size, _NKT), dtype=nl.uint32, buffer=nl.sbuf)
        for c in range(_NKT // 4):
            ps = nl.ndarray((_P, 4, pb_size), dtype=nl.float32, buffer=nl.psum)
            for i in range(4):
                nisa.nc_transpose(
                    dst=ps[0:_P, i, 0:pb_size], data=x_view[0:pb_size, 4 * c + i, 0:_P]
                )
            nisa.tensor_copy(
                dst=index[0:_P, 0:pb_size, 4 * c : 4 * c + 4].permute((0, 2, 1)), src=ps
            )
        index_blocks.append(index)

    # ------------------------------------------------------------------ gathers
    # The batched gather needs contiguous rows, so it copies all 320 words.
    # Zero the buffers once. After that, a skipped row keeps a finite stale row.
    # 0x00 is +0 in BF16 and in E4M3, so a zero row is finite in both views.
    # The E4M3 view is taken once on each whole buffer, not on a slice.
    gath = []
    gath8 = []
    for _b in range(n_buf):
        t = nl.ndarray((_P, _NKT * _ROW_W), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=t, value=0.0)
        gath.append(t)
        gath8.append(t.view(_FP8))

    issued = [False] * qpp

    def ensure_gather(upto):
        for n in range(upto if upto < qpp else qpp):
            if not issued[n]:
                issued[n] = True
                nisa.dma_copy(
                    dst=gath[n % n_buf],
                    src=combined_context.ap(
                        pattern=[[_ROW_W, _P * _NKT], [1, _ROW_W]],
                        offset=0,
                        vector_offset=index_blocks[n // pb_size][
                            0:_P, n % pb_size, 0:_NKT
                        ],
                        indirect_dim=0,
                    ),
                    oob_mode=nisa.oob_mode.skip,
                )

    ensure_gather(_LOOKAHEAD)

    # ------------------------------------------------------------------ stages
    # Stage A(g): q^T, key transposes, QK and score evacuation of group g.
    # Stage S(g): the softmax of group g in four steps, then P^T.
    # Stage B(g): PV in PE column bands, output evacuation and store of group g.
    state = {}

    def stage_a_prologue(g):
        qg = q_base + g * g_size
        par = g % 2
        ensure_gather((g + 1) * g_size + _LOOKAHEAD)
        qa_sb = nl.ndarray((rows, _LAT), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=qa_sb,
            src=q_absorbed.ap(pattern=[[_LAT, rows], [1, _LAT]], offset=qg * ht * _LAT),
        )
        qr_sb = nl.ndarray((rows, _ROPE), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=qr_sb,
            src=q_rope.ap(pattern=[[_ROPE, rows], [1, _ROPE]], offset=qg * ht * _ROPE),
        )
        qt_ps = nl.ndarray((_P, _NLB, rows), dtype=nl.bfloat16, buffer=nl.psum)
        for blk in range(_NLB):
            nisa.nc_transpose(
                dst=qt_ps[0:_P, blk, 0:rows],
                data=qa_sb[0:rows, blk * _P : (blk + 1) * _P],
            )
        qrt_ps = nl.ndarray((_ROPE, rows), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=qrt_ps, data=qr_sb)
        for j in range(g_size):
            c0 = j * slot
            nisa.tensor_copy(
                dst=qpad[par][j][0:_P, 0:_NLB, c0 : c0 + ht],
                src=qt_ps[0:_P, 0:_NLB, j * ht : (j + 1) * ht],
                engine=nisa.engine.vector,
            )
            nisa.tensor_copy(
                dst=rpad[par][j][0:_ROPE, c0 : c0 + ht],
                src=qrt_ps[0:_ROPE, j * ht : (j + 1) * ht],
                engine=nisa.engine.vector,
            )
        state[g] = {
            "lat": nl.ndarray((sm_rows, _K), dtype=nl.bfloat16, buffer=nl.sbuf),
            "rope": nl.ndarray((sm_rows, _K), dtype=nl.bfloat16, buffer=nl.sbuf),
        }

    def key_block(gq, s, tile):
        # The four PE transposes of one word tile of 512 keys, then the PSUM
        # evacuation. The transposes and the Vector copy keep the bits.
        w0, width, on_scalar = _KEY_TILES[tile]
        ps = nl.ndarray((width, _ST), dtype=nl.bfloat16, buffer=nl.psum)
        for tl in range(_ST // _KT):
            col = (s * (_ST // _KT) + tl) * _ROW_W + w0
            nisa.nc_transpose(
                dst=ps[0:width, tl * _KT : (tl + 1) * _KT],
                data=gq[0:_P, col : col + width],
            )
        sb = nl.ndarray((width, _ST), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=sb,
            src=ps,
            engine=nisa.engine.scalar if on_scalar else nisa.engine.vector,
        )
        return sb

    def key_transposes(gq, s):
        # [RoPE words, latent words 0..127, latent words 128..255]
        return [key_block(gq, s, tile) for tile in range(len(_KEY_TILES))]

    def stage_a_tile(g, s):
        par = g % 2
        gl = g % n_gl
        pb = (g * g_size) // pb_size
        st = state[g]
        lat_ps = nl.ndarray((sm_rows, _ST), dtype=nl.float32, buffer=nl.psum)
        rope_ps = nl.ndarray((sm_rows, _ST), dtype=nl.float32, buffer=nl.psum)
        for j in range(g_size):
            kt_sb = key_transposes(gath[(g * g_size + j) % n_buf], s)
            # Latent chunk ci = 2 jw + b reads the E4M3 bytes b, b + 2, ... of
            # word tile jw. A BF16 stationary with an E4M3 moving is legal.
            kv8 = [kt_sb[1].view(_FP8), kt_sb[2].view(_FP8)]
            for blk in range(_NLB):
                jw, b = blk // 2, blk % 2
                nisa.nc_matmul(
                    dst=lat_ps,
                    stationary=qpad[par][j][0:_P, blk, 0:sm_rows],
                    moving=kv8[jw].slice(1, start=b, end=b + 2 * (_ST - 1) + 1, step=2),
                    accumulate=(j > 0 or blk > 0),
                )
            nisa.nc_matmul(
                dst=rope_ps,
                stationary=rpad[par][j][0:_ROPE, 0:sm_rows],
                moving=kt_sb[0],
                accumulate=(j > 0),
            )
        nisa.nc_matmul(
            dst=rope_ps,
            stationary=gsel[0:pb_size, gl, 0:sm_rows],
            moving=bias_blocks[pb][0:pb_size, s * _ST : (s + 1) * _ST],
            accumulate=True,
        )
        nisa.activation(
            dst=st["lat"][0:sm_rows, s * _ST : (s + 1) * _ST], op=nl.copy, data=lat_ps
        )
        nisa.tensor_copy(
            dst=st["rope"][0:sm_rows, s * _ST : (s + 1) * _ST],
            src=rope_ps,
            engine=nisa.engine.vector,
        )

    def stage_s(g, step):
        st = state[g]
        if step == 0:
            # score = bf16(bf16(L) + bf16(R)); scores = score * scale; row max.
            nisa.tensor_tensor(
                dst=st["lat"], data1=st["lat"], data2=st["rope"], op=nl.add
            )
            st["scores"] = nl.ndarray((sm_rows, _K), dtype=nl.float32, buffer=nl.sbuf)
            st["row_max"] = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar_reduce(
                dst=st["scores"],
                data=st["lat"],
                op0=nl.multiply,
                operand0=score_scale,
                reduce_op=nl.maximum,
                reduce_res=st["row_max"],
            )
        elif step == 1:
            # The floor keeps a row without a valid key finite. It does not change
            # a row with a valid key. The exp also gives the row sum.
            neg_max = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=neg_max,
                data=st["row_max"],
                op0=nl.maximum,
                operand0=_MAX_FLOOR,
                op1=nl.multiply,
                operand1=-1.0,
            )
            st["row_sum"] = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(
                dst=st["scores"],
                op=nl.exp,
                data=st["scores"],
                bias=neg_max,
                reduce_op=nl.add,
                reduce_res=st["row_sum"],
                reduce_cmd=nisa.reduce_cmd.reset_reduce,
            )
        elif step == 2:
            nisa.tensor_scalar(
                dst=st["row_sum"],
                data=st["row_sum"],
                op0=nl.maximum,
                operand0=_SUM_FLOOR,
            )
            recip = nl.ndarray((sm_rows, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=recip, data=st["row_sum"])
            st["prob"] = nl.ndarray((sm_rows, _K), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=st["prob"], data=st["scores"], op0=nl.multiply, operand0=recip
            )
        else:
            st["pt"] = nl.ndarray(
                (_P, _NKT, sm_rows), dtype=nl.bfloat16, buffer=nl.sbuf
            )
            for c in range(2):
                pt_ps = nl.ndarray(
                    (_P, _NKT // 2, sm_rows), dtype=nl.bfloat16, buffer=nl.psum
                )
                for i in range(_NKT // 2):
                    t = c * (_NKT // 2) + i
                    nisa.nc_transpose(
                        dst=pt_ps[0:_P, i, 0:sm_rows],
                        data=st["prob"][0:sm_rows, t * _KT : (t + 1) * _KT],
                    )
                nisa.tensor_copy(
                    dst=st["pt"][
                        0:_P, c * (_NKT // 2) : (c + 1) * (_NKT // 2), 0:sm_rows
                    ],
                    src=pt_ps,
                    engine=nisa.engine.vector,
                )

    def store_rows(n, count, src):
        nisa.dma_copy(
            dst=output.ap(
                pattern=[[_LAT, count * ht], [1, _LAT]], offset=(q_base + n) * ht * _LAT
            ),
            src=src,
        )

    def stage_b(g):
        st = state[g]
        # One PSUM tile for the group: band j writes the rows of query j.
        # The two band matmuls of one key tile are adjacent in the PE queue.
        # The moving operand is the E4M3 latent bytes of the gathered rows, so
        # the PSUM columns are in the byte order of the packed row.
        out_ps = nl.ndarray((sm_rows, _LAT), dtype=nl.float32, buffer=nl.psum)
        for t in range(_NKT):
            for j in range(g_size):
                gq8 = gath8[(g * g_size + j) % n_buf]
                r0 = j * slot
                b0 = t * _ROW_B + _ROPE_B
                nisa.nc_matmul(
                    dst=out_ps[r0 : r0 + ht, 0:_LAT],
                    stationary=st["pt"][0:_P, t, r0 : r0 + ht],
                    moving=gq8[0:_P, b0 : b0 + _LAT],
                    accumulate=(t > 0),
                    tile_position=(0, r0),
                    tile_size=(_P, slot),
                )
        # Un-permute and dequantize in the eviction: latent dims
        # 256 a + 128 b + [0, 128) are at the PSUM columns 256 a + b, step 2.
        out_sb = nl.ndarray((sm_rows, _LAT), dtype=nl.bfloat16, buffer=nl.sbuf)
        for a in range(2):
            for b in range(2):
                d0 = 256 * a + 128 * b
                c0 = 256 * a + b
                nisa.activation(
                    dst=out_sb[0:sm_rows, d0 : d0 + _P],
                    op=nl.copy,
                    data=out_ps.slice(1, start=c0, end=c0 + 2 * (_P - 1) + 1, step=2),
                    scale=kv_scale,
                )
        # Ht = slot, so the rows of the G queries are adjacent in the output.
        store_rows(g * g_size, g_size, out_sb)
        del state[g]

    # ------------------------------------------------------------------ main loop
    # Stage A of group g overlaps the softmax of group g - 1.
    for g in range(n_groups + 1):
        if g < n_groups:
            stage_a_prologue(g)
        for s in range(_NST):
            if g < n_groups:
                stage_a_tile(g, s)
            if g > 0:
                stage_s(g - 1, s)
        if g > 0:
            stage_b(g - 1)

    return output


@nki.jit
def sparse_mla_prefill_packed(
    combined_context,
    selected_positions,
    q_absorbed,
    q_rope,
    query_positions,
    query_valid,
    valid_context_size,
    query_lower,
    softmax_scale,
    kv_scale,
    context_cp,
    context_block,
    context_tp_shard,
    context_pieces,
):
    """Sparse absorbed-MLA prefill attention on the packed FP8 context (LNC2 launch).

    Args:
        combined_context: ``[Kpad, 320]`` bf16 words, the packed 640-byte rows
            in the layout of ``sparse_mla_prefill.py``.
        selected_positions: ``[Qcp, 2048]`` int32 logical key positions.
        q_absorbed: ``[Qcp, Ht, 512]`` BF16 absorbed queries, ``Ht`` 32 or 64.
        q_rope: ``[Qcp, Ht, 64]`` BF16 RoPE queries.
        query_positions: ``[Qcp]`` int32 absolute query positions.
        query_valid: ``[Qcp]`` int32, 1 for a real query.
        valid_context_size: ``[1]`` int32 valid key prefix ``Kvalid``.
        query_lower: ``[Qcp]`` int32 first eligible key of each query.
        softmax_scale: The softmax scale.
        kv_scale: The power-of-two cache scale of the packed rows.
        context_cp: CP degree of the context layout (a power of two).
        context_block: Cache block size ``B`` (a power of two).
        context_tp_shard: TP shard count of the context layout (a power of
            two, not above ``B``).
        context_pieces: Piece count ``P`` of the TP gather (a power of two).

    Returns:
        ``[Qcp, Ht, 512]`` BF16 compressed attention output.

    Example:
        >>> out = sparse_mla_prefill_packed[2](ctx, sel, qa, qr, qpos, qv, vcs, qlow, 0.0625, 2.0 ** -6, 32, 32, 4, 16)  # doctest: +SKIP
    """
    return _sparse_mla_prefill_body(
        combined_context,
        selected_positions,
        q_absorbed,
        q_rope,
        query_positions,
        query_valid,
        valid_context_size,
        query_lower,
        softmax_scale,
        kv_scale,
        context_cp,
        context_block,
        context_tp_shard,
        context_pieces,
    )


def _check_host_inputs(
    combined_context: torch.Tensor,
    q_absorbed: torch.Tensor,
    kv_scale: float,
    context_cp: int,
    context_block: int,
    context_tp_shard: int,
    context_pieces: int,
) -> None:
    """Check the shapes and the layout parameters before the kernel launch.

    Raises:
        ValueError: If a shape, the scale or a layout parameter is not supported.
    """
    if q_absorbed.ndim != 3 or q_absorbed.shape[1] not in HEAD_COUNTS:
        raise ValueError(
            f"The packed sparse MLA kernel got q_absorbed with shape {tuple(q_absorbed.shape)}. "
            f"It needs [Qcp, Ht, 512] with Ht in {HEAD_COUNTS}. Use the query reshard, so "
            "that each kernel call has 32 or 64 heads."
        )
    if q_absorbed.shape[0] % (_LNC * _GROUP):
        raise ValueError(
            f"The packed sparse MLA kernel got {q_absorbed.shape[0]} queries. The query count "
            f"must be a multiple of {_LNC * _GROUP}. Use a prefill chunk that divides by "
            f"CP * TP * {_LNC * _GROUP}."
        )
    if (
        combined_context.ndim != 2
        or combined_context.shape[1] != _ROW_W
        or combined_context.dtype != torch.bfloat16
    ):
        raise ValueError(
            f"The packed sparse MLA kernel got a context with shape "
            f"{tuple(combined_context.shape)} and dtype {combined_context.dtype}. It needs "
            f"[Kpad, {_ROW_W}] bfloat16 words. Give the packed 640-byte cache rows."
        )
    if not _is_power_of_two_scale(kv_scale):
        raise ValueError(
            f"The packed sparse MLA kernel got kv_scale={kv_scale}, which is not a power of "
            "two. Use the cache scale of gk_kv_pack."
        )
    for name, value in (
        ("context_cp", context_cp),
        ("context_block", context_block),
        ("context_tp_shard", context_tp_shard),
        ("context_pieces", context_pieces),
    ):
        if not _is_power_of_two(int(value)):
            raise ValueError(
                f"The packed sparse MLA kernel got {name}={value}, which is not a power of "
                "two. Use a power-of-two CP degree, block size, TP degree and piece count."
            )
    if context_tp_shard > context_block:
        raise ValueError(
            f"The packed sparse MLA kernel got context_tp_shard={context_tp_shard} above "
            f"context_block={context_block}. Use a block size that the TP degree divides."
        )
    kpad = combined_context.shape[0]
    rows = context_cp * context_block * context_pieces
    if kpad % rows or not _is_power_of_two(kpad // rows):
        raise ValueError(
            f"The packed sparse MLA kernel got {kpad} context rows. The rows must be a "
            f"power-of-two multiple of context_cp * context_block * context_pieces ({rows}). "
            "Use a power-of-two max model length."
        )


def run_sparse_mla_prefill_packed(
    combined_context: torch.Tensor,
    selected_positions: torch.Tensor,
    q_absorbed: torch.Tensor,
    q_rope: torch.Tensor,
    query_positions: torch.Tensor,
    query_valid: torch.Tensor,
    valid_context_size: torch.Tensor,
    query_lower: torch.Tensor,
    softmax_scale: float,
    kv_scale: float,
    context_cp: int,
    context_block: int,
    context_tp_shard: int,
    context_pieces: int,
) -> torch.Tensor:
    """Run :func:`sparse_mla_prefill_packed` on an LNC2 NeuronCore.

    Args:
        combined_context: ``[Kpad, 320]`` bf16 words, the packed context in the
            TP-sharded layout.
        selected_positions: ``[Qcp, 2048]`` int32 logical key positions.
        q_absorbed: ``[Qcp, Ht, 512]`` BF16 query-major absorbed queries, ``Ht``
            32 or 64.
        q_rope: ``[Qcp, Ht, 64]`` BF16 query-major RoPE queries.
        query_positions: ``[Qcp]`` int32 absolute query positions.
        query_valid: ``[Qcp]`` int32, 1 for a real query.
        valid_context_size: ``[1]`` int32 valid key prefix.
        query_lower: ``[Qcp]`` int32 first eligible key of each query.
        softmax_scale: The softmax scale.
        kv_scale: The power-of-two cache scale of the packed rows.
        context_cp: CP degree of the context layout.
        context_block: Full cache block size ``B``.
        context_tp_shard: TP shard count of the context layout.
        context_pieces: Piece count of the TP gather (1 without pieces).

    Returns:
        ``[Qcp, Ht, 512]`` BF16 compressed attention output, query-major.

    Raises:
        RuntimeError: If NKI execution is not available for ``q_absorbed``.
        ValueError: If a shape, the scale or a layout parameter is not supported.

    Example:
        >>> out = run_sparse_mla_prefill_packed(ctx, sel, qa, qr, qpos, qv, vcs, qlow, 0.0625, 2.0 ** -6, 32, 32, 4, 16)  # doctest: +SKIP
        >>> out.shape  # doctest: +SKIP
        torch.Size([512, 64, 512])
    """
    if not can_run_kernel(q_absorbed):
        raise RuntimeError(
            "NKI execution is not available for the packed sparse MLA prefill kernel "
            "(can_run_kernel(q_absorbed) is False). Run the prefill on a Neuron device."
        )
    _check_host_inputs(
        combined_context,
        q_absorbed,
        kv_scale,
        context_cp,
        context_block,
        context_tp_shard,
        context_pieces,
    )
    return wrap_nki(sparse_mla_prefill_packed)[_LNC](
        combined_context,
        selected_positions,
        q_absorbed,
        q_rope,
        query_positions,
        query_valid,
        valid_context_size,
        query_lower,
        softmax_scale,
        kv_scale,
        context_cp,
        context_block,
        context_tp_shard,
        context_pieces,
    )


__all__ = [
    "HEAD_COUNTS",
    "run_sparse_mla_prefill_packed",
    "sparse_mla_prefill_packed",
]
