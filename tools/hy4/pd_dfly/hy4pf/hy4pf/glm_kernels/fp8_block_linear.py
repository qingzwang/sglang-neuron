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

"""Block-FP8 projection GEMM of the GLM-5.2 prefill MLA, as one NKI kernel (Trn2, LNC2).

The kernel computes ``y = x @ W`` with ``W = bf16(fp32(W_fp8) * scale)``. It loads
FP8 weight tiles from HBM, dequantizes them in SBUF and feeds BF16 tiles to the
PE, which adds the products in FP32 PSUM. No BF16 weight goes to HBM. The
prefill MLA uses the kernel for the resident FP8 ``q_b_proj`` and ``o_proj``
(``prefill_mla_projections.py``, ``neuron_config.glm52_prefill_fp8_proj_kernel``).

Layout
    ``x`` is ``[rows, in]`` BF16. ``W`` is ``[in, out]`` FP8 E4M3 (the resident
    values ``w_fp8 / 2``, so every value fits the Trn2 E4M3 range). ``scale`` is
    ``[in / 128, out / 128]`` FP32: one value for each 128 x 128 block. The
    ``in`` dimension is on the partitions, so the PE needs no weight transpose.

Dequant
    The kernel multiplies each FP8 value by its FP32 block scale in FP32 and
    rounds the product to BF16. This is the arithmetic of
    ``weight_loaders_fp8.dequant_resident``, so the BF16 tile is bit for bit
    the XLA dequant. The Vector Engine dequantizes most 128-column blocks of a
    tile in one ``tensor_tensor`` with a stride-0 scale operand (about 1.2 ns for
    each element of a partition). The Scalar Engine dequantizes the other
    blocks with one ``tensor_scalar`` for each block (about 2.3 ns for each
    element). ``act_x4`` sets the Scalar Engine blocks for each 4 tiles.

GEMM
    Program ``p`` of the LNC2 launch computes the output columns
    ``[p * out / 2, (p + 1) * out / 2)``. ``x^T`` is the stationary operand
    (``[128 in, 128 rows]``) and the dequantized weight is the moving operand
    (``[128 in, 512 out]``), so each weight tile streams through the PE once for
    each 128 rows. The K tiles go into PSUM in order 0, 1, ..., in / 128 - 1.
    The PE makes ``x^T`` with bit-accurate transposes.

Heads output
    With ``nope > 0``, ``W`` holds whole heads of ``nope + rope`` columns in the
    checkpoint row order of ``q_b_proj``. The store splits each head: the kernel
    returns ``q_nope [rows, heads * nope]`` and ``q_rope [rows, heads * rope]``.

DMA
    Every load is a static DMA. The program issues the scale-table and ``x``
    pieces (K tiles ``[0, 4)``, ``[4, 12)``, rest) just before the first weight
    tile that needs them, so the first dequant and the first matmul start early.

Measured on one LNC2 core (layer-5 checkpoint weights, device time of one call):
``o_proj`` 256 x 4096 -> 6144: 110 us (XLA dequant path 469 us); ``q_b_proj``
256 x 2048 -> 4096: 48 us (XLA 176 us). The outputs are bit for bit the outputs
of the XLA dequant path at 64 and 256 rows.
"""

import logging

import nki
import nki.isa as nisa
import nki.language as nl
import torch

from nkilib.core.utils.kernel_assert import kernel_assert

logger = logging.getLogger(__name__)

_P = 128
_LNC = 2
_BANK = 512
_BLOCK = 128
_COLUMN_GROUP = 1024
_CHUNK = 4
#: The most rows of one call. Eight row tiles fill the eight PSUM banks.
MAX_ROWS = 1024
#: Scalar Engine dequant blocks for each 4 weight tiles, for at most 512 rows.
#: With more rows the PE limits the kernel, and the Vector Engine dequantizes all blocks.
ACT_BLOCKS_PER_4_TILES = 10

_LOGGED: set = set()


def _pieces(kt_count: int) -> list[tuple[int, int]]:
    """Return the ``(first K tile, K tiles)`` pieces of the x and scale loads: 4, 8, rest."""
    pieces = []
    k0 = 0
    for kn in (_CHUNK, 2 * _CHUNK, kt_count):
        kn = min(kn, kt_count - k0)
        if kn > 0:
            pieces.append((k0, kn))
            k0 += kn
    return pieces


@nki.jit
def fp8_block_linear(x, w, w_scale, nope, rope, act_x4):
    """Compute ``x @ bf16(fp32(w) * scale)`` on an LNC2 core.

    Args:
        x: ``[rows, in]`` BF16, at most 1024 rows.
        w: ``[in, out]`` FP8 E4M3 values.
        w_scale: ``[in / 128, out / 128]`` FP32 block scales.
        nope: 0 for one output, or the no-RoPE columns of each head.
        rope: The RoPE columns of each head (with ``nope > 0``).
        act_x4: The Scalar Engine dequant blocks for each 4 weight tiles.

    Returns:
        ``y [rows, out]`` BF16, or ``(q_nope, q_rope)`` with ``nope > 0``.

    Example:
        >>> y = fp8_block_linear[2](x, w, w_scale, 0, 0, 10)  # doctest: +SKIP
    """
    rows, k_dim = x.shape
    k_w, n_dim = w.shape
    kt_count = k_dim // _BLOCK
    n_groups = n_dim // _BLOCK
    kernel_assert(nl.num_programs(axes=0) == _LNC, "fp8_block_linear needs an LNC2 launch")
    kernel_assert(k_w == k_dim, "x and w must have the same in dimension")
    kernel_assert(k_dim % _BLOCK == 0, "the in dimension must be a multiple of 128")
    kernel_assert(n_dim % (_LNC * _BLOCK) == 0, "the out dimension must be a multiple of 256")
    kernel_assert(
        w_scale.shape == (kt_count, n_groups), "w_scale must be [in / 128, out / 128]"
    )
    kernel_assert(0 < rows <= MAX_ROWS, "fp8_block_linear takes 1 to 1024 rows")
    head = nope + rope
    if nope > 0:
        kernel_assert(n_dim % head == 0, "the out dimension must hold whole heads")
        heads = n_dim // head
        out_n = nl.ndarray((rows, heads * nope), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        out_r = nl.ndarray((rows, heads * rope), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    else:
        out = nl.ndarray((rows, n_dim), dtype=nl.bfloat16, buffer=nl.shared_hbm)

    pid = nl.program_id(0)
    half = n_dim // _LNC
    wc = pid * half

    row_tiles = []
    r0 = 0
    while r0 < rows:
        rs = min(_P, rows - r0)
        row_tiles.append((r0, rs))
        r0 += rs
    # One PSUM bank for each 512 columns of each row tile. With at most 2 row
    # tiles, two column groups of 1024 columns are in flight.
    col_group = _COLUMN_GROUP if len(row_tiles) <= 2 else _BANK
    if nope > 0:
        kernel_assert(
            col_group % head == 0 and half % head == 0,
            "a column group and a program must hold whole heads",
        )

    # x^T in tensors of 4 K tiles: xts[c][p, j, r] = x[r, 128 * (4 c + j) + p].
    n_chunks = (kt_count + _CHUNK - 1) // _CHUNK
    xts = []
    for _ in range(n_chunks):
        xts.append(nl.ndarray((_P, _CHUNK, rows), dtype=nl.bfloat16, buffer=nl.sbuf))
    # The x and scale-table pieces. One tensor for each piece, so a reader waits
    # only for the piece that it reads.
    # tabs[i][p, (kt - k0) * n_groups + j] = scale of K tile kt and column block j.
    pieces = _pieces(kt_count)
    xr_pieces = []
    tabs = []
    for _, kn in pieces:
        tabs.append(nl.ndarray((_P, kn * n_groups), dtype=nl.float32, buffer=nl.sbuf))
        per_tile = []
        for _, rs in row_tiles:
            per_tile.append(nl.ndarray((rs, kn * _BLOCK), dtype=nl.bfloat16, buffer=nl.sbuf))
        xr_pieces.append(per_tile)

    def load_piece(i):
        k0, kn = pieces[i]
        # The same scale row on all partitions (partition step 0).
        nisa.dma_copy(
            dst=tabs[i][0:_P, 0 : kn * n_groups],
            src=w_scale.ap(pattern=[[0, _P], [1, kn * n_groups]], offset=k0 * n_groups),
            dge_mode=nisa.dge_mode.none,
        )
        for ri, (r0, rs) in enumerate(row_tiles):
            nisa.dma_copy(
                dst=xr_pieces[i][ri],
                src=x.ap(
                    pattern=[[k_dim, rs], [1, kn * _BLOCK]],
                    offset=r0 * k_dim + k0 * _BLOCK,
                ),
                dge_mode=nisa.dge_mode.none,
            )

    def transpose_chunk(c):
        k0 = c * _CHUNK
        kn = min(_CHUNK, kt_count - k0)
        piece = 0
        while pieces[piece][0] + pieces[piece][1] <= k0:
            piece += 1
        kp = k0 - pieces[piece][0]
        for ri, (r0, rs) in enumerate(row_tiles):
            xr = xr_pieces[piece][ri]
            pt = nl.ndarray((_P, _CHUNK, rs), dtype=nl.bfloat16, buffer=nl.psum)
            for j in range(kn):
                kk = kp + j
                nisa.nc_transpose(
                    dst=pt[0:_P, j, 0:rs], data=xr[0:rs, kk * _BLOCK : (kk + 1) * _BLOCK]
                )
            nisa.tensor_copy(
                dst=xts[c][0:_P, 0:kn, r0 : r0 + rs],
                src=pt[0:_P, 0:kn, 0:rs],
                engine=nisa.engine.vector,
            )

    first = True
    tile_index = 0
    for gc in range(0, half, col_group):
        ng = min(col_group, half - gc)
        nbank = (ng + _BANK - 1) // _BANK
        nblk = ng // _BLOCK
        ps = []
        for _, rs in row_tiles:
            ps.append(nl.ndarray((rs, ng), dtype=nl.float32, buffer=nl.psum))
        for kt in range(kt_count):
            if first:
                for i, (pk0, _) in enumerate(pieces):
                    if pk0 == kt:
                        load_piece(i)
            w8 = nl.ndarray((_P, ng), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=w8,
                src=w.ap(pattern=[[n_dim, _P], [1, ng]], offset=kt * _BLOCK * n_dim + wc + gc),
                dge_mode=nisa.dge_mode.none,
            )
            if first and kt % _CHUNK == 0:
                transpose_chunk(kt // _CHUNK)

            # Dequant: bf16(fp32(w8) * scale). The Vector Engine does the first
            # n_dve blocks in one instruction, the Scalar Engine does the rest.
            wb = nl.ndarray((_P, ng), dtype=nl.bfloat16, buffer=nl.sbuf)
            n_act = min(nblk, (act_x4 * (tile_index + 1)) // 4 - (act_x4 * tile_index) // 4)
            tile_index += 1
            n_dve = nblk - n_act
            tp = 0
            while pieces[tp][0] + pieces[tp][1] <= kt:
                tp += 1
            tab = tabs[tp]
            t0 = (kt - pieces[tp][0]) * n_groups + (wc + gc) // _BLOCK
            for b in range(n_act):
                c0 = (n_dve + b) * _BLOCK
                nisa.tensor_scalar(
                    dst=wb[0:_P, c0 : c0 + _BLOCK],
                    data=w8[0:_P, c0 : c0 + _BLOCK],
                    op0=nl.multiply,
                    operand0=tab.ap(pattern=[[tab.strides[0], _P], [1, 1]], offset=t0 + n_dve + b),
                    engine=nisa.engine.scalar,
                )
            if n_dve > 0:
                nisa.tensor_tensor(
                    dst=wb[0:_P, 0 : n_dve * _BLOCK].reshape_dim(1, (n_dve, _BLOCK))[
                        0:_P, 0:n_dve, 0:_BLOCK
                    ],
                    data1=w8[0:_P, 0 : n_dve * _BLOCK].reshape_dim(1, (n_dve, _BLOCK))[
                        0:_P, 0:n_dve, 0:_BLOCK
                    ],
                    data2=tab.ap(
                        pattern=[[tab.strides[0], _P], [1, n_dve], [0, _BLOCK]], offset=t0
                    ),
                    op=nl.multiply,
                    engine=nisa.engine.vector,
                )

            # K tile kt of each row tile and each PSUM bank. The compiler sets the
            # accumulate flags: the first K tile writes, the next K tiles add.
            for ri, (r0, rs) in enumerate(row_tiles):
                for b in range(nbank):
                    c0 = b * _BANK
                    c1 = min(ng, c0 + _BANK)
                    nisa.nc_matmul(
                        dst=ps[ri][0:rs, c0:c1],
                        stationary=xts[kt // _CHUNK][0:_P, kt % _CHUNK, r0 : r0 + rs],
                        moving=wb[0:_P, c0:c1],
                        accumulate=None,
                    )
        first = False

        for ri, (r0, rs) in enumerate(row_tiles):
            ob = nl.ndarray((rs, ng), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ob, src=ps[ri], engine=nisa.engine.scalar)
            if nope > 0:
                hn = ng // head
                h0 = (wc + gc) // head
                nisa.dma_copy(
                    dst=out_n.ap(
                        pattern=[[heads * nope, rs], [nope, hn], [1, nope]],
                        offset=r0 * heads * nope + h0 * nope,
                    ),
                    src=ob.ap(pattern=[[ob.strides[0], rs], [head, hn], [1, nope]], offset=0),
                    dge_mode=nisa.dge_mode.hwdge,
                    engine=nisa.engine.sync,
                )
                nisa.dma_copy(
                    dst=out_r.ap(
                        pattern=[[heads * rope, rs], [rope, hn], [1, rope]],
                        offset=r0 * heads * rope + h0 * rope,
                    ),
                    src=ob.ap(pattern=[[ob.strides[0], rs], [head, hn], [1, rope]], offset=nope),
                    dge_mode=nisa.dge_mode.hwdge,
                    engine=nisa.engine.sync,
                )
            else:
                nisa.dma_copy(
                    dst=out.ap(pattern=[[n_dim, rs], [1, ng]], offset=r0 * n_dim + wc + gc),
                    src=ob,
                    dge_mode=nisa.dge_mode.hwdge,
                    engine=nisa.engine.sync,
                )
    if nope > 0:
        return out_n, out_r
    return out


# Keep this behind assume_constant_result. A bare logger call in the traced forward
# is a hard Dynamo failure (see functional/gpt_oss_tail.py for the same pattern).
@torch._dynamo.assume_constant_result
def _log_shape(rows: int, k_dim: int, n_dim: int, nope: int) -> None:
    """Log the kernel once for each traced shape. Grep for ``[glm_fp8_block_linear]``."""
    key = (rows, k_dim, n_dim, nope)
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    logger.info(
        "[glm_fp8_block_linear] block-FP8 projection kernel: rows=%d in=%d out=%d nope=%d",
        rows,
        k_dim,
        n_dim,
        nope,
    )


def run_fp8_block_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    nope: int = 0,
    rope: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run :func:`fp8_block_linear` on an LNC2 NeuronCore.

    Args:
        x: ``[rows, in]`` BF16 rows, 1 to 1024 rows.
        weight: ``[in, out]`` ``float8_e4m3fn`` resident values.
        scale: ``[in / 128, out / 128]`` FP32 block scales.
        nope: 0 for one output, or the no-RoPE columns of each head of ``weight``.
        rope: The RoPE columns of each head (with ``nope > 0``).

    Returns:
        ``[rows, out]`` BF16, or ``(q_nope [rows, heads * nope], q_rope [rows, heads * rope])``.

    Raises:
        ValueError: If the shapes or the dtypes do not fit the kernel.

    Example:
        >>> q_nope, q_rope = run_fp8_block_linear(q_resid, w, s, nope=192, rope=64)  # doctest: +SKIP
    """
    rows, k_dim = x.shape
    n_dim = weight.shape[1] if weight.ndim == 2 else -1
    problems = []
    if x.dtype != torch.bfloat16:
        problems.append(f"x must be bfloat16, got {x.dtype}")
    if not 0 < rows <= MAX_ROWS:
        problems.append(f"rows must be in [1, {MAX_ROWS}], got {rows}")
    if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2 or weight.shape[0] != k_dim:
        problems.append(
            f"weight must be float8_e4m3fn [{k_dim}, out], got {weight.dtype} "
            f"{tuple(weight.shape)}"
        )
    if k_dim % _BLOCK or n_dim % (_LNC * _BLOCK):
        problems.append(
            f"in ({k_dim}) must divide by 128 and out ({n_dim}) must divide by 256"
        )
    if scale.dtype != torch.float32 or tuple(scale.shape) != (k_dim // _BLOCK, n_dim // _BLOCK):
        problems.append(
            f"scale must be float32 [{k_dim // _BLOCK}, {n_dim // _BLOCK}], got "
            f"{scale.dtype} {tuple(scale.shape)}"
        )
    if nope > 0 and (rope <= 0 or (n_dim // _LNC) % (nope + rope) or _BANK % (nope + rope)):
        problems.append(
            f"heads of {nope} + {rope} columns must divide out / 2 ({n_dim // _LNC}) and 512"
        )
    if problems:
        raise ValueError(
            "The block-FP8 projection kernel cannot run these inputs: "
            + "; ".join(problems)
            + ". Set glm52_prefill_fp8_proj_kernel to false for this model."
        )
    _log_shape(int(rows), int(k_dim), int(n_dim), int(nope))
    act_x4 = ACT_BLOCKS_PER_4_TILES if rows <= 512 else 0

    from torch_neuronx.nki_hop import wrap_nki

    return wrap_nki(fp8_block_linear)[_LNC](
        x.contiguous(), weight, scale, int(nope), int(rope), act_x4
    )


__all__ = ["ACT_BLOCKS_PER_4_TILES", "MAX_ROWS", "fp8_block_linear", "run_fp8_block_linear"]
