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

"""TP-quarter context gather in row pieces, as one NKI kernel (Trn2, LNC2).

The kernel runs the two stages of the latent context gather of the prefill
(``prefill_context.all_gather_tp_pieces``) for each of ``pieces`` row pieces:

1. One CP all-gather of local piece ``p`` into a kernel-internal buffer.
2. One TP all-gather of that buffer into the dense output block ``p``.

Output layout: ``[pieces, TP, CP, L / pieces, D]`` as ``[TP * CP * L, D]``.
Block ``p`` holds, for each TP rank ``t`` of the chip and each CP rank ``c``
of the CP cell of ``t``, the local rows ``[p * L / pieces, (p + 1) * L / pieces)``
of rank ``(t, c)``.

Why pieces: the Neuron runtime runs one TP all-gather of the whole 288 MiB
context of a 1M prompt with the ``Ring`` algorithm. Two pieces move the same
bytes faster (a device microbenchmark measured 9.31 ms against 11.40 ms for each
layer). Each collective writes its output block directly, so no concatenation
copy is necessary. An XLA ``cat`` of separate XLA gathers costs a full copy of
the 1.2 GB context.

Live pieces: the kernel gathers only the pieces that hold a live row of the
step. Piece 0 always runs. The other pieces run in doubling chunks
(:func:`live_chunks`), each inside one device loop with a register trip count of
0 or 1. The runtime gives each such block its own collective program and DMA
rings, so one block for each chunk (not for each piece) keeps the HBM cost
small: one block for each piece made the 131072-token prefill NEFF fail with an
allocation failure in the collective memory. The skipped collectives need
``NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE=1``.

The live rows are the same bytes as the one-piece gather. Only the row order
changes, and the caller gives that order to the consumer.
"""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from torch_neuronx.nki_hop import wrap_nki


def _replica_group(cells):
    groups = []
    for cell in cells:
        groups.append(list(cell))
    return ncc.ReplicaGroup(groups)


@nki.jit
def tp_pieces_gather_live(local, live_pieces, pieces, cp_cells, tp_cells):
    """Gather ``local [L, D]`` over CP and then over TP, live pieces only.

    Piece 0 always runs. The other pieces run in doubling chunks
    (:func:`live_chunks`). Chunk ``[s, s + n)`` runs the CP and TP gathers of its
    pieces inside ``nl.fori_loop(0, live)``, with ``live = (live_pieces > s)`` in a
    device register, so the device skips each chunk with no live row. The
    output rows of a skipped piece keep stale data. The consumer must not read
    them: the sparse MLA kernel skips each pick at or above
    ``valid_context_size``, and ``live_pieces`` covers that size.

    A skipped collective needs ``NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE=1``.
    Without it, the runtime hangs at the first skipped collective.

    Args:
        local: ``[L, D]`` local rows of this rank.
        live_pieces: ``[1, 1]`` int32, the pieces that hold a live row, the same
            value on every rank.
        pieces: Static piece count.
        cp_cells: The full CP partition, a tuple of rank tuples.
        tp_cells: The full TP partition, a tuple of rank tuples.

    Returns:
        ``[TP * CP * L, D]`` in the layout of the module docstring.
    """
    rows, width = local.shape
    cp = len(cp_cells[0])
    tp = len(tp_cells[0])
    piece_rows = rows // pieces
    block_rows = tp * cp * piece_rows
    cp_group = _replica_group(cp_cells)
    tp_group = _replica_group(tp_cells)
    out = nl.ndarray((tp * cp * rows, width), dtype=local.dtype, buffer=nl.shared_hbm)
    # The loop bodies only issue instructions, so allocate every buffer here.
    mids = [
        nl.ndarray((cp * piece_rows, width), dtype=local.dtype, buffer=nl.shared_hbm)
        for _ in range(pieces)
    ]
    live_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=live_sb, src=live_pieces.reshape((1, 1)))
    flags = [
        nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        for _ in range(len(live_chunks(pieces)))
    ]

    def _piece(p):
        ncc.all_gather(
            srcs=[local[p * piece_rows : (p + 1) * piece_rows, 0:width]],
            dsts=[mids[p]],
            replica_group=cp_group,
            collective_dim=0,
        )
        ncc.all_gather(
            srcs=[mids[p]],
            dsts=[out[p * block_rows : (p + 1) * block_rows, 0:width]],
            replica_group=tp_group,
            collective_dim=0,
        )

    def _chunk(start, count):
        for p in range(start, start + count):
            _piece(p)

    # The trn3 chunk schedule: pieces [0, 1), then [1, 2), [2, 4), [4, 8), ...
    # The runtime gives each conditional block its own collective program and
    # DMA rings, so one block for each chunk (not for each piece) keeps the HBM
    # cost to log2(pieces) blocks for each layer.
    chunks = live_chunks(pieces)
    _chunk(*chunks[0])
    for i, (start, count) in enumerate(chunks[1:], start=1):
        nisa.tensor_scalar(
            dst=flags[i], data=live_sb, op0=nl.greater, operand0=start
        )
        live_reg = nisa.register_alloc()
        nisa.register_load(live_reg, flags[i])
        nl.fori_loop(0, live_reg, lambda _, s=start, n=count: _chunk(s, n))
    return out


@nki.jit
def tp_key_pieces_gather_live(local, live_pieces, pieces, block, cp_cells, tp_cells):
    """Gather the indexer keys ``local [L, D]`` of the live pieces in logical order.

    ``local`` holds, for each piece ``p``, the rows of ``J = L / (pieces * block)``
    local blocks (``prefill_context.tp_piece_block_table``). For each piece:

    1. One CP all-gather on dim 0 gives the blocks in ``[CP, J]`` order. (A
       collective on dim 1 of an HBM tensor is not supported.)
    2. One DMA copy puts the blocks in ``[J, CP]`` order, the logical order of
       the blocks of this TP rank.
    3. One TP all-gather on dim 0 writes the logical rows of the piece into
       output block ``p``.

    The live chunks are those of :func:`tp_pieces_gather_live`, and the output
    rows of a skipped piece keep stale data.

    Args:
        local: ``[L, D]`` local key rows of this rank.
        live_pieces: ``[1, 1]`` int32, the pieces that hold a live row, the same
            value on every rank.
        pieces: Static piece count.
        block: Static cache block size.
        cp_cells: The full CP partition, a tuple of rank tuples.
        tp_cells: The full TP partition, a tuple of rank tuples.

    Returns:
        ``[TP * CP * L, D]``, the key rows in logical order.
    """
    rows, width = local.shape
    cp = len(cp_cells[0])
    tp = len(tp_cells[0])
    piece_rows = rows // pieces
    piece_blocks = piece_rows // block
    block_width = block * width
    block_rows = tp * cp * piece_rows
    cp_group = _replica_group(cp_cells)
    tp_group = _replica_group(tp_cells)
    out = nl.ndarray((tp * cp * rows, width), dtype=local.dtype, buffer=nl.shared_hbm)
    # The loop bodies only issue instructions, so allocate every buffer here.
    rank_major = [
        nl.ndarray((cp * piece_rows, width), dtype=local.dtype, buffer=nl.shared_hbm)
        for _ in range(pieces)
    ]
    block_major = [
        nl.ndarray((piece_blocks, cp, block_width), dtype=local.dtype, buffer=nl.shared_hbm)
        for _ in range(pieces)
    ]
    live_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=live_sb, src=live_pieces.reshape((1, 1)))
    flags = [
        nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        for _ in range(len(live_chunks(pieces)))
    ]

    def _piece(p):
        ncc.all_gather(
            srcs=[local[p * piece_rows : (p + 1) * piece_rows, 0:width]],
            dsts=[rank_major[p]],
            replica_group=cp_group,
            collective_dim=0,
        )
        # Block j of CP rank c: from row (c * J + j) * block to [j, c].
        nisa.dma_copy(
            dst=block_major[p],
            src=rank_major[p].ap(
                pattern=[
                    [block_width, piece_blocks],
                    [piece_blocks * block_width, cp],
                    [1, block_width],
                ],
                offset=0,
            ),
            name=f"tp_key_pieces_block_order_{p}",
        )
        ncc.all_gather(
            srcs=[block_major[p].reshape((cp * piece_rows, width))],
            dsts=[out[p * block_rows : (p + 1) * block_rows, 0:width]],
            replica_group=tp_group,
            collective_dim=0,
        )

    def _chunk(start, count):
        for p in range(start, start + count):
            _piece(p)

    chunks = live_chunks(pieces)
    _chunk(*chunks[0])
    for i, (start, count) in enumerate(chunks[1:], start=1):
        nisa.tensor_scalar(
            dst=flags[i], data=live_sb, op0=nl.greater, operand0=start
        )
        live_reg = nisa.register_alloc()
        nisa.register_load(live_reg, flags[i])
        nl.fori_loop(0, live_reg, lambda _, s=start, n=count: _chunk(s, n))
    return out


def live_chunks(pieces: int) -> list[tuple[int, int]]:
    """Return the ``(first piece, piece count)`` chunks of the live gather.

    The chunks are ``[0, 1)``, then doubling: ``[1, 2)``, ``[2, 4)``, ``[4, 8)``,
    and so on. A context of ``n`` live pieces runs ``log2(n) + 1`` chunks and
    gathers at most ``2 n`` pieces.

    Example:
        >>> live_chunks(16)
        [(0, 1), (1, 1), (2, 2), (4, 4), (8, 8)]
    """
    out, start = [(0, 1)], 1
    while start < pieces:
        out.append((start, min(start, pieces - start)))
        start *= 2
    return out


def run_tp_pieces_gather_live(
    local, live_pieces, pieces: int, cp_cells: tuple, tp_cells: tuple
):
    """Run :func:`tp_pieces_gather_live` on an LNC2 NeuronCore.

    Example:
        >>> ctx = run_tp_pieces_gather_live(rows, live, 16, cp_cells, tp_cells)  # doctest: +SKIP
    """
    if local.shape[0] % pieces:
        raise ValueError(
            f"Local row count {local.shape[0]} is not divisible by the piece count "
            f"({pieces}). Use a piece count that divides the local rows."
        )
    return wrap_nki(tp_pieces_gather_live)[2](
        local, live_pieces, pieces=pieces, cp_cells=cp_cells, tp_cells=tp_cells
    )


def run_tp_key_pieces_gather_live(
    local, live_pieces, pieces: int, block: int, cp_cells: tuple, tp_cells: tuple
):
    """Run :func:`tp_key_pieces_gather_live` on an LNC2 NeuronCore.

    Example:
        >>> keys = run_tp_key_pieces_gather_live(rows, live, 16, 32, cp_cells, tp_cells)  # doctest: +SKIP
    """
    if local.shape[0] % (pieces * block):
        raise ValueError(
            f"Local key row count {local.shape[0]} is not divisible by {pieces} "
            f"pieces of whole {block}-row blocks. Use a piece count that divides "
            "the local blocks."
        )
    return wrap_nki(tp_key_pieces_gather_live)[2](
        local,
        live_pieces,
        pieces=pieces,
        block=block,
        cp_cells=cp_cells,
        tp_cells=tp_cells,
    )
