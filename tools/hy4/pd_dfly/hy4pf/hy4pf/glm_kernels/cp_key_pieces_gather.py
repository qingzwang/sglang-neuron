"""The indexer keys of the live context pieces in logical order, gathered over CP only (Trn2, LNC2).

The Hy4 TP x CP prefill keeps every index key on all 4 TP ranks of its CP index (each rank holds the 32 keys of each
block of its CP index), so the TP stage of ``tp_pieces_gather.tp_key_pieces_gather_live`` is not needed. For each piece
``p`` of the local blocks (``J = L / (pieces * block)`` blocks a piece):

1. One CP all-gather on dim 0: the piece's blocks in ``[CP, J]`` order (rank-major).
2. One DMA copy into output block ``p`` in ``[J, CP]`` order: the logical order of the piece's positions.

The live chunks are ``tp_pieces_gather.live_chunks``: piece 0 always runs, then doubling chunks inside
``nl.fori_loop(0, live)`` with ``live = (live_pieces > start)``, so the device skips a chunk with no live row
(``NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE=1``). A skipped piece's output rows keep stale data: the caller masks
the rows at or above the valid context size."""
import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from torch_neuronx.nki_hop import wrap_nki

from hy4pf.glm_kernels.tp_pieces_gather import _replica_group, live_chunks


@nki.jit
def cp_key_pieces_gather_live(local, live_pieces, pieces, block, cp_cells):
    """``local [L, D]`` this rank's key rows (pages in order, ``block`` rows a page) -> ``[CP * L, D]`` logical rows."""
    rows, width = local.shape
    cp = len(cp_cells[0])
    piece_rows = rows // pieces
    piece_blocks = piece_rows // block
    block_width = block * width
    cp_group = _replica_group(cp_cells)
    out = nl.ndarray((cp * rows, width), dtype=local.dtype, buffer=nl.shared_hbm)
    rank_major = [nl.ndarray((cp * piece_rows, width), dtype=local.dtype, buffer=nl.shared_hbm)
                  for _ in range(pieces)]
    live_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=live_sb, src=live_pieces.reshape((1, 1)))
    flags = [nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf) for _ in range(len(live_chunks(pieces)))]
    out_blocks = out.reshape((pieces, piece_blocks, cp, block_width))

    def _piece(p):
        ncc.all_gather(srcs=[local[p * piece_rows:(p + 1) * piece_rows, 0:width]], dsts=[rank_major[p]],
                       replica_group=cp_group, collective_dim=0)
        # block j of CP rank c: from row (c * J + j) * block to output [p, j, c]
        nisa.dma_copy(dst=out_blocks[p],
                      src=rank_major[p].ap(pattern=[[block_width, piece_blocks], [piece_blocks * block_width, cp],
                                                    [1, block_width]], offset=0),
                      name=f"cp_key_pieces_order_{p}")

    def _chunk(start, count):
        for p in range(start, start + count):
            _piece(p)

    chunks = live_chunks(pieces)
    _chunk(*chunks[0])
    for i, (start, count) in enumerate(chunks[1:], start=1):
        nisa.tensor_scalar(dst=flags[i], data=live_sb, op0=nl.greater, operand0=start)
        live_reg = nisa.register_alloc()
        nisa.register_load(live_reg, flags[i])
        nl.fori_loop(0, live_reg, lambda _, s=start, n=count: _chunk(s, n))
    return out


def run_cp_key_pieces_gather_live(local, live_pieces, pieces: int, block: int, cp_cells: tuple):
    if local.shape[0] % (pieces * block):
        raise ValueError(f"{local.shape[0]} key rows are not {pieces} pieces of whole {block}-row blocks")
    return wrap_nki(cp_key_pieces_gather_live)[2](local, live_pieces, pieces=pieces, block=block, cp_cells=cp_cells)
