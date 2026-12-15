"""The live-piece context gathers' row layouts (hy4pf/glm_kernels tp_pieces_gather_live, cp_key_pieces_gather_live),
emulated on the host from their algorithms over 64 ranks' local rows: layer.context_row(pos, ctx_pages, pieces) finds
each position's latent row, and the key gather returns the keys in the logical order the XLA path gives."""
import pytest
import torch

from sglang_neuron.models.hy4.prefill_cp import layer as CPL
from sglang_neuron.models.hy4.prefill_cp import layout as L


def lat_local(c, t, pages):
    # rank (c, t)'s row k * SUB + j: position 32 * (16 k + c) + 8 t + j
    k = torch.arange(pages)[:, None]
    j = torch.arange(L.SUB)[None]
    return (L.BLOCK * (L.CP * k + c) + L.SUB * t + j).reshape(-1)


def key_local(c, pages):
    k = torch.arange(pages)[:, None]
    r = torch.arange(L.BLOCK)[None]
    return (L.BLOCK * (L.CP * k + c) + r).reshape(-1)


def emulate_tp_pieces(pages, pieces):
    pr = pages * L.SUB // pieces
    out = []
    for p in range(pieces):
        for t in range(L.TP):                      # TP gather of ...
            for c in range(L.CP):                  # ... each rank's CP gather (group [t, t+4, ...]: c ascending)
                out.append(lat_local(c, t, pages)[p * pr:(p + 1) * pr])
    return torch.cat(out)


def emulate_cp_keys(pages, pieces):
    pr, J = pages * L.BLOCK // pieces, pages // pieces
    out = []
    for p in range(pieces):
        rank_major = torch.cat([key_local(c, pages)[p * pr:(p + 1) * pr] for c in range(L.CP)])  # [CP, J, block]
        out.append(rank_major.view(L.CP, J, L.BLOCK).transpose(0, 1).reshape(-1))                # [J, CP, block]
    return torch.cat(out)


@pytest.mark.parametrize("ctx", [16384, 65536, 262144])
def test_context_rows_and_key_order(ctx):
    pages = ctx // L.GRANULE
    pieces = CPL.context_pieces(pages)
    ctxt = emulate_tp_pieces(pages, pieces)
    pos = torch.arange(ctx)
    assert torch.equal(ctxt[CPL.context_row(pos, pages, pieces)], pos)
    # the XLA path's key order: cp_gather then [CP, pages, block] -> [pages, CP, block]
    old = torch.cat([key_local(c, pages) for c in range(L.CP)]).view(L.CP, pages, L.BLOCK).transpose(0, 1).reshape(-1)
    assert torch.equal(emulate_cp_keys(pages, pieces), old)
    assert torch.equal(old, pos)


def test_one_piece_is_the_old_layout():
    pages = 32
    assert torch.equal(emulate_tp_pieces(pages, 1)[CPL.context_row(torch.arange(16384), pages, 1)], torch.arange(16384))
