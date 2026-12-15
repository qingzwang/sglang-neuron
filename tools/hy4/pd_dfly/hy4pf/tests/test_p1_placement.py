# P1: the prefill -> decode-GK direct placement on the CPU, against the remap path's row rule (hy4gk_serve remap.py)
import random
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from serve import placement as P  # noqa: E402
from sglang_neuron.models.hy4.prefill_cp import kv_rows as K  # noqa: E402
from sglang_neuron.models.hy4.prefill_cp import layout as L  # noqa: E402


def remap_row(p: int):
    """hy4gk_serve remap.gk_rows' rule for position p: (decode CP rank, slot cache row)."""
    page, r, j = p // 1024, (p % 1024) // 16, p % 16
    return (r // 2) % 4, (8 * page + r // 8) * 32 + (r % 2) * 16 + j


@pytest.mark.parametrize("n,first_block,slot", [(4096, 0, 0), (20000, 0, 5), (16384 * 2, 40, 15), (513, 0, 3)])
def test_direct_placement(n, first_block, slot):
    rnd = random.Random(n)
    vpages = -(-n // L.GRANULE)
    pages = rnd.sample(range(1, 4 * vpages + 9), vpages)
    pool = max(pages) + 1
    g = torch.Generator().manual_seed(n)
    rows = K.pack(torch.randn(n, 512, generator=g).to(torch.bfloat16), torch.randn(n, 64, generator=g).to(torch.bfloat16))
    keys = torch.randn(n, 128, generator=g).to(torch.bfloat16)
    tbl = torch.tensor(pages, dtype=torch.int32)
    # prefill pools, written by the graph's slot rules (one chunk per 16K, every chunk on a granule)
    lat = torch.zeros(64, pool * L.SUB, 320, dtype=torch.bfloat16)
    idx = torch.zeros(64, pool * L.BLOCK, 128, dtype=torch.bfloat16)
    padded = vpages * L.GRANULE
    rows_p = torch.cat([rows, torch.zeros(padded - n, 320, dtype=torch.bfloat16)])
    keys_p = torch.cat([keys, torch.zeros(padded - n, 128, dtype=torch.bfloat16)])
    for r in range(64):
        c, t = L.coords(r)
        pos = L.cp_rows(padded, c)
        kv = L.kv_rows_of(padded, t)
        lat[r, L.latent_slots_t(pos[kv], tbl, torch.tensor([t]))] = rows_p[pos[kv]]
        idx[r, L.index_slots_t(pos, tbl)] = keys_p[pos]
    lat_b = lat.view(64, -1).view(torch.uint8)
    idx_b = idx.view(64, -1).view(torch.uint8)
    # decode slot caches (one layer): the slot's 4 ranks, blocks_per_slot blocks each
    bps = -(-n // 128) + 1
    dlat = torch.zeros(64, bps * P.LAT_BLOCK, dtype=torch.uint8)
    didx = torch.zeros(64, bps * P.IDX_BLOCK, dtype=torch.uint8)
    got_from = {}
    for r in range(64):
        for w in P.send_plan(r, pages, n, slot, first_block):
            assert w.dst_rank // 4 == slot and r in P.sources_of(w.dst_rank)
            src, dst = (lat_b, dlat) if w.kind == "latent" else (idx_b, didx)
            dst[w.dst_rank, w.dst_offset:w.dst_offset + w.nbytes] = src[r, w.src_offset:w.src_offset + w.nbytes]
            got_from.setdefault(w.dst_rank, set()).add(r)
    for p in range(first_block * 32, n):
        d, row = remap_row(p)
        rank = 4 * slot + d
        got = dlat[rank].view(torch.bfloat16).view(-1, 320)[row]
        assert torch.equal(got, rows[p]), p
        assert torch.equal(didx[rank].view(torch.bfloat16).view(-1, 128)[row], keys[p]), p
    for d in range(4):
        want = P.destination_blocks(n, d, first_block)
        got = sorted({w.dst_offset // P.LAT_BLOCK for r in range(64) for w in P.send_plan(r, pages, n, slot, first_block)
                      if w.kind == "latent" and w.dst_rank == 4 * slot + d})
        assert got == want
    # a decode rank hears from 16 prefill ranks at most
    assert all(len(v) <= 16 for v in got_from.values())
