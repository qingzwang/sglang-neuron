# M0: CPU tests of the Hy4 TP x CP prefill layout (sglang_neuron/models/hy4/prefill_cp/layout.py, kv_rows.py).
#   PYTHONPATH=/mnt/nvme/work/sgl-prefill python -m pytest -q /mnt/nvme/work/hy4pf/tests/test_layout.py
import random

import pytest
import torch

from sglang_neuron.models.hy4.prefill_cp import kv_rows as K
from sglang_neuron.models.hy4.prefill_cp import layout as L


def test_groups():
    tp, cp = L.tp_groups(), L.cp_groups()
    assert len(tp) == 16 and len(cp) == 4
    for groups in (tp, cp):
        flat = sorted(r for g in groups for r in g)
        assert flat == list(range(64))
        assert all(g == sorted(g) for g in groups)  # torch-neuronx orders a group ascending
    assert tp[3] == [12, 13, 14, 15]  # one chip
    assert cp[1] == list(range(1, 64, 4))
    for r in range(64):
        c, t = L.coords(r)
        assert r in tp[c] and tp[c].index(r) == t and cp[t].index(r) == c
    assert list(L.local_experts(5)) == list(range(80, 96))


@pytest.mark.parametrize("n", [512, 4096, 16384])
def test_tokens(n):
    seen = torch.zeros(n, dtype=torch.int64)
    for c in range(L.CP):
        rows = L.cp_rows(n, c)
        assert rows.shape[0] == n // L.CP
        assert bool(((rows // L.BLOCK) % L.CP == c).all())
        assert bool((rows[1:] > rows[:-1]).all())
        t_rows = [L.residual_rows(n, L.rank_of(c, t)) for t in range(L.TP)]
        assert torch.equal(torch.cat(t_rows), rows)
        kv = torch.cat([L.kv_rows_of(n, t) for t in range(L.TP)]).sort().values
        assert torch.equal(kv, torch.arange(n // L.CP))
        for t in range(L.TP):
            # sub-block t of each block: in-block rows [8t, 8t + 8)
            r = rows[L.kv_rows_of(n, t)] % L.BLOCK
            assert bool(((r >= 8 * t) & (r < 8 * t + 8)).all())
        assert torch.equal(L.cp_rows_t(n, torch.tensor([c]), "cpu"), rows)
        seen[rows] += 1
    assert bool((seen == 1).all())
    order = L.world_order(n)
    assert torch.equal(order.sort().values, torch.arange(n))
    assert n // 64 == L.residual_rows(n, 63).shape[0]


def _rotate_halves(x, pos, theta=1e7):
    d = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
    f = pos.double()[:, None] * inv[None]
    c, s = torch.cat([f, f], -1).cos(), torch.cat([f, f], -1).sin()
    h = d // 2
    return x * c + torch.cat([-x[..., h:], x[..., :h]], -1) * s


def _rotate_pairs(x, pos, theta=1e7):
    d = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
    f = pos.double()[:, None] * inv[None]
    c, s = f.cos(), f.sin()
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * c - b * s, a * s + b * c], -1).reshape(x.shape)


def test_rope_orders():
    """Against the decode kernel's own torch references (they read interleaved pairs and emit [rotated evens, rotated
    odds]): the keys the decode writes for its own tokens, so the prefill's rows must equal them."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.environ.get("HY4_WORK", "/mnt/nvme/work"), "hy4gk/src"))
    from hy4store.build_hy4_store import indexer_rope_perm
    from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_torch import _rope_leading
    from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_proj_torch import _rope_hf_halfsplit

    g = torch.Generator().manual_seed(0)
    pos = torch.randint(0, 1 << 20, (16,), generator=g).to(torch.float64)
    ang = pos[:, None] / (1e7 ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))[None]
    cos, sin = ang.cos(), ang.sin()
    raw = torch.randn(16, 64, generator=g, dtype=torch.float64)  # the checkpoint's (interleaved) k_pe
    halves = torch.cat([torch.arange(0, 64, 2), torch.arange(1, 64, 2)])  # Hy4's loader order
    hy4 = _rotate_halves(raw[:, halves], pos)
    assert torch.allclose(hy4[:, K.MLA_ROPE_TO_ROW], _rope_hf_halfsplit(raw, cos, sin), atol=1e-9)
    # the index key: Hy4 rotates the trailing 64 as halves; the decode permutes its weights by indexer_rope_perm
    raw = torch.randn(16, 128, generator=g, dtype=torch.float64)
    hy4 = torch.cat([raw[:, :64], _rotate_halves(raw[:, 64:], pos)], -1)
    gk = _rope_leading(raw[:, indexer_rope_perm()], cos, sin, 64)
    assert torch.allclose(hy4[:, K.INDEX_TO_ROW], gk, atol=1e-9)


def test_pack():
    g = torch.Generator().manual_seed(1)
    lat = (torch.randn(64, 512, generator=g) * 1.0).to(torch.bfloat16)
    lat[0, 0] = 100.0  # past the clamp (240 x KV_SCALE: 30 at 2^-3)
    pe = (torch.randn(64, 64, generator=g) * 3).to(torch.bfloat16)
    rows = K.pack(lat, pe)
    assert rows.shape == (64, 320) and rows.dtype == torch.bfloat16
    ul, up = K.unpack(rows)
    assert torch.equal(up, pe)  # exact: a power-of-two scale
    want = (lat.float() / K.KV_SCALE).clamp(-240, 240).to(torch.float8_e4m3fn).float() * K.KV_SCALE
    assert torch.equal(ul.float(), want)
    assert float(ul[0, 0]) == 240 * K.KV_SCALE
    # byte placement: channel 256 a + 128 b + p at latent byte 256 a + 2 p + b
    b = rows.view(torch.uint8)[:, 128:]
    q = (lat.float() / K.KV_SCALE).clamp(-240, 240).to(torch.float8_e4m3fn).view(torch.uint8)
    for ch in (0, 1, 127, 128, 129, 255, 256, 300, 511):
        a, bb, p = ch // 256, (ch // 128) % 2, ch % 128
        assert torch.equal(b[:, 256 * a + 2 * p + bb], q[:, ch])
    assert torch.equal(K.unpack_t(rows), torch.cat([ul, up], 1))


@pytest.mark.parametrize("cached,chunks,tail", [(0, [4096], 0), (1024, [16384, 4096], 100), (0, [512], 31)])
def test_decode_pull(cached, chunks, tail):
    """Prefill ranks write each token's rows by the graph's slot rules; the decode's copy plan then assembles every
    decode rank's pages, which must hold each of its blocks' rows in order."""
    rnd = random.Random(7)
    total = cached + sum(chunks)
    n_tokens = total - tail  # the request's real length (the last chunk padded)
    vpages = -(-total // L.GRANULE)
    table = rnd.sample(range(1, 4 * vpages + 8), vpages)
    pool_pages = max(table) + 1
    g = torch.Generator().manual_seed(3)
    rows = K.pack(torch.randn(total, 512, generator=g).to(torch.bfloat16),
                  torch.randn(total, 64, generator=g).to(torch.bfloat16))  # [total, 320]
    keys = torch.randn(total, 128, generator=g).to(torch.bfloat16)
    lat_pool = torch.zeros(64, pool_pages * L.SUB, 320, dtype=torch.bfloat16)
    idx_pool = torch.zeros(64, pool_pages * L.BLOCK, 128, dtype=torch.bfloat16)
    tbl = torch.tensor(table, dtype=torch.int32)
    # the prior's rows were written by an earlier step the same way; every step starts on a granule
    steps, start = ([(0, cached)] if cached else []), cached
    for n in chunks:
        steps.append((start, n))
        start += n
    for step_start, step_n in steps:
        for r in range(64):
            c, t = L.coords(r)
            pos = step_start + L.cp_rows(step_n, c)
            kv = L.kv_rows_of(step_n, t)
            ls = L.latent_slots_t(pos, tbl, torch.tensor([t]))
            lat_pool[r, ls[kv]] = rows[pos[kv]]
            idx_pool[r, L.index_slots_t(pos, tbl)] = keys[pos]
    d_cp = 4
    lat_bytes = lat_pool.view(64, -1).view(torch.uint8)
    idx_bytes = idx_pool.view(64, -1).view(torch.uint8)
    for d in range(d_cp):
        dec_lat = torch.zeros(-(-n_tokens // L.BLOCK) // d_cp + 1, L.BLOCK * 640, dtype=torch.uint8)
        dec_idx = torch.zeros(dec_lat.shape[0], L.BLOCK * 256, dtype=torch.uint8)
        for cp_ in L.decode_latent_copies(n_tokens, d, table, d_cp):
            assert L.coords(cp_.src_rank)[0] % d_cp == d
            dec_lat[cp_.dst_page, cp_.dst_offset:cp_.dst_offset + cp_.nbytes] = \
                lat_bytes[cp_.src_rank, cp_.src_offset:cp_.src_offset + cp_.nbytes]
        for cp_ in L.decode_index_copies(n_tokens, d, table, d_cp):
            dec_idx[cp_.dst_page, :cp_.nbytes] = idx_bytes[cp_.src_rank, cp_.src_offset:cp_.src_offset + cp_.nbytes]
        for s in range(d, -(-n_tokens // L.BLOCK), d_cp):
            got = dec_lat[s // d_cp].view(torch.bfloat16).view(L.BLOCK, 320)
            want = rows[32 * s:32 * s + 32]
            live = min(32, n_tokens - 32 * s)
            assert torch.equal(got[:live], want[:live]), (d, s)
            got_k = dec_idx[s // d_cp].view(torch.bfloat16).view(L.BLOCK, 128)
            assert torch.equal(got_k[:live], keys[32 * s:32 * s + live]), (d, s)
    # a decode that holds a cached prefix pulls only the blocks after it
    first = 5
    for d in range(d_cp):
        got = {c.dst_page for c in L.decode_latent_copies(n_tokens, d, table, d_cp, first_block=first)}
        want = {s // d_cp for s in range(first, -(-n_tokens // L.BLOCK)) if s % d_cp == d}
        assert got == want


def test_chunk_check():
    L.check_chunk(16384, 1024)
    with pytest.raises(ValueError):
        L.check_chunk(1000)
    with pytest.raises(ValueError):
        L.check_chunk(512, 32)
