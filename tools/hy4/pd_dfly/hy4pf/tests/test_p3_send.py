"""P3 loopback: the send side's prepared-dlist writes (serve/handoff + placement.chunk_indices), executed on host byte
buffers the way NIXL executes them, land every prefill row where the GK decode's row rule puts it; and the result
equals placement.send_plan's writes (the P1 plan). Also the frame round trip and refusals."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from serve import frame as F  # noqa: E402
from serve import placement as P  # noqa: E402

TP, CP, NL, NI = 4, 16, 3, 2       # few layers keep it fast; the entry arithmetic is the same
B = 128                             # blocks a slot a rank (CTX 16384)
SRC_PAGES = 40                      # pool pages a prefill rank


def _prepped(ptrs, item, xfer, slots):
    """NIXL's prepared dlist of upstream's _prep_equal_tp_dlist: entry e's item i at index e * slots + i."""
    return [(p + i * it, x) for p, it, x in zip(ptrs, item, xfer) for i in range(slots)]


class _Dst(dict):
    def __missing__(self, key):
        self[key] = v = np.zeros(B * 20480, np.uint8)
        return v


def _run(n_tokens, slot, pages, chunk_pages, nl=NL, ni=NI):
    rng = np.random.default_rng(n_tokens + slot)
    n_lat, n_idx = P.N_LATENT, P.N_INDEX
    P.N_LATENT, P.N_INDEX = nl, ni
    try:
        src_items = [P.LAT_PIECE] * nl + [P.IDX_BLOCK] * ni
        dst_items = [P.LAT_BLOCK] * nl + [P.IDX_BLOCK] * ni
        # prefill memory: per rank and region, SRC_PAGES items of the region's item length
        src = {(r, e): rng.integers(0, 256, size=SRC_PAGES * src_items[e], dtype=np.uint8)
               for r in range(64) for e in range(nl + ni)}
        dst = _Dst()
        ids = P.page_ids(slot, n_tokens, B)
        sd = _prepped([e << 24 for e in range(nl + ni)], src_items, src_items, SRC_PAGES)
        for r in range(64):
            dd = _prepped([(e << 24) + s for e, s in enumerate(P.dst_ptr_shift(r, nl, ni))], dst_items, src_items, B)
            for R in range(64):
                for c0 in range(0, len(ids), chunk_pages):
                    plan = P.chunk_indices(r, R, pages[c0:c0 + chunk_pages], ids[c0:c0 + chunk_pages], B, SRC_PAGES)
                    if plan is None:
                        continue
                    for si, di in zip(*plan):
                        (sa, sl), (da, dl) = sd[si], dd[di]
                        assert sl == dl
                        se, so = sa >> 24, sa & ((1 << 24) - 1)
                        de, do = da >> 24, da & ((1 << 24) - 1)
                        assert se == de
                        out = dst[R, de]
                        assert not out[do:do + dl].any(), "a byte written twice"
                        out[do:do + dl] = src[r, se][so:so + sl]
        return src, dst
    finally:
        P.N_LATENT, P.N_INDEX = n_lat, n_idx


@pytest.mark.parametrize("n_tokens,chunk", [(512 * 5, 2), (512 * 7 + 100, 3), (16384, 32), (32 * 3, 1)])
def test_rows_land_by_the_row_rule(n_tokens, chunk):
    slot = 5
    pages = list(range(SRC_PAGES))[::-1][: -(-n_tokens // 512)]
    src, dst = _run(n_tokens, slot, pages, chunk)
    blocks = -(-n_tokens // 32)
    L, I = P.LAT_PIECE, P.IDX_BLOCK
    for s in range(blocks):
        k, c = divmod(s, CP)
        R, b = 4 * slot + s % 4, s // 4
        for e in range(NL):
            for t in range(TP):
                want = src[4 * c + t, e][pages[k] * L:(pages[k] + 1) * L]
                got = dst[R, e][b * P.LAT_BLOCK + t * L:b * P.LAT_BLOCK + (t + 1) * L]
                assert (got == want).all(), (s, e, t)
        for e in range(NL, NL + NI):
            t = k % TP
            assert (dst[R, e][b * I:(b + 1) * I] == src[4 * c + t, e][pages[k] * I:(pages[k] + 1) * I]).all(), (s, e)
    # nothing anywhere else: other ranks, blocks past the request's last page (send_kvcache sees pages, not the
    # length: a last page's blocks past the request carry the page's stale rows into the slot, past its length)
    assert {R for R, _ in dst} <= {4 * slot + d for d in range(4)}
    whole = 16 * -(-n_tokens // 512)
    for (R, e), out in dst.items():
        item = P.LAT_BLOCK if e < NL else P.IDX_BLOCK
        live = sorted({s // 4 for s in range(whole) if 4 * slot + s % 4 == R})
        mask = np.ones(len(out), bool)
        for b in live:
            mask[b * item:(b + 1) * item] = False
        assert not out[mask].any(), (R, e)


def test_equals_p1_send_plan():
    """The prepared-dlist writes are placement.send_plan's (P1) writes, entry by entry."""
    n_tokens, slot = 512 * 6 + 40, 11
    pages = [7, 2, 30, 4, 9, 12, 1]
    ids = P.page_ids(slot, n_tokens, B)
    for r in range(64):
        want = {(w.kind, w.dst_rank, w.src_offset, w.dst_offset)
                for w in P.send_plan(r, pages, 512 * len(pages), slot)}  # whole pages (see above)
        got = set()
        for R in range(64):
            pl = P.chunk_indices(r, R, pages, ids, B, SRC_PAGES)
            if pl is None:
                continue
            for si, di in zip(*pl):
                e, page = divmod(int(si), SRC_PAGES)
                e2, b = divmod(int(di), B)
                assert e == e2
                if e < P.N_LATENT:
                    got.add(("latent", R, page * P.LAT_PIECE, b * P.LAT_BLOCK + (r % 4) * P.LAT_PIECE))
                else:
                    got.add(("index", R, page * P.IDX_BLOCK, b * P.IDX_BLOCK))
        assert got == want, r


def test_frame_round_trip_and_refusals():
    fr = F.Hy4CpFrame.for_rank(23, 1024)
    assert F.Hy4CpFrame.parse(F.find([b"x", fr.to_bytes()])) == fr
    assert F.problems(fr, 23, 0.125, 1024) == []
    assert F.problems(fr, 22, 0.125, 1024)                 # NIXL rank differs
    assert F.problems(fr, 23, 2.0 ** -6, 1024)             # kv_scale
    import dataclasses
    bad = dataclasses.replace(fr, index_item=4096)
    assert any("index_item" in p for p in F.problems(bad, 23, 0.125, 1024))
    with pytest.raises(ValueError):
        F.Hy4CpFrame.parse(fr.to_bytes()[len(F.TAG):].replace(b'"version":1', b'"version":2'))


def test_ids_refuse_past_slot():
    with pytest.raises(ValueError):
        P.page_ids(0, 512 * (B // 4) + 1, B)
