"""Hy4 TP4 x CP16 prefill -> one-node decode giga kernel (16 slots x CP4) KV placement: who sends which bytes where.

Prefill rank (c, t) = 4 c + t holds, for each 512-token page k of a request (pool page ``pages[k]``), the 32-token
block s = 16 k + c: sub-block t of its MLA rows (8 x 640 B at local rows pages[k] * 8 ..) and all 32 of its index keys
(32 x 256 B at pages[k] * 32 ..). Decode slot q's CP rank d = s % 4 (global rank 4 q + d) holds block s at local block
s // 4 of the slot: MLA rows at byte (s // 4) * 20480 + 8 t * 640 of the layer's slot cache, index keys at
(s // 4) * 8192. The index block is sent by one TP replica, t == k % 4. Byte offsets are inside one layer's region
(prefill: the rank's pool; decode: the slot's cache)."""
from __future__ import annotations

from dataclasses import dataclass

TP, CP, BLOCK, SUB = 4, 16, 32, 8
D_CP = 4
ROW = 640
IDX_ROW = 256
LAT_PIECE = SUB * ROW        # 5120
LAT_BLOCK = BLOCK * ROW      # 20480
IDX_BLOCK = BLOCK * IDX_ROW  # 8192


@dataclass(frozen=True)
class Write:
    kind: str        # "latent" | "index"
    dst_rank: int    # global decode rank
    src_offset: int  # bytes into the prefill rank's layer region
    dst_offset: int  # bytes into the decode slot's layer region
    nbytes: int


def decode_rank(slot: int, d: int) -> int:
    return slot * D_CP + d


def send_plan(prefill_rank: int, pages: list, n_tokens: int, slot: int, first_block: int = 0) -> list:
    """The writes prefill rank ``prefill_rank`` issues (per layer) for a request of ``n_tokens`` whose pool pages are
    ``pages``, into decode slot ``slot``; blocks before ``first_block`` the decode holds already."""
    c, t = divmod(prefill_rank, TP)
    blocks = -(-n_tokens // BLOCK)
    out = []
    for k, page in enumerate(pages):
        s = CP * k + c
        if s >= blocks or s < first_block:
            continue
        dst = decode_rank(slot, s % D_CP)
        out.append(Write("latent", dst, (page * SUB) * ROW, (s // D_CP) * LAT_BLOCK + t * LAT_PIECE, LAT_PIECE))
        if t == k % TP:
            out.append(Write("index", dst, (page * BLOCK) * IDX_ROW, (s // D_CP) * IDX_BLOCK, IDX_BLOCK))
    return out


def sources_of(decode_global_rank: int) -> list:
    """The prefill ranks a decode rank receives from: CP indices c with c % 4 == its CP rank, every TP rank."""
    d = decode_global_rank % D_CP
    return [4 * c + t for c in range(CP) if c % D_CP == d for t in range(TP)]


def destination_blocks(n_tokens: int, d: int, first_block: int = 0) -> list:
    """The slot-local blocks decode CP rank d receives for a request (its page list in SGLang's terms)."""
    return [s // D_CP for s in range(first_block, -(-n_tokens // BLOCK)) if s % D_CP == d]


# ---- P3: the decode's transfer ids (one a 512-token page) and the prefill's prepared-dlist indices --------------------
N_LATENT, N_INDEX = 78, 21
PAGE_BLOCKS = BLOCK * CP // BLOCK  # 16 blocks a 512-token page


def page_ids(slot: int, n_tokens: int, blocks_per_slot: int, first_page: int = 0) -> list:
    """The decode's destination list for a request in ``slot``: one id a 512-token page k of the request, q B + 4 k
    (page k's 16 blocks are local blocks 4 k .. 4 k + 3 on each of the slot's 4 ranks), the same on every rank."""
    pages = -(-n_tokens // (BLOCK * CP))
    if 4 * pages > blocks_per_slot:
        raise ValueError(f"{n_tokens} tokens need {4 * pages} local blocks a rank, a slot holds {blocks_per_slot}")
    return [slot * blocks_per_slot + 4 * k for k in range(first_page, pages)]


def chunk_indices(prefill_rank: int, peer_rank: int, src_pages, dst_ids, blocks_per_slot: int, src_slots: int):
    """(src, dst) item indices over the prepared dlists (entry e's item i at e * slots + i: 78 latent entries, then 21
    index entries) for one chunk: this rank's pages ``src_pages`` whose decode ids are ``dst_ids``. None when
    ``peer_rank`` holds none of them (another slot, or another CP position)."""
    import numpy as np

    c, t = divmod(prefill_rank, TP)
    ids = np.asarray(dst_ids, np.int64)
    src = np.asarray(src_pages, np.int64)[:len(ids)]
    if len(ids) == 0:
        return None
    slot = ids // blocks_per_slot
    if (slot != slot[0]).any():
        raise ValueError(f"a request's ids span slots {sorted(set(slot.tolist()))}")
    if (ids % 4).any():
        raise ValueError("a decode id is not a page's first local block (q B + 4 k)")
    if peer_rank != decode_rank(int(slot[0]), c % D_CP):
        return None
    k = (ids - slot * blocks_per_slot) // 4          # the request's page
    b = 4 * k + c // D_CP                             # local block of s = 16 k + c on rank 4 q + c % 4
    key = (k % TP) == t                               # the TP replica that sends the page's index keys
    e_lat = np.arange(N_LATENT)[:, None]
    e_idx = N_LATENT + np.arange(N_INDEX)[:, None]
    s_idx = np.concatenate([(e_lat * src_slots + src[None]).reshape(-1),
                            (e_idx * src_slots + src[key][None]).reshape(-1)])
    d_idx = np.concatenate([(e_lat * blocks_per_slot + b[None]).reshape(-1),
                            (e_idx * blocks_per_slot + b[key][None]).reshape(-1)])
    return s_idx.astype(np.int32), d_idx.astype(np.int32)


def dst_ptr_shift(prefill_rank: int, n_latent: int = N_LATENT, n_index: int = N_INDEX) -> list:
    """Bytes added to each decode region's base before upstream prepares its dlist: TP rank t's 8-row piece of a
    latent block is at t * 5120; index blocks are whole."""
    t = prefill_rank % TP
    return [t * LAT_PIECE] * n_latent + [0] * n_index
