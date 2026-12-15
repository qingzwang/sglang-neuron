"""KV of a request from Hy4's context-parallel store (the PD transfer's landing pool) into the kernel's caches.

Hy4's store: on each of the 64 ranks, of every 1024-token page p (``page = 64 x 16``), rank r holds tokens
[16 r, 16 r + 16) as local rows [16 p, 16 p + 16); each layer's MLA rows (HY4_KV_FP8: 512 trn2-e4m3 latent channels x
KV_FP8_SCALE 8, then 64 bf16 rotated RoPE channels, 640 bytes) and each full layer's index keys (128 e4m3 x 8).

The kernel: a sequence on the 4 CP ranks of its slot; 32-token block s on CP rank s % 4 at local block s // 4, rows
(s // 4) * 32 + t % 32 of both its latent cache (640-byte packed rows: 64 bf16 k_pe / kv_scale, then the 512 e4m3
latent / kv_scale in the kernel's permuted byte order) and its index cache (bf16 keys, channels in the store's
indexer order). The 16 tokens of rank r in page i are half of block 32 i + r // 2: source rank r feeds CP rank
(r // 2) % 4 only, at rows (8 i + r // 8) * 32 + (r % 2) * 16 + j.

At kv_scale 2^-3 the latent bytes copy as they are (re-ordered), the RoPE channels scale by 8 exactly and an index key
is its e4m3 value / 8, exactly. Host bounce: every rank writes its rows of the admitted requests to /dev/shm, the
slot's ranks read their 16 sources after a barrier."""
from __future__ import annotations

import functools
import os
import shutil
import time
from pathlib import Path

import numpy as np

from .gk import BLOCK, CP, KV_SCALE

PAGE, SUB = 1024, 16
ROOT = Path(os.environ.get("HY4_GK_REMAP_DIR", "/dev/shm/hy4gk_remap"))
STORE_SCALE = 8.0  # Hy4's KV_FP8_SCALE


def latent_byte_map():
    from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_attention_torch import _latent_byte_map

    return np.asarray(_latent_byte_map(512))


def indexer_perm():
    """The kernel's index key channel order over the store's (Hy4's rotated key): channels [64..127, 0..63]. Not
    build_hy4_store.indexer_rope_perm(), a weight permutation applied before the rotation (the kernel's indexer emits
    [rotated evens, rotated odds] of the permuted weights' pairs, i.e. Hy4's rotated RoPE channels in order, then the
    64 unrotated): checked against keys the kernel writes for its own tokens (cos 0.9993; the old order 0.04 on the
    RoPE channels)."""
    return np.r_[64:128, 0:64]


def page_runs(pages: list) -> list:
    """``pages`` as runs of consecutive ids: [(first, count)]."""
    runs = []
    for p in pages:
        if runs and runs[-1][0] + runs[-1][1] == p:
            runs[-1][1] += 1
        else:
            runs.append([p, 1])
    return [tuple(r) for r in runs]


def gather_own_rows(store, pages: list, layers=None, with_index: bool = True) -> tuple:
    """This rank's rows of the request's pages: (latent [L, n16, 640] u8, index [Lf, n16, 128] u8) on the host.

    A run of consecutive pages is one contiguous row range of every layer's store tensor, read to the host as it is
    (a device-to-host copy, no device program); HY4_GK_GATHER=select: one index_select a layer instead."""
    import torch

    t0 = time.time()
    if os.environ.get("HY4_GK_GATHER", "slice") == "select":
        dev = store.latent[0].device
        idx = torch.tensor([p * SUB + j for p in pages for j in range(SUB)], dtype=torch.long, device=dev)
        lat = torch.stack([t.index_select(0, idx) for t in store.latent]).cpu().numpy()
        t1 = time.time()
        ind = torch.stack([t.index_select(0, idx) for t in store.index]).cpu().numpy()
    else:
        runs = page_runs(pages)
        n = len(pages) * SUB

        def read(tensors):
            out = np.empty((len(tensors), n, tensors[0].shape[1]), np.uint8)
            for i, t in enumerate(tensors):
                o = 0
                for first, count in runs:
                    out[i, o:o + count * SUB] = t[first * SUB:(first + count) * SUB].cpu().numpy()
                    o += count * SUB
            return out

        lat = read(store.latent if layers is None else [store.latent[i] for i in layers])
        t1 = time.time()
        ind = read(store.index) if with_index else None
    GATHER_TIMES[:] = [round(t1 - t0, 3), round(time.time() - t1, 3)]
    return lat, ind


GATHER_TIMES = []


def convert(lat: np.ndarray, ind: np.ndarray, kv_scale: float = KV_SCALE):
    """Hy4 store rows -> kernel rows: (latent [L, n, 640] u8 packed, index [Lf, n, 128] bf16)."""
    import ml_dtypes

    if abs(kv_scale * STORE_SCALE - 1.0) > 1e-12:
        raise ValueError(f"the byte copy needs kv_scale 1 / {STORE_SCALE}, got {kv_scale}")
    L, n, _ = lat.shape
    out = np.zeros((L, n, 640), np.uint8)
    out[..., latent_byte_map()] = lat[..., :512]
    rope = lat[..., 512:640].copy().view(ml_dtypes.bfloat16).astype(np.float32) * STORE_SCALE
    out[..., :128] = rope.astype(ml_dtypes.bfloat16).view(np.uint8)
    keys = ind.view(ml_dtypes.float8_e4m3).astype(np.float32) / STORE_SCALE
    keys = keys[..., indexer_perm()].astype(ml_dtypes.bfloat16)
    return out, keys


@functools.lru_cache(maxsize=1)
def _latent_gather():
    """out[..., 128 + q] = latent[..., _latent_gather()[q]]: the inverse of the kernel's byte map, for np.take."""
    m = latent_byte_map()
    if sorted(m.tolist()) != list(range(128, 640)):
        raise ValueError("the kernel's latent byte map is not a permutation of bytes 128-639")
    return np.argsort(m)


def convert_fast(lat: np.ndarray, ind: np.ndarray, kv_scale: float = KV_SCALE):
    """convert() with a gather (np.take) for the latent bytes instead of a scatter: ~10x faster on the host."""
    import ml_dtypes

    if abs(kv_scale * STORE_SCALE - 1.0) > 1e-12:
        raise ValueError(f"the byte copy needs kv_scale 1 / {STORE_SCALE}, got {kv_scale}")
    L, n, _ = lat.shape
    out = np.empty((L, n, 640), np.uint8)
    out[..., 128:] = np.take(lat[..., :512], _latent_gather(), axis=-1)
    rope = np.ascontiguousarray(lat[..., 512:640]).view(ml_dtypes.bfloat16).astype(np.float32) * STORE_SCALE
    out[..., :128] = rope.astype(ml_dtypes.bfloat16).view(np.uint8)
    if ind is None:
        return out, None
    keys = np.take(ind, indexer_perm(), axis=-1).view(ml_dtypes.float8_e4m3).astype(np.float32) / STORE_SCALE
    return out, keys.astype(ml_dtypes.bfloat16)


def gk_rows(rank_src: int, n_pages: int) -> np.ndarray:
    """The kernel rows (of its CP rank (rank_src // 2) % 4) of source rank ``rank_src``'s 16 tokens of each page."""
    i = np.arange(n_pages)[:, None]
    j = np.arange(SUB)[None, :]
    return ((8 * i + rank_src // 8) * BLOCK + (rank_src % 2) * SUB + j).reshape(-1)


class Remapper:
    """The admit step every rank runs for the same list of requests (the batch's new ones, in batch order)."""

    def __init__(self, rank: int, world: int, barrier, session: str):
        self.rank, self.world, self.barrier = rank, world, barrier
        self.dir = ROOT / session
        self.count = 0
        if rank == 0:
            shutil.rmtree(self.dir, ignore_errors=True)
            self.dir.mkdir(parents=True, exist_ok=True)
        barrier()
        self.stage = None  # (lat, idx) this rank's staging image of its slot caches (make_stage)
        self.peers = {}  # destination rank -> its staging (lat, idx), opened by this rank as a source

    def make_stage(self, layers: int, index_layers: int, rows: int) -> None:
        """This rank's fixed staging image of its slot caches in /dev/shm ([layers, rows', 640] u8 + [index_layers,
        rows', 128] bf16 bits, rows' = rows rounded up to 256), its pages touched once here: an admission then writes
        resident host memory. Every row an admission uploads is written by it (the request's pages cover them), so the
        image needs no clearing between requests."""
        rows = -(-rows // 256) * 256
        lat = np.lib.format.open_memmap(self.dir / f"stage_{self.rank}_lat.npy", "w+", np.uint8, (layers, rows, 640))
        idx = np.lib.format.open_memmap(self.dir / f"stage_{self.rank}_idx.npy", "w+", np.uint16,
                                        (index_layers, rows, 128))
        lat[:] = 0
        idx[:] = 0
        self.stage = (lat, idx)
        self.barrier()

    def _peer(self, dest: int):
        if dest not in self.peers:
            self.peers[dest] = (np.load(self.dir / f"stage_{dest}_lat.npy", mmap_mode="r+"),
                                np.load(self.dir / f"stage_{dest}_idx.npy", mmap_mode="r+"))
        return self.peers[dest]

    def admit_direct(self, store, requests: list, my_slot: int, blocks: int, write_dense) -> None:
        """Each source rank converts its rows and writes them in place into the destination CP rank's staging image
        (make_stage; a source's 16-row runs are one strided slice of its 256-row groups), from which that rank
        uploads the request's leading R rows (its local blocks x 32): ``write_dense(lat, keys | None, layers, R)``.
        In HY4_GK_ADMIT_CHUNKS (4) chunks of layers, each a barrier."""
        import ml_dtypes

        if not requests:
            return
        t = [time.time()]
        L, F = len(store.latent), len(store.index)
        rows_max = self.stage[0].shape[1]
        self.barrier()
        t.append(time.time())
        n_chunks = max(1, min(L, int(os.environ.get("HY4_GK_ADMIT_CHUNKS", "4"))))
        bounds = [L * i // n_chunks for i in range(n_chunks + 1)]
        c_src = (self.rank // 2) % CP
        work = []
        for k, (slot, pages, length) in enumerate(requests):
            R = min(blocks, -(-(-(-max(length, 1) // BLOCK)) // CP)) * BLOCK
            base = (8 * np.arange(len(pages)) + self.rank // 8) * BLOCK + (self.rank % 2) * SUB
            work.append((slot, pages, R, int((base < R).sum()), self._peer(slot * CP + c_src)))
        mine = [R for slot, _, R, _, _ in work if slot == my_slot]
        for ci in range(n_chunks):
            layers = range(bounds[ci], bounds[ci + 1])
            for slot, pages, R, P, (ml, mi) in work:
                if not P:
                    continue
                lat, ind = gather_own_rows(store, pages[:P], layers, ci == 0)
                lat8, keys = convert_fast(lat, ind)
                sel = (slice(None), slice(0, P), self.rank // 8, self.rank % 2)
                ml[layers.start:layers.stop].reshape(len(layers), rows_max // 256, 8, 2, SUB, 640)[sel] = \
                    lat8.reshape(len(layers), P, SUB, 640)
                if keys is not None:
                    mi.reshape(F, rows_max // 256, 8, 2, SUB, 128)[sel] = keys.view(np.uint16).reshape(F, P, SUB, 128)
            t.append(time.time())
            self.barrier()
            for R in mine:
                write_dense(self.stage[0], self.stage[1].view(ml_dtypes.bfloat16) if ci == 0 else None, layers, R)
            t.append(time.time())
        write_dense(None, None, None, None)  # wait for the uploads
        t.append(time.time())
        self.barrier()
        t.append(time.time())
        self.last_times = [round(b - a, 3) for a, b in zip(t, t[1:])] + [GATHER_TIMES]

    def admit(self, store, requests: list, my_slot: int, write_caches) -> None:
        """``requests``: [(slot, pages, length)]; ``write_caches(lat, keys, rows)`` writes this rank's rows."""
        if not requests:
            return
        self.count += 1
        t = [time.time()]
        d = self.dir / str(self.count)
        if self.rank == 0:
            d.mkdir(parents=True, exist_ok=True)
        self.barrier()
        t.append(time.time())
        for k, (slot, pages, length) in enumerate(requests):
            lat, ind = gather_own_rows(store, pages)
            t.append(time.time())
            np.save(d / f"{k}_{self.rank}_lat.npy", lat)
            np.save(d / f"{k}_{self.rank}_idx.npy", ind)
        t.append(time.time())
        self.barrier()
        t.append(time.time())
        c = self.rank % CP
        for k, (slot, pages, length) in enumerate(requests):
            if slot != my_slot:
                continue
            sources = [r for r in range(self.world) if (r // 2) % CP == c]
            lat = [np.load(d / f"{k}_{r}_lat.npy") for r in sources]
            ind = [np.load(d / f"{k}_{r}_idx.npy") for r in sources]
            rows = np.concatenate([gk_rows(r, len(pages)) for r in sources])
            lat8, keys = convert(np.concatenate(lat, axis=1), np.concatenate(ind, axis=1))
            keep = rows < -(-length // (BLOCK * CP)) * BLOCK + BLOCK  # rows up to the request's last block
            t.append(time.time())
            write_caches(lat8[:, keep], keys[:, keep], rows[keep])
            t.append(time.time())
        self.barrier()
        t.append(time.time())
        self.last_times = [round(b - a, 3) for a, b in zip(t, t[1:])] + [GATHER_TIMES]
        for f in d.glob(f"*_{self.rank}_*.npy"):
            f.unlink()
