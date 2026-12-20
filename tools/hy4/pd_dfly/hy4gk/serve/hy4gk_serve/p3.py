"""P3 receive side (draft): the GK decode's slot caches as the PD transfer's landing regions (HY4_GK_ADMIT=push).

The Hy4 TP4 x CP16 prefill (hy4pf/serve/handoff.py) writes a request's packed rows straight into the slot caches
. This module binds a store view to the accounting pool so upstream
registers the GK caches as is: 78 latent regions (kv_cache_all[l], item 32 x 640 = 20480 B, a local block) then 21 index
regions (idx_k_cache_all[f], item 32 x 128 bf16 = 8192 B), the item rule being the pool's block x row width.

Not built yet: the registration frame (frame.Hy4CpFrame.for_rank), _resolve_rank_mapping (decode rank 4q + d <- prefill
ranks 4c + t, c % 4 == d), _transfer_page_indices ([q B + 4 k] a 512-token page) with the slot reserved at prealloc,
and the admit path that skips remap.py."""
from __future__ import annotations

import os
import sys

from . import gk

FULL_LAYERS = tuple(m for m in range(78) if gk.is_full(m))


class GKStoreView:
    """What Hy4AccountingPool.get_contiguous_buf_infos / get_kv_layer_ids read (``latent``, ``index``,
    ``index_layers``, ``block``), over this rank's slot caches."""

    def __init__(self, kv_cache_all, idx_k_cache_all, layers: int):
        L, B = int(kv_cache_all.shape[0]), int(kv_cache_all.shape[1])
        if L != layers or tuple(kv_cache_all.shape[2:]) != (1, gk.BLOCK, 640):
            raise ValueError(f"kv_cache_all {tuple(kv_cache_all.shape)} is not [{layers}, B, 1, 32, 640]")
        full = [m for m in range(layers) if gk.is_full(m)]
        if tuple(idx_k_cache_all.shape) != (len(full), B * gk.BLOCK, 128):
            raise ValueError(f"idx_k_cache_all {tuple(idx_k_cache_all.shape)} is not [{len(full)}, {B * 32}, 128]")
        self.block = gk.BLOCK
        self.blocks_per_slot = B
        self.latent = [kv_cache_all[l].view(B * gk.BLOCK, 640) for l in range(L)]
        self.index = [idx_k_cache_all[f] for f in range(len(full))]
        self.index_layers = tuple(full)

    def item_lens(self) -> list:
        return [self.block * t.shape[1] * t.element_size() for t in self.latent + self.index]


def bind(pool, resident: dict, layers: int) -> GKStoreView:
    """Point the accounting pool's transfer regions at the slot caches (call before the KV manager registers)."""
    view = GKStoreView(resident["kv_cache_all"], resident["idx_k_cache_all"], layers)
    pool.hy4_store = view
    return view


# ---- the decode side of the push (HY4_GK_ADMIT=push) ---------------------------------------------------------------
_STATE = {"installed": False}
# callables run on this rank right before a new request's destination ids are handed out, i.e. before the prefill can
# start writing its rows into the slot (HY4_GK_QUEUE_DEPTH=2 registers one: a launch still in flight may hold rows of
# the request that just left that slot, and must have finished writing before the push lands there). Empty by default.
_BEFORE_TRANSFER = []


def before_transfer(fn) -> None:
    _BEFORE_TRANSFER.append(fn)

CP_PREFILL, TP_PREFILL = 16, 4  # the Hy4 TP4 x CP16 prefill: rank 4 c + t


def slot_of(req_pool_idx: int) -> int:
    """A request's slot: its request-pool row less SGLang's reserved row 0 (rows 1..16 at --max-running-requests 16),
    the same on every decode rank, known at prealloc before the transfer is asked for."""
    s = int(req_pool_idx) - 1
    if not 0 <= s < gk.SLOTS:
        raise RuntimeError(f"request-pool row {req_pool_idx} has no GK slot (rows 1..{gk.SLOTS}): launch the decode "
                           f"with --max-running-requests {gk.SLOTS}")
    return s


def destination_ids(slot: int, tokens: int, page: int, blocks_per_slot: int) -> "np.ndarray":
    """The ids a request's transfer writes: one a 512-token page k, q B + 4 k (spec M3)."""
    import numpy as np

    if page != 16 * gk.BLOCK:
        raise RuntimeError(f"the push places 512-token pages (16 blocks of 32), the decode runs --page-size {page}")
    pages = -(-int(tokens) // page)
    if 4 * pages > blocks_per_slot:
        raise RuntimeError(f"a {tokens}-token request needs {4 * pages} local blocks, a slot has {blocks_per_slot}")
    return (slot * blocks_per_slot + 4 * np.arange(pages)).astype(np.int32)


def prefill_sources(decode_rank: int, prefill_ranks: int = CP_PREFILL * TP_PREFILL) -> list:
    """The prefill ranks 4 c + t (c % 4 == this rank's CP position) a decode rank takes its rows from (spec M5)."""
    d = decode_rank % gk.CP
    return [r for r in range(prefill_ranks) if (r // TP_PREFILL) % gk.CP == d]


def load_frame():
    """The prefill agent's frame module (one definition of the fields), HY4_GK_FRAME (hy4pf/serve/frame.py)."""
    import importlib.util
    import os

    path = os.environ.get("HY4_GK_FRAME") or os.path.join(os.environ.get("HY4_WORK", "/mnt/nvme/work"), "hy4pf/serve/frame.py")
    if not os.path.exists(path):  # a node without the prefill agent's tree: the copy beside this package
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hy4cp_frame.py")
    spec = importlib.util.spec_from_file_location("hy4_cp_frame", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("hy4_cp_frame", mod)
    spec.loader.exec_module(mod)
    return mod


def install(blocks_per_slot: int, kv_scale: float) -> None:
    """Wrap upstream's NIXL decode (idempotent): the registration frame, the rank mapping, the destination ids."""
    if _STATE["installed"]:
        return
    import logging
    import sys

    from sglang.srt.disaggregation import decode as D
    from sglang.srt.disaggregation.common import conn as CC
    from sglang.srt.disaggregation.nixl import conn as C

    F = load_frame()

    log = logging.getLogger(__name__)
    orig_reg = C.NixlKVManager.build_receiver_registration_message
    orig_map = CC.CommonKVManager._resolve_rank_mapping
    orig_ids = D.DecodePreallocQueue._transfer_page_indices

    def build_receiver_registration_message(self, *args, **kwargs):
        rank = int(self.kv_args.engine_rank)
        fr = F.Hy4CpFrame.for_rank(rank, int(blocks_per_slot), float(kv_scale))
        return list(orig_reg(self, *args, **kwargs)) + [fr.to_bytes()]

    def _resolve_rank_mapping(self, info, *args, **kwargs):
        if self.disaggregation_mode.name != "DECODE":
            return orig_map(self, info, *args, **kwargs)
        rank = int(self.kv_args.engine_rank)
        if int(info.attn_tp_size) != CP_PREFILL * TP_PREFILL or int(info.pp_size) != 1:
            raise RuntimeError(f"the GK decode takes its KV from the Hy4 TP4 x CP16 prefill (64 ranks, PP 1), not "
                               f"attention TP {info.attn_tp_size} x PP {info.pp_size}")
        d = rank % gk.CP
        info.target_tp_rank = d
        info.target_tp_ranks = prefill_sources(rank, int(info.attn_tp_size))
        info.target_cp_ranks = [self.attn_cp_rank]
        info.target_pp_ranks = [0]
        info.required_dst_info_num = gk.SLOTS
        info.required_prefill_response_num = len(info.target_tp_ranks)
        return None

    def _transfer_page_indices(self, decode_req, kv_indices, page_size, *args, **kwargs):
        from sglang.srt.disaggregation.utils import pre_alloc_fill_len

        for fn in _BEFORE_TRANSFER:
            fn()
        req = decode_req.req
        tokens = len(kv_indices)
        if tokens != pre_alloc_fill_len(req):
            raise RuntimeError(f"the GK decode takes a request's whole prompt, request {req.rid} holds a decode prefix "
                               f"({tokens} of {pre_alloc_fill_len(req)}): no --disaggregation-decode-enable-radix-cache")
        return destination_ids(slot_of(req.kv.req_pool_idx), tokens, int(page_size), int(blocks_per_slot))

    C.NixlKVManager.build_receiver_registration_message = build_receiver_registration_message
    CC.CommonKVManager._resolve_rank_mapping = _resolve_rank_mapping
    D.DecodePreallocQueue._transfer_page_indices = _transfer_page_indices
    _STATE["installed"] = True
    log.info("Hy4 GK P3: NIXL decode receive side installed (B %d, kv_scale %g)", blocks_per_slot, kv_scale)


def release_store(store, graph=None) -> None:
    """Drop the CP64 store's own device tensors BEFORE the GK weights load (push admit never reads them; bind_store
    puts the slot caches' view in their place afterwards). Loading first and dropping after peaked at the resident
    set + the store (22.3 of 24 GiB a rank at CTX 262144), which no longer fits beside the SDK 2.34 runtime's own
    HBM use: the last 1.2 GiB weight allocation failed with NRT_RESOURCE."""
    store.latent = store.index = None
    if graph is not None:
        for layer in getattr(graph, "layers", []):
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                attn.cache = None
                attn.index_cache = None


def bind_store(store, resident: dict, layers: int, graph=None) -> GKStoreView:
    """Hy4's CP64 store (the accounting pool's hy4_store, the remap path's landing zone) becomes the slot caches' view
    in place: the pool then registers the GK caches with the KV manager, and the store's own tensors are dropped -
    also from the Hy4 graph's layers (bind_store left them on attn.cache / attn.index_cache), so their HBM is freed
    (1.2 GiB a rank at --max-total-tokens 1.5M)."""
    view = GKStoreView(resident["kv_cache_all"], resident["idx_k_cache_all"], layers)
    store.latent, store.index, store.index_layers, store.block = view.latent, view.index, view.index_layers, view.block
    if graph is not None:
        for layer in getattr(graph, "layers", []):
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                attn.cache = None
                attn.index_cache = None
    return view
