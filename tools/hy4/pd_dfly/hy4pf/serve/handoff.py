"""P3 send side: the Hy4 TP4 x CP16 prefill pushes each request's KV straight into the GK decode's slot caches over NIXL.

Sources (no hook): the runtime binds its own pool to the accounting pool's ``hy4_store`` (runtime.CPStoreView), so
upstream registers, per prefill rank, 78 latent regions of 5120 B items (a page's 8-row TP piece of its CP block) and 21
index regions of 8192 B items (a page's 32 keys), item i = SGLang page i on every rank.

Three wraps on upstream's NIXL prefill (``install``; outermost, after the platform's hooks):

* ``KVArgsRegisterInfo.from_zmq``: the decode rank's Hy4CpFrame (serve/frame.py) onto the peer.
* ``NixlKVManager._add_remote_peer``: refuse a peer that is not a GK decode rank this prefill places for
  (frame.problems plus the registered regions); then shift its latent region bases by this rank's piece, t * 5120,
  before upstream prepares the peer's dlist (decode stride 20480 / 8192, this rank's 5120 / 8192 transfer lengths).
* ``NixlKVManager.send_kvcache``: a chunk goes to the one decode rank holding this rank's blocks (slot q's rank at
  CP position c % 4); other peers get None. Its items come from placement.chunk_indices (the decode ids are one per 512-
  token page, q B + 4 k), as one prepared WRITE.

Completion, aux and status are upstream's. Not in v1: a decode prefix (radix on the decode), HiCache, MTP layers."""
from __future__ import annotations

import logging
import time

from . import frame as F
from . import placement as P

logger = logging.getLogger(__name__)
LATENT_ITEM, INDEX_ITEM = P.LAT_PIECE, P.IDX_BLOCK
_STATE = {"installed": False, "kv_scale": None}


def check_peer(mgr, info) -> F.Hy4CpFrame:
    """The peer's frame, or a raise naming every reason this prefill rank cannot send to it."""
    raw = getattr(info, "hy4_frame_raw", None)

    def refuse(why):
        raise RuntimeError(f"PD KV handoff to Hy4 GK decode peer {info.agent_name}: " + "; ".join(why))

    if raw is None:
        refuse([f"its registration has no {F.TAG.decode()} frame: not a Hy4 GK decode"])
    try:
        fr = F.Hy4CpFrame.parse(raw)
    except ValueError as error:
        refuse([str(error)])
    why = F.problems(fr, int(info.decode_tp_rank), _STATE["kv_scale"], info.dst_num_slots)
    n = P.N_LATENT + P.N_INDEX
    want_dst = [fr.latent_item] * P.N_LATENT + [fr.index_item] * P.N_INDEX
    if list(map(int, info.dst_kv_item_lens)) != want_dst:
        why.append(f"it registers {len(info.dst_kv_item_lens)} regions of {sorted(set(info.dst_kv_item_lens))} B, "
                   f"not {P.N_LATENT} x {fr.latent_item} then {P.N_INDEX} x {fr.index_item}")
    if info.dst_kv_layer_ids and list(info.dst_kv_layer_ids) != list(range(fr.layers)) + list(fr.full_layers):
        why.append("its regions' layer ids are not the 78 layers then the full layers")
    src = [int(v) for v in mgr.kv_args.kv_item_lens]
    if src != [LATENT_ITEM] * P.N_LATENT + [INDEX_ITEM] * P.N_INDEX:
        why.append(f"this prefill registered {len(src)} regions of {sorted(set(src))} B, not its CP pool's {n} "
                   "(the runtime's pool is not bound to the accounting pool)")
    if int(info.decode_tp_size) != fr.ranks:
        why.append(f"its server runs {info.decode_tp_size} ranks, its frame {fr.ranks}")
    if mgr.kv_args.state_types or info.dst_state_data_ptrs:
        why.append("state components on either side")
    if why:
        refuse(why)
    return fr


def stale_peers(mgr, info) -> list:
    """The registered peers a restarted decode rank replaces: the same endpoint and decode rank under another NIXL
    agent name (each decode process names its agents with a fresh uuid)."""
    key = (str(info.endpoint), int(info.decode_tp_rank))
    return [name for name, old in list(mgr.decode_kv_args_table.items())
            if name != info.agent_name and (str(old.endpoint), int(old.decode_tp_rank)) == key]


def drop_stale_peers(mgr, info) -> None:
    """A restarted decode rank's old registration: its prepared dlists released, its table entry, frame and NIXL remote
    agent removed, so no send or completion of the dead instance shares the new one's state (left in place, the
    dead agent's canceled operations failed the first transfers to the restarted decode)."""
    for name in stale_peers(mgr, info):
        for table in (mgr.prep_handles, getattr(mgr, "prep_handles_slice_dst", {}),
                      getattr(mgr, "_prepared_state_plans", {})):
            for key in [k for k in list(table) if k == name or str(k).startswith(name + ":")]:
                handle = table.pop(key, None)
                if table is mgr.prep_handles and handle is not None:
                    try:
                        mgr.agent.release_dlist_handle(handle)
                    except Exception as error:  # noqa: BLE001 - a handle NIXL already dropped with its agent
                        logger.warning("Hy4 P3: releasing stale peer %s's dlist: %s", name, error)
        mgr.decode_kv_args_table.pop(name, None)
        try:
            mgr.agent.remove_remote_agent(name)
        except Exception as error:  # noqa: BLE001 - NIXL invalidated it already (a remote disconnect)
            logger.warning("Hy4 P3: removing stale peer %s's NIXL agent: %s", name, error)
        logger.info("Hy4 P3: prefill rank %d dropped decode rank %d's old registration %s (the decode restarted, now "
                    "%s)", int(mgr.kv_args.engine_rank), int(info.decode_tp_rank), name, info.agent_name)


def install(kv_scale: float) -> None:
    """Wrap upstream's NIXL prefill (idempotent)."""
    if _STATE["installed"]:
        return
    from sglang.srt.disaggregation.nixl import conn as C

    _STATE["kv_scale"] = float(kv_scale)
    orig_from = C.KVArgsRegisterInfo.from_zmq  # bound to the class
    orig_add = C.NixlKVManager._add_remote_peer
    orig_send = C.NixlKVManager.send_kvcache

    def from_zmq(cls, msg, *args, **kwargs):
        info = orig_from(msg, *args, **kwargs)
        info.hy4_frame_raw = F.find(msg)
        return info

    def _add_remote_peer(self, info, *args, **kwargs):
        if info.agent_name in self.decode_kv_args_table:
            return orig_add(self, info, *args, **kwargs)
        info.hy4_frame = check_peer(self, info)
        drop_stale_peers(self, info)
        info.hy4_dst_kv_ptrs = list(info.dst_kv_ptrs)
        info.hy4_registered = time.time()
        rank = int(self.kv_args.engine_rank)
        info.dst_kv_ptrs = [int(p) + s for p, s in zip(info.dst_kv_ptrs, P.dst_ptr_shift(rank))]
        logger.info("Hy4 P3: prefill rank %d registers GK decode rank %d (slot %d, CP %d), latent piece at +%d",
                    rank, info.hy4_frame.rank, info.hy4_frame.slot, info.hy4_frame.cp, P.dst_ptr_shift(rank)[0])
        return orig_add(self, info, *args, **kwargs)

    def send_kvcache(self, peer_name, prefill_kv_indices, dst_kv_ptrs, dst_kv_indices, *args, **kwargs):
        info = self.decode_kv_args_table.get(peer_name)
        fr = getattr(info, "hy4_frame", None)
        if fr is None:
            raise RuntimeError(f"PD KV handoff to decode peer {peer_name}: not a registered Hy4 GK decode rank")
        plan = P.chunk_indices(int(self.kv_args.engine_rank), fr.rank, prefill_kv_indices, dst_kv_indices,
                               fr.blocks_per_slot, int(self._num_slots_src))
        if plan is None:
            return None
        if "" not in self.prep_handles or peer_name not in self.prep_handles:
            raise RuntimeError(f"PD KV handoff to Hy4 GK decode peer {peer_name}: its prepared dlist is gone")
        src, dst = plan
        if not getattr(info, "hy4_sent", False):
            info.hy4_sent = True  # each peer's first push: which registration the sends go to (decode restarts)
            logger.info("Hy4 P3: prefill rank %d first push to GK decode rank %d (agent %s, registered %.0f s ago)",
                        int(self.kv_args.engine_rank), fr.rank, peer_name,
                        time.time() - getattr(info, "hy4_registered", time.time()))
        handle = self.agent.make_prepped_xfer("WRITE", self.prep_handles[""], src, self.prep_handles[peer_name], dst)
        if not handle:
            raise Exception("KVSender failed to create prepped transfer")
        self._post_xfer(handle, "KVSender failed to post prepped transfer")
        return handle

    C.KVArgsRegisterInfo.from_zmq = classmethod(from_zmq)
    C.NixlKVManager._add_remote_peer = _add_remote_peer
    C.NixlKVManager.send_kvcache = send_kvcache
    _STATE["installed"] = True
    logger.info("Hy4 P3: NIXL prefill send side installed (kv_scale %g)", kv_scale)
