"""The registration frame a GK decode rank sends the Hy4 TP4 x CP16 prefill (one frame trailing upstream's frames).

Wire: TAG + JSON of Hy4CpFrame's fields (version first). Both sides import this module (or a copy of it), so the
fields are named once. The prefill refuses a decode rank whose frame differs from what it places for (``problems``)."""
from __future__ import annotations

import dataclasses
import json

TAG = b"HY4GK_KV="
VERSION = 1
LATENT_FORMAT = "gk-latent-640-v1"      # 64 bf16 k_pe / kv_scale (Hy4 halves order), 512 e4m3 latent / kv_scale
INDEX_FORMAT = "gk-index-bf16-perm-v1"  # 128 bf16, the kernel's rotated order = Hy4 channels [64..127, 0..63]
FULL_LAYERS = tuple(m for m in range(78) if max(m - 1, 0) % 4 == 0)


@dataclasses.dataclass(frozen=True)
class Hy4CpFrame:
    version: int
    rank: int            # this decode rank (its NIXL engine rank)
    slot: int            # the slot it serves: rank // cp_degree
    cp: int              # its CP position: rank % cp_degree
    ranks: int           # 64
    slots: int           # 16
    cp_degree: int       # 4
    block: int           # 32 tokens
    blocks_per_slot: int  # B = CTX / 128: a slot's local blocks on each of its ranks
    kv_scale: float      # 0.125
    layers: int          # 78, latent regions in model order
    full_layers: tuple   # index regions, in this order
    latent_item: int     # 20480
    index_item: int      # 8192
    latent_format: str
    index_format: str

    def to_bytes(self) -> bytes:
        d = dataclasses.asdict(self)
        d["full_layers"] = list(self.full_layers)
        return TAG + json.dumps(d, separators=(",", ":")).encode("ascii")

    @classmethod
    def parse(cls, payload: bytes) -> "Hy4CpFrame":
        """From the bytes after TAG."""
        d = json.loads(bytes(payload).decode("ascii"))
        if d.get("version") != VERSION:
            raise ValueError(f"its Hy4 GK frame is version {d.get('version')}; this prefill reads version {VERSION}")
        names = {f.name for f in dataclasses.fields(cls)}
        if set(d) != names:
            raise ValueError(f"its Hy4 GK frame has fields {sorted(set(d) ^ names)} unlike version {VERSION}")
        d["full_layers"] = tuple(d["full_layers"])
        return cls(**d)

    @classmethod
    def for_rank(cls, rank: int, blocks_per_slot: int, kv_scale: float = 0.125) -> "Hy4CpFrame":
        """The frame the GK decode rank ``rank`` sends (16 slots x CP4 on 64 ranks)."""
        return cls(VERSION, rank, rank // 4, rank % 4, 64, 16, 4, 32, blocks_per_slot, kv_scale, 78, FULL_LAYERS,
                   20480, 8192, LATENT_FORMAT, INDEX_FORMAT)


def find(frames) -> bytes | None:
    """The payload of the last Hy4 GK frame among ``frames`` (bytes-like), None without one."""
    hits = [bytes(f) for f in frames if bytes(f).startswith(TAG)]
    return hits[-1][len(TAG):] if hits else None


def problems(frame: Hy4CpFrame, peer_rank: int, kv_scale: float, registered_slots=None) -> list:
    """Why this prefill cannot place its KV for ``frame`` (a decode rank registered as NIXL rank ``peer_rank``)."""
    out = []
    want = Hy4CpFrame.for_rank(frame.rank, frame.blocks_per_slot, kv_scale)
    for f in dataclasses.fields(Hy4CpFrame):
        a, b = getattr(frame, f.name), getattr(want, f.name)
        if a != b:
            out.append(f"{f.name} {a!r}, this prefill places for {b!r}")
    if frame.rank != int(peer_rank):
        out.append(f"its frame says rank {frame.rank}, its registration NIXL rank {peer_rank}")
    if frame.blocks_per_slot % 4:
        out.append(f"{frame.blocks_per_slot} blocks a slot: not a whole number of 512-token pages (4 blocks a rank)")
    if registered_slots is not None and int(registered_slots) != frame.blocks_per_slot:
        out.append(f"it registers {registered_slots} items a region, its frame {frame.blocks_per_slot} blocks a slot")
    return out
