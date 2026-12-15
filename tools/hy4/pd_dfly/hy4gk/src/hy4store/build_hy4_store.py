# SPDX-License-Identifier: Apache-2.0
"""Offline builder of the Hy4 one-node gigakernel weight store (64 LNC2 ranks, CP4).

    python -m hy4store.build_hy4_store --checkpoint /mnt/nvme/models/Hy4-FP8-text \\
        --out /mnt/nvme/work/hy4gk/store1n [--layers a:b] [--ranks r0,r1] [--no-head] [--workers N]

The kernel point is the megakernel's frozen one-node default (``lnc2_token_topology(64)``,
``topology.World(1, CP4)``): ``T_shard 2``, CP4, token group 4, ``head_shard 1``, key size 4,
o_proj TP16, EP64 with 4 whole routed experts a rank (experts ``4r .. 4r + 3``), the shared
expert TP8 as one sub-expert of 256 intermediate columns, the dense MLP TP8.

LAYOUT (:mod:`.store`'s): ``<out>/store_config.json`` (the stamp, with a per-file ``spec``) and
``<out>/rank{r:02d}/<name>.npy`` (bf16 kept as ``<u2``). Kernel rank ``r`` is store rank ``r``.
Stack axes: ``layer`` holds every layer of the window; ``sparse`` holds every layer of the
window too, zeros at dense layers (the kernel takes the compact sparse axis, so a loader
slices the dense layers off, as :mod:`.store` does for GLM); ``indexer`` holds the full-indexer
layers of the window, compact; ``dense`` the dense layers of the window. A ``--layers`` window
is stamped (``layer_window``); a store of every layer has ``layer_window = [0, 78]``.

THE SHARDS. Every GLM tensor is cut by :mod:`.weights` (``attention_layer``, ``indexer_layer``,
``dense_layer``, ``router_layer``, ``BlockFp8Emitter``) at the one-node query group of 4
(``weights.query_shards(4)``). The reader hands them Hy4's tensors: a compressed-tensors
block-FP8 weight is ``<key>`` e4m3fn ``[out, in]`` times ``<key>_scale`` fp32 ``[out/128, in/128]``
(a multiplier, ``sglang_neuron/models/hy4/weights.py dequant``); non-expert FP8 weights (o_proj,
linear_gate) are dequantized in fp32 and cast once to bf16; routed experts keep their bytes and
scales (re-encoded for Trn2 by ``weights.trn2_block_fp8``). Hy4 adds:

* ``gate_w_all`` [L, 6144, 4 * 256] bf16: ``linear_gate`` rows of the rank's 4 o_proj heads
  (o_proj block position ``r % 16``), transposed: the kernel's ``gate_w`` [H, nh_out v_head_dim].
* ``sinks_all`` [L, 1, 4] fp32: ``learnable_sink_param`` of the same 4 heads (``sinks`` [1, nh_out]).
* ``hc_{attn,mlp}_fn_all`` [L, 8, 24576] fp32 and ``hc_{attn,mlp}_affine_all`` [L, 2, 8] fp32: the
  layer's iHC mixers, replicated: ``fn`` as stored and ``[scale row; base row]`` with the scale
  expanded per mixing row (``model.HyperConnection.affine``, what ``nkilib/.../hy4_hc.py`` takes).
* head files: ``embed_tokens_w`` [V / 4, H] (query-group vocab shard), ``lm_head_w_t`` [H, V / 64]
  (node-local), ``model_norm_w`` [1, H], ``hc_head_fn`` [4, 24576] fp32, ``hc_head_affine`` [2, 4].

ROPE. The kernel's MLA RoPE reads interleaved pairs ``(2i, 2i+1)`` at frequency ``i``
(``mla_proj_torch._rope_hf_halfsplit``). Hy4's checkpoint MLA is interleaved too: its loader
reorders the rope rows to halves (``weights.rope_halves``) before ``model.rotate`` rotates
halves, which is the same rotation. So q_b / kv_a need NO permutation (:data:`MLA_ROPE_PERM` is
the identity). The kernel's indexer rotates the LEADING 64 of each 128-channel head as
interleaved pairs (``indexer_torch._rope_leading``); Hy4's rotates the TRAILING 64 as halves
(``model.index_project``). :func:`indexer_rope_perm` reorders each head's channels to
``[64, 96, 65, 97, ..., 95, 127, 0 .. 63]`` on ``indexer.wq_b`` rows, ``indexer.wk`` rows and
``k_norm`` weight / bias (the LayerNorm is permutation-equivariant). The kernel then rotates the
same pairs at the same frequencies; its q and k are one common permutation of Hy4's, so every
score is Hy4's. ``/mnt/nvme/work/hy4gk/verify_hy4_store.py`` checks both numerically.

NOT KERNEL-COMPATIBLE YET (the kernel's frozen GLM constants): the dense width (2304 here, the
kernel's ``DENSE_INTERMEDIATE`` 1536), the dense count (layer 0 only, the kernel's
``FIRST_DENSE_LAYERS`` 3), the full-indexer schedule (0, 1, 5, 9, ..., 77; the kernel's
0, 1, 2, 6, ..., 74) and the vocabulary (120832). The stamp records each.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import weights as W
from .topology import (
    CP4,
    HIDDEN,
    IDX_HEAD_DIM,
    IDX_N_HEADS,
    IDX_ROPE_DIM,
    KV_LORA_RANK,
    NODE_RANKS,
    NUM_EXPERTS,
    NUM_HEADS,
    OPROJ_TP,
    Q_LORA_RANK,
    QK_NOPE_HEAD_DIM,
    QK_ROPE_HEAD_DIM,
    ROUTED_INTERMEDIATE,
    SHARED_INTERMEDIATE,
    TP_SIZE,
    V_HEAD_DIM,
    RankCoords,
    World,
)

FORMAT_ID = "hy4-1node-cp4-blockfp8"
WORLD = World(1, CP4)
STAMP = "store_config.json"
NUM_LAYERS = 78
HC_MULT = 4
HC_ROWS = 2 * HC_MULT
HC_WIDTH = HC_MULT * HIDDEN
OPROJ_HEADS = NUM_HEADS // OPROJ_TP
# The id of the store layout: the kernel-library commit the layout was first cut for. A stamp field only (the
# measured stores' stamps, docs/store78*_store_config.json, carry it); nothing reads the library at that commit.
STORE_LAYOUT_ID = "4837cd34a2b27cf3854b8bdcbb7b97df50ec8e8d"

BF16, FP32, U8 = "bfloat16", "float32", "uint8"
_NP = {BF16: np.dtype("<u2"), FP32: np.dtype("<f4"), U8: np.dtype("|u1")}

MLA_ROPE_PERM = torch.arange(QK_ROPE_HEAD_DIM)
"""Store-time order of the MLA rope channels: the identity (module docstring, ROPE)."""


def indexer_rope_perm(head_dim: int = IDX_HEAD_DIM, rope: int = IDX_ROPE_DIM) -> torch.Tensor:
    """Channel ``c`` of a stored indexer head is Hy4 channel ``perm[c]``: the kernel's leading
    interleaved pair ``(2j, 2j + 1)`` is Hy4's trailing half pair ``(nope + j, nope + rope/2 + j)``,
    then Hy4's ``nope`` leading channels pass through."""
    nope, half = head_dim - rope, rope // 2
    pairs = torch.stack((nope + torch.arange(half), nope + half + torch.arange(half)), dim=1).reshape(-1)
    return torch.cat((pairs, torch.arange(nope)))


# ---- the Hy4 checkpoint -------------------------------------------------------------------------


class Hy4Config:
    """The fields of the checkpoint's config.json the store depends on, checked against the kernel."""

    def __init__(self, checkpoint: Path):
        cfg = json.loads((checkpoint / "config.json").read_text())
        expect = {
            "hidden_size": HIDDEN, "num_attention_heads": NUM_HEADS, "q_lora_rank": Q_LORA_RANK,
            "kv_lora_rank": KV_LORA_RANK, "qk_nope_head_dim": QK_NOPE_HEAD_DIM,
            "qk_rope_head_dim": QK_ROPE_HEAD_DIM, "v_head_dim": V_HEAD_DIM, "index_n_heads": IDX_N_HEADS,
            "index_head_dim": IDX_HEAD_DIM, "n_routed_experts": NUM_EXPERTS,
            "moe_intermediate_size": ROUTED_INTERMEDIATE, "n_shared_experts": 1, "hc_mult": HC_MULT,
            "num_hidden_layers": NUM_LAYERS,
        }
        wrong = {k: (cfg.get(k), v) for k, v in expect.items() if cfg.get(k) != v}
        if wrong:
            raise ValueError(f"{checkpoint}: config disagrees with the kernel point (checkpoint, kernel): {wrong}")
        self.raw = cfg
        self.full = tuple(t == "full" for t in cfg["indexer_types"])
        self.dense = tuple(t == "dense" for t in cfg["mlp_layer_types"])
        self.intermediate = cfg["intermediate_size"]
        if self.intermediate % TP_SIZE:
            raise ValueError(f"dense intermediate {self.intermediate} does not shard over TP{TP_SIZE}")
        self.dense_intermediate = self.intermediate // TP_SIZE
        self.vocab = cfg["vocab_size"]
        self.full_layers = tuple(i for i, f in enumerate(self.full) if f)
        self.dense_layers = tuple(i for i, d in enumerate(self.dense) if d)


class Checkpoint:
    """Lazy safetensors reads by key, the file handles kept open."""

    def __init__(self, path: Path):
        from safetensors import safe_open

        self._open = safe_open
        self.path = path
        self.index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        self._files: dict[str, object] = {}

    def __contains__(self, key: str) -> bool:
        return key in self.index

    def get(self, key: str) -> torch.Tensor:
        name = self.index[key]
        handle = self._files.get(name)
        if handle is None:
            handle = self._files[name] = self._open(str(self.path / name), "pt")
        return handle.get_tensor(key)


_EXPERT = re.compile(r"\.mlp\.experts\.\d+\.")


class LayerReader:
    """The :data:`.weights.Reader` the GLM shard functions read Hy4 through, caching one layer.

    * ``<key>_scale_inv`` (the GLM name) reads Hy4's ``<key>_scale`` (the same multiplier).
    * A routed-expert weight is its raw bytes (the expert emitter re-encodes them).
    * Any other block-FP8 weight is dequantized in fp32 (``w * s`` per 128x128 block), so
      :func:`.weights._value` takes it as is and casts it once to bf16.
    """

    def __init__(self, ckpt: Checkpoint):
        self.ckpt = ckpt
        self.cache: dict[str, torch.Tensor] = {}

    def clear(self) -> None:
        self.cache.clear()

    def __call__(self, key: str) -> torch.Tensor:
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        if key.endswith(W.SCALE_SUFFIX):
            value = self.ckpt.get(key[: -len(W.SCALE_SUFFIX)] + "_scale")
        else:
            value = self.ckpt.get(key)
            if value.dtype == torch.float8_e4m3fn and not _EXPERT.search(key):
                scale = self.ckpt.get(key + "_scale").to(torch.float32)
                value = value.to(torch.float32) * W._block_grid(scale, *value.shape)
        self.cache[key] = value
        return value


# ---- Hy4 shards ---------------------------------------------------------------------------------


def quantize_block_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A bf16 [out, in] weight as Trn2 block FP8: ``(e4m3fn payload, fp32 [out/128, in/128] scales)``
    with ``scale = block amax / 240``, so every payload value is at most 240 (Trn2's E4M3 range)."""
    rows, cols = weight.shape
    b = W.FP8_BLOCK
    blocks = weight.to(torch.float32).reshape(rows // b, b, cols // b, b)
    amax = blocks.abs().amax(dim=(1, 3))
    scale = torch.where(amax > 0, amax / W.TRN2_E4M3_MAX, torch.ones_like(amax))
    payload = (blocks / scale[:, None, :, None]).clamp(-W.TRN2_E4M3_MAX, W.TRN2_E4M3_MAX)
    return payload.to(torch.float8_e4m3fn).reshape(rows, cols), scale.contiguous()


class Hy4OneNodeEmitter(W.BlockFp8Emitter):
    """One-node experts: the 4 whole routed experts ``4r .. 4r+3`` in the checkpoint's block FP8
    (re-encoded for Trn2), and the TP8 shard ``r % 8`` of the bf16 shared expert, quantized to
    block FP8 (:func:`quantize_block_fp8`), as one sub-expert."""

    format_id = FORMAT_ID

    def _quantized(self, read, key, rows=slice(None), cols=slice(None)):
        return W.trn2_block_fp8(*quantize_block_fp8(read(key)[rows, cols]))

    def expert_layer(self, read, prefix, coords: RankCoords):
        gate_up, gate_up_s, down, down_s = [], [], [], []
        for expert in coords.experts:
            w, s = self._gate_up(read, f"{prefix}mlp.experts.{expert}.")
            gate_up.append(w)
            gate_up_s.append(s)
            w, s = self._down(read, f"{prefix}mlp.experts.{expert}.")
            down.append(w)
            down_s.append(s)
        tp = coords.tp_rank
        shard = slice(tp * SHARED_INTERMEDIATE, (tp + 1) * SHARED_INTERMEDIATE)
        shared = prefix + "mlp.shared_experts."
        g, gs = self._quantized(read, shared + "gate_proj.weight", rows=shard)
        u, us = self._quantized(read, shared + "up_proj.weight", rows=shard)
        d, ds = self._quantized(read, shared + "down_proj.weight", cols=shard)
        return {
            "routed_gate_up_weights": torch.stack(gate_up),
            "routed_gate_up_weights_scale": torch.stack(gate_up_s),
            "routed_down_weights": torch.stack(down),
            "routed_down_weights_scale": torch.stack(down_s),
            "shared_gate_up_weights": torch.stack((g.T, u.T), dim=1).contiguous().unsqueeze(0),
            "shared_gate_up_weights_scale": torch.stack((gs, us)).unsqueeze(0),
            "shared_down_weights": d.T.contiguous().unsqueeze(0),
            "shared_down_weights_scale": ds.unsqueeze(0),
        }


W.EMITTERS[FORMAT_ID] = Hy4OneNodeEmitter()


def _affine(scale: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """``[2, R]`` fp32: each mixing row's scale (``scale[0]`` for the first ``hc_mult`` rows,
    ``scale[-1]`` for the rest) and its base (``model.HyperConnection.affine``)."""
    rows = base.numel()
    n = HC_MULT
    s = scale.to(torch.float32)
    expanded = torch.cat((s[0].expand(n), s[-1].expand(rows - n))) if rows == 2 * n else s[0].expand(rows)
    return torch.stack((expanded, base.to(torch.float32))).contiguous()


def hy4_attention_extras(read, prefix: str, coords: RankCoords) -> dict[str, torch.Tensor]:
    """The output gate and the sinks of the rank's o_proj heads, and the layer's iHC mixers."""
    d = coords.oproj_position
    width = OPROJ_HEADS * V_HEAD_DIM
    gate = W._value(read, prefix + "self_attn.linear_gate.weight")  # [heads v, H]
    sinks = read(prefix + "self_attn.learnable_sink_param").to(torch.float32)
    out = {
        "gate_w": W._bf16(gate[d * width : (d + 1) * width].T),
        "sinks": W._fp32(sinks[d * OPROJ_HEADS : (d + 1) * OPROJ_HEADS].reshape(1, OPROJ_HEADS)),
    }
    for hc, name in (("hc_attn", "hc_attn_layer"), ("hc_mlp", "hc_mlp_layer")):
        src = f"{prefix}{name}.hc_pre."
        out[f"{hc}_fn"] = W._fp32(read(src + "hc_fn"))
        out[f"{hc}_affine"] = _affine(read(src + "hc_scale"), read(src + "hc_base"))
    return out


def hy4_indexer(read: LayerReader, prefix: str, coords: RankCoords) -> dict[str, torch.Tensor]:
    """:func:`.weights.indexer_layer` over the rope-permuted indexer (:func:`indexer_rope_perm`).

    The permuted tensors are cached in the layer reader under ``<key>#rope`` and handed to
    ``indexer_layer`` through a wrapping reader, so no other consumer sees them permuted."""
    ix = prefix + "self_attn.indexer."
    perm = indexer_rope_perm()
    permuted = {}
    for name in ("wq_b.weight", "wk.weight", "k_norm.weight", "k_norm.bias"):
        key = ix + name
        hit = read.cache.get(key + "#rope")
        if hit is None:
            value = W._value(read, key)
            if name == "wq_b.weight":
                hit = value.reshape(IDX_N_HEADS, IDX_HEAD_DIM, -1)[:, perm].reshape(value.shape)
            else:
                hit = value[perm]
            read.cache[key + "#rope"] = hit
        permuted[key] = hit
    return W.indexer_layer(lambda key: permuted[key] if key in permuted else read(key), prefix, coords)


def hy4_head(read, coords: RankCoords, vocab: int) -> dict[str, torch.Tensor]:
    """Embedding (query-group vocab shard), node-local lm_head shard, the final norm, the head iHC."""
    qg = coords.world.query_group
    if vocab % qg or vocab % NODE_RANKS:
        raise ValueError(f"vocab {vocab} does not shard over {qg} and {NODE_RANKS}")
    e, h = vocab // qg, vocab // NODE_RANKS
    p, n = coords.query_position, coords.node_rank
    return {
        "embed_tokens_w": W._bf16(read("model.embed_tokens.weight")[p * e : (p + 1) * e]),
        "lm_head_w_t": W._bf16(read("lm_head.weight")[n * h : (n + 1) * h].T),
        "model_norm_w": W._bf16(read("model.norm.weight").reshape(1, HIDDEN)),
        "hc_head_fn": W._fp32(read("model.hc_head.hc_head_fn")),
        "hc_head_affine": _affine(read("model.hc_head.hc_head_scale"), read("model.hc_head.hc_head_base")),
    }


# ---- the ABI of one rank's store ----------------------------------------------------------------


def layer_specs(cfg: Hy4Config) -> dict[str, tuple[str, str, tuple[int, ...]]]:
    """``file name -> (axis kind, logical dtype, per-layer shape)`` of one one-node rank.

    The widths are the kernel's ``_validate_frozen_tensor_abi`` at ``ep_size = 64`` (token group
    ``cp_degree * head_shard = 4``), plus Hy4's tensors; ``verify_hy4_store.py`` re-checks them by
    calling the kernel's validator.
    """
    qs = W.query_shards(WORLD.query_group)
    di = cfg.dense_intermediate
    local, si = WORLD.local_experts, SHARED_INTERMEDIATE
    ri, b = ROUTED_INTERMEDIATE, W.FP8_BLOCK
    layer = {
        "input_norm_w": (BF16, (1, HIDDEN)),
        "wq_a": (BF16, (HIDDEN, qs["q_lora"])),
        "wkv_a": (BF16, (HIDDEN, qs["kv_row"])),
        "q_norm_w": (FP32, (1, Q_LORA_RANK)),
        "kv_norm_w": (FP32, (1, KV_LORA_RANK)),
        "wq_b": (BF16, (Q_LORA_RANK, qs["wq_b"])),
        "q_absorb_w": (BF16, (qs["heads"], QK_NOPE_HEAD_DIM, KV_LORA_RANK)),
        "out_absorb_w": (BF16, (KV_LORA_RANK, OPROJ_HEADS, V_HEAD_DIM)),
        "o_proj_w": (BF16, (OPROJ_HEADS * V_HEAD_DIM, HIDDEN)),
        "gate_w": (BF16, (HIDDEN, OPROJ_HEADS * V_HEAD_DIM)),
        "sinks": (FP32, (1, OPROJ_HEADS)),
        "hc_attn_fn": (FP32, (HC_ROWS, HC_WIDTH)),
        "hc_attn_affine": (FP32, (2, HC_ROWS)),
        "hc_mlp_fn": (FP32, (HC_ROWS, HC_WIDTH)),
        "hc_mlp_affine": (FP32, (2, HC_ROWS)),
    }
    sparse = {
        "gamma": (BF16, (1, HIDDEN)),
        "router_weights": (BF16, (HIDDEN, NUM_EXPERTS)),
        "router_bias": (FP32, (1, NUM_EXPERTS)),
        "routed_gate_up_weights": (U8, (local, HIDDEN, 2, ri)),
        "routed_gate_up_weights_scale": (FP32, (local, 2, ri // b, HIDDEN // b)),
        "routed_down_weights": (U8, (local, ri, HIDDEN)),
        "routed_down_weights_scale": (FP32, (local, HIDDEN // b, ri // b)),
        "shared_gate_up_weights": (U8, (WORLD.shared_experts, HIDDEN, 2, si)),
        "shared_gate_up_weights_scale": (FP32, (WORLD.shared_experts, 2, si // b, HIDDEN // b)),
        "shared_down_weights": (U8, (WORLD.shared_experts, si, HIDDEN)),
        "shared_down_weights_scale": (FP32, (WORLD.shared_experts, HIDDEN // b, si // b)),
    }
    indexer = {
        "idx_wq_b": (BF16, (Q_LORA_RANK, qs["idx_q"])),
        "idx_wk": (BF16, (HIDDEN, IDX_HEAD_DIM)),
        "idx_k_norm_w": (FP32, (1, IDX_HEAD_DIM)),
        "idx_k_norm_b": (FP32, (1, IDX_HEAD_DIM)),
        "idx_weights_proj": (BF16, (HIDDEN, IDX_N_HEADS)),
    }
    dense = {
        "dense_gamma": (BF16, (1, HIDDEN)),
        "dense_gate_weights": (BF16, (HIDDEN, di)),
        "dense_up_weights": (BF16, (HIDDEN, di)),
        "dense_down_weights": (BF16, (di, HIDDEN)),
    }
    out = {}
    for kind, group in (("layer", layer), ("sparse", sparse), ("indexer", indexer), ("dense", dense)):
        for name, (dtype, shape) in group.items():
            out[f"{name}_all"] = (kind, dtype, shape)
    return out


def head_specs(cfg: Hy4Config) -> dict[str, tuple[str, tuple[int, ...]]]:
    return {
        "embed_tokens_w": (BF16, (cfg.vocab // WORLD.query_group, HIDDEN)),
        "lm_head_w_t": (BF16, (HIDDEN, cfg.vocab // NODE_RANKS)),
        "model_norm_w": (BF16, (1, HIDDEN)),
        "hc_head_fn": (FP32, (HC_MULT, HC_WIDTH)),
        "hc_head_affine": (FP32, (2, HC_MULT)),
    }


def window_axes(cfg: Hy4Config, start: int, stop: int) -> dict[str, list[int]]:
    """The model layers on each stack axis of a ``[start, stop)`` window (module docstring)."""
    layers = list(range(start, stop))
    return {
        "layer": layers,
        "sparse": layers,
        "indexer": [i for i in layers if cfg.full[i]],
        "dense": [i for i in layers if cfg.dense[i]],
    }


def store_spec(cfg: Hy4Config, start: int, stop: int, head: bool) -> dict[str, tuple[str, tuple[int, ...]]]:
    """``file -> (logical dtype, full shape)`` of one rank of a ``[start, stop)`` window store."""
    axes = window_axes(cfg, start, stop)
    spec = {
        name: (dtype, (len(axes[kind]), *shape))
        for name, (kind, dtype, shape) in layer_specs(cfg).items()
        if axes[kind]
    }
    if head:
        spec.update(head_specs(cfg))
    return spec


# ---- writing ------------------------------------------------------------------------------------


def _as_numpy(t: torch.Tensor, dtype: str) -> np.ndarray:
    t = t.contiguous()
    if dtype == BF16:
        if t.dtype != torch.bfloat16:
            raise TypeError(f"expected bf16, got {t.dtype}")
        return t.view(torch.int16).numpy().view(np.uint16)
    want = {FP32: torch.float32, U8: torch.uint8}[dtype]
    if t.dtype != want:
        raise TypeError(f"expected {want}, got {t.dtype}")
    return t.numpy()


class RankWriter:
    """One rank's ``.npy`` memmaps, created at their full window shape (zeros until written)."""

    def __init__(self, root: Path, rank: int, spec: dict):
        self.dir = root / f"rank{rank:02d}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.spec = spec
        self.maps: dict[str, np.memmap] = {}

    def _map(self, name: str) -> np.memmap:
        m = self.maps.get(name)
        if m is None:
            dtype, shape = self.spec[name]
            m = self.maps[name] = np.lib.format.open_memmap(
                self.dir / f"{name}.npy", mode="w+", dtype=_NP[dtype], shape=shape
            )
        return m

    def put(self, name: str, index: int | None, tensor: torch.Tensor) -> None:
        dtype, shape = self.spec[name]
        want = shape[1:] if index is not None else shape
        if tuple(tensor.shape) != tuple(want):
            raise ValueError(f"{self.dir.name}/{name}: built {tuple(tensor.shape)}, the ABI needs {tuple(want)}")
        m = self._map(name)
        if index is None:
            m[...] = _as_numpy(tensor, dtype)
        else:
            m[index] = _as_numpy(tensor, dtype)

    def touch_all(self) -> None:
        """Create every file (a stack whose window entries are all zeros, e.g. ``sparse`` at a dense layer)."""
        for name in self.spec:
            self._map(name)

    def close(self) -> None:
        for m in self.maps.values():
            m.flush()
        self.maps.clear()


def build_layer(read: LayerReader, cfg: Hy4Config, layer: int, coords: RankCoords) -> dict[str, dict]:
    """``{axis kind: {abi name: tensor}}`` of one layer on one rank."""
    prefix = f"model.layers.{layer}."
    attn = W.attention_layer(read, prefix, coords)
    gamma = attn.pop("gamma")
    out = {"layer": {**attn, **hy4_attention_extras(read, prefix, coords)}, "sparse": {}, "indexer": {}, "dense": {}}
    if cfg.full[layer]:
        out["indexer"] = hy4_indexer(read, prefix, coords)
    if cfg.dense[layer]:
        out["dense"] = W.dense_layer(read, prefix, coords, intermediate=cfg.dense_intermediate)
    else:
        out["sparse"] = {"gamma": gamma, **W.router_layer(read, prefix), **W.EMITTERS[FORMAT_ID].expert_layer(read, prefix, coords)}
    return out


def stamp(cfg: Hy4Config, checkpoint: Path, start: int, stop: int, ranks: list[int], head: bool, spec: dict) -> dict:
    axes = window_axes(cfg, start, stop)
    return {
        "format": FORMAT_ID,
        "checkpoint": str(checkpoint),
        "kernel_commit": STORE_LAYOUT_ID,
        "model": cfg.raw.get("model_type"),
        "use_lnc2": True,
        "nodes": WORLD.nodes,
        "ranks": WORLD.ranks,
        "cp_degree": WORLD.cp_degree,
        "t_shard": WORLD.t_shard,
        "token_shard": WORLD.token_shard,
        "query_group": WORLD.query_group,
        "head_shard": WORLD.head_shard,
        "key_size": WORLD.key_size,
        "oproj_tp": OPROJ_TP,
        "ep": WORLD.ranks,
        "local_experts": WORLD.local_experts,
        "tp": TP_SIZE,
        "shared_experts": WORLD.shared_experts,
        "shared_intermediate": SHARED_INTERMEDIATE,
        "dense_intermediate": cfg.dense_intermediate,
        "vocab": cfg.vocab,
        "layers": NUM_LAYERS,
        "layer_window": [start, stop],
        "built_ranks": ranks,
        "complete": start == 0 and stop == NUM_LAYERS and ranks == list(range(WORLD.ranks)) and head,
        "dense_layers": list(cfg.dense_layers),
        "full_layers": list(cfg.full_layers),
        "axes": {
            "layer": axes["layer"],
            "sparse": axes["sparse"],
            "sparse_note": "every window layer; zeros at dense layers (the kernel takes the compact sparse axis)",
            "indexer": axes["indexer"],
            "dense": axes["dense"],
        },
        "rope": {
            "mla": "identity: the checkpoint's MLA rope rows are interleaved pairs, as the kernel reads",
            "indexer": "per head channels [64,96,65,97,...,95,127,0..63] on wq_b rows, wk rows, k_norm w/b",
            "rope_theta": cfg.raw.get("rope_parameters", {}).get("rope_theta", cfg.raw.get("rope_theta")),
        },
        "head": head,
        "spec": {name: {"dtype": dtype, "shape": list(shape)} for name, (dtype, shape) in spec.items()},
    }


def build(checkpoint: Path, out: Path, start: int, stop: int, ranks: list[int], head: bool, workers: int) -> dict:
    cfg = Hy4Config(checkpoint)
    ckpt = Checkpoint(checkpoint)
    spec = store_spec(cfg, start, stop, head)
    axes = window_axes(cfg, start, stop)
    position = {kind: {layer: i for i, layer in enumerate(ls)} for kind, ls in axes.items()}
    out.mkdir(parents=True, exist_ok=True)
    writers = {r: RankWriter(out, r, spec) for r in ranks}
    for w in writers.values():
        w.touch_all()
    read = LayerReader(ckpt)
    pool = ThreadPoolExecutor(max(1, workers))

    def one(layer, rank):
        built = build_layer(read, cfg, layer, WORLD.coords(rank))
        for kind, tensors in built.items():
            for name, t in tensors.items():
                writers[rank].put(f"{name}_all", position[kind][layer], t)

    for layer in range(start, stop):
        t0 = time.time()
        read.clear()
        # warm the shared (rank-independent) tensors once, then fan the ranks out
        one(layer, ranks[0])
        list(pool.map(lambda r: one(layer, r), ranks[1:]))
        print(f"layer {layer}: {len(ranks)} ranks in {time.time() - t0:.1f}s", flush=True)
    read.clear()
    if head:
        t0 = time.time()
        for r in ranks:
            for name, t in hy4_head(read, WORLD.coords(r), cfg.vocab).items():
                writers[r].put(name, None, t)
        print(f"head: {len(ranks)} ranks in {time.time() - t0:.1f}s", flush=True)
    for w in writers.values():
        w.close()
    st = stamp(cfg, checkpoint, start, stop, ranks, head, spec)
    (out / STAMP).write_text(json.dumps(st, indent=1))
    return st


def verify(out: Path) -> list[str]:
    """Every built rank's file headers against the stamp's spec; returns the problems."""
    st = json.loads((out / STAMP).read_text())
    if st.get("format") != FORMAT_ID:
        return [f"format {st.get('format')!r} is not {FORMAT_ID!r}"]
    problems = []
    for r in st["built_ranks"]:
        for name, entry in st["spec"].items():
            f = out / f"rank{r:02d}" / f"{name}.npy"
            if not f.is_file():
                problems.append(f"missing {f}")
                continue
            a = np.load(f, mmap_mode="r")
            if (a.dtype, tuple(a.shape)) != (_NP[entry["dtype"]], tuple(entry["shape"])):
                problems.append(f"{f}: {a.dtype} {a.shape}, spec {entry}")
    return problems


def _window(text: str | None) -> tuple[int, int]:
    if not text:
        return 0, NUM_LAYERS
    a, _, b = text.partition(":")
    start, stop = int(a or 0), int(b or NUM_LAYERS)
    if not 0 <= start < stop <= NUM_LAYERS:
        raise argparse.ArgumentTypeError(f"--layers must be a:b inside [0, {NUM_LAYERS}], got {text}")
    return start, stop


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", default=None, help="a:b model-layer window (default 0:78)")
    ap.add_argument("--ranks", default=None, help="comma-separated ranks (default 0..63)")
    ap.add_argument("--no-head", action="store_true", help="skip embed / lm_head / norm / head HC")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = ap.parse_args(argv)
    start, stop = _window(args.layers)
    ranks = sorted({int(r) for r in args.ranks.split(",")}) if args.ranks else list(range(WORLD.ranks))
    if any(not 0 <= r < WORLD.ranks for r in ranks):
        ap.error(f"ranks must be in [0, {WORLD.ranks})")
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // max(1, args.workers)))
    t0 = time.time()
    st = build(args.checkpoint, args.out, start, stop, ranks, not args.no_head, args.workers)
    problems = verify(args.out)
    print(f"wrote {args.out} ({len(st['spec'])} files x {len(ranks)} ranks) in {time.time() - t0:.0f}s; "
          f"header check: {'OK' if not problems else problems}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
