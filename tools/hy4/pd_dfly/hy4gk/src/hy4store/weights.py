# SPDX-License-Identifier: Apache-2.0
"""Checkpoint -> per-rank gigakernel weight shards, as pure functions (the OFFLINE side).

Nothing at serving time imports this: a server reads a stamped store (:mod:`.store`).
This module is what an offline builder calls to produce one, so the sharding rules
live next to the ABI they must satisfy.

Each function takes one layer's checkpoint tensors (HF ``[out, in]`` layout) through a
``Reader`` and returns ``{abi_name: tensor}`` for one rank, in the kernel's ``[in, out]``
layout. Transcribed from the kernel's validated store builder
(``build_sharded_store_trn2_fp8.py``: ``_write_attention_weights``, ``_write_indexer``,
``_write_dense_mlp``, ``_write_sparse_experts``, ``_write_mtp_head``).

The shards are a STORE rank's: the two-node CP8 layout (``topology.STORE_RANKS``), which
the two-node kernel reads as it is and the four-node kernel reads per node pair (:mod:`.store`).
Pass the coordinates of a store rank: ``topology.STORE_WORLD.coords(r)``. Every attention, expert and TP8
shard of store rank ``r`` is the one LNC1 rank ``r`` holds (the KNKL CP8 store is
literally a view of the LNC1 store); only ``lm_head`` differs, being node-local
(``V / 64``, slice ``r % 64``). The traps it encodes:

* ``wkv_a`` puts the 64 k_pe columns FIRST: ``cat(kv[512:].T, kv[:512].T)``.
* ``kv_b_proj`` splits per head into ``q_absorb`` (rows ``[:192]``) and
  ``out_absorb`` (rows ``[192:]``, permuted to ``[512, heads, 256]``).
* ``o_proj`` / ``out_absorb`` are sharded over the contiguous 16-rank o_proj block,
  position ``r % 16``. Everything else column-sharded uses the query position ``r % 8``
  (the CP8 position of the store world).

The input is the Hugging Face block-FP8 checkpoint itself: a quantized linear is
``<key>`` ``float8_e4m3fn [out, in]`` with ``<key>_scale_inv`` ``float32 [out / 128, in / 128]``.
Every non-expert tensor is its dequantized value in bf16 (an fp32 multiply, then one cast),
as the kernel's builder writes it. The experts keep the checkpoint's own bytes and block
scales (:class:`BlockFp8Emitter`, keyed by the format id the store stamps).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import torch

from .topology import (
    DENSE_INTERMEDIATE,
    EMBED_VOCAB_SHARD,
    HEAD_VOCAB_SHARD,
    HIDDEN,
    IDX_HEAD_DIM,
    IDX_N_HEADS,
    KV_LORA_RANK,
    NUM_EXPERTS,
    NUM_HEADS,
    OPROJ_TP,
    QUERY_GROUP,
    Q_LORA_RANK,
    QK_NOPE_HEAD_DIM,
    QK_ROPE_HEAD_DIM,
    SHARED_INTERMEDIATE,
    STORE_LOCAL_EXPERTS,
    STORE_RANKS,
    V_HEAD_DIM,
    RankCoords,
)

Reader = Callable[[str], torch.Tensor]
"""Returns one checkpoint tensor by name, in its stored dtype."""

FP8_BLOCK = 128
"""Side of the checkpoint's square FP8 scale blocks."""
TRN2_E4M3_MAX = 240.0
"""Largest finite value of Trn2's E4M3. The checkpoint's E4M3FN reaches 448."""
SCALE_SUFFIX = "_scale_inv"

_Q_LORA_SHARD = Q_LORA_RANK // QUERY_GROUP
_KV_ROW_SHARD = (QK_ROPE_HEAD_DIM + KV_LORA_RANK) // QUERY_GROUP
_WQ_B_SHARD = NUM_HEADS * (QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM) // QUERY_GROUP
_Q_ABSORB_HEADS = NUM_HEADS // QUERY_GROUP
_OUT_HEADS = NUM_HEADS // OPROJ_TP
_IDX_Q_SHARD = IDX_N_HEADS * IDX_HEAD_DIM // QUERY_GROUP


def query_shards(query_group: int) -> dict[str, int]:
    """Column widths of one query shard over a query group of ``query_group`` ranks (the kernel's
    ``_validate_frozen_tensor_abi``: ``q_lora_shard``, ``kv_row_shard``, ``q_up_shard``,
    ``absorbed_heads``, ``idx_q_shard``). 8 on two and four nodes, 4 on one node. The indexer
    query shards over the key group, which is the query group at every point."""
    return {
        "q_lora": Q_LORA_RANK // query_group,
        "kv_row": (QK_ROPE_HEAD_DIM + KV_LORA_RANK) // query_group,
        "wq_b": NUM_HEADS * (QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM) // query_group,
        "heads": NUM_HEADS // query_group,
        "idx_q": IDX_N_HEADS * IDX_HEAD_DIM // query_group,
    }


def _bf16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).contiguous()


def _fp32(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.float32).contiguous()


def _block_grid(scale: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    return scale.repeat_interleave(FP8_BLOCK, 0).repeat_interleave(FP8_BLOCK, 1)[:rows, :cols]


def _value(read: Reader, key: str) -> torch.Tensor:
    """``key``'s value: a block-FP8 linear dequantized in fp32, else the stored tensor."""
    weight = read(key)
    if weight.dtype != torch.float8_e4m3fn:
        return weight
    scale = read(key + SCALE_SUFFIX).to(torch.float32)
    return weight.to(torch.float32) * _block_grid(scale, *weight.shape)


def attention_layer(read: Reader, prefix: str, coords: RankCoords) -> dict[str, torch.Tensor]:
    """``input_norm_w``, ``gamma``, ``q_norm_w``, ``kv_norm_w``, ``wq_a``, ``wkv_a``, ``wq_b``,
    ``q_absorb_w``, ``out_absorb_w``, ``o_proj_w`` for one layer (unstacked)."""
    kv = _value(read, prefix + "self_attn.kv_a_proj_with_mqa.weight")
    kv_b = _value(read, prefix + "self_attn.kv_b_proj.weight").reshape(NUM_HEADS, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK)
    wq_a = _value(read, prefix + "self_attn.q_a_proj.weight").T
    wkv_a = torch.cat((kv[KV_LORA_RANK:].T, kv[:KV_LORA_RANK].T), dim=1)
    wq_b = _value(read, prefix + "self_attn.q_b_proj.weight").T
    o_proj = _value(read, prefix + "self_attn.o_proj.weight").T

    w = query_shards(coords.world.query_group)
    p = coords.query_position
    out_pos = coords.oproj_position
    heads = slice(p * w["heads"], (p + 1) * w["heads"])
    out_heads = slice(out_pos * _OUT_HEADS, (out_pos + 1) * _OUT_HEADS)
    return {
        "input_norm_w": _bf16(_value(read, prefix + "input_layernorm.weight").reshape(1, HIDDEN)),
        "gamma": _bf16(_value(read, prefix + "post_attention_layernorm.weight").reshape(1, HIDDEN)),
        "q_norm_w": _fp32(_value(read, prefix + "self_attn.q_a_layernorm.weight").reshape(1, Q_LORA_RANK)),
        "kv_norm_w": _fp32(_value(read, prefix + "self_attn.kv_a_layernorm.weight").reshape(1, KV_LORA_RANK)),
        "wq_a": _bf16(wq_a[:, p * w["q_lora"] : (p + 1) * w["q_lora"]]),
        "wkv_a": _bf16(wkv_a[:, p * w["kv_row"] : (p + 1) * w["kv_row"]]),
        "wq_b": _bf16(wq_b[:, p * w["wq_b"] : (p + 1) * w["wq_b"]]),
        "q_absorb_w": _bf16(kv_b[heads, :QK_NOPE_HEAD_DIM, :]),
        "out_absorb_w": _bf16(kv_b[out_heads, QK_NOPE_HEAD_DIM:, :].permute(2, 0, 1)),
        "o_proj_w": _bf16(o_proj[out_pos * _OUT_HEADS * V_HEAD_DIM : (out_pos + 1) * _OUT_HEADS * V_HEAD_DIM]),
    }


def indexer_layer(read: Reader, prefix: str, coords: RankCoords) -> dict[str, torch.Tensor]:
    """``idx_wq_b`` (key-sharded columns), ``idx_wk``, ``idx_weights_proj``, ``idx_k_norm_w/b``."""
    indexer = prefix + "self_attn.indexer."
    width = query_shards(coords.world.query_group)["idx_q"]
    lo = coords.query_position * width
    return {
        "idx_wq_b": _bf16(_value(read, indexer + "wq_b.weight").T[:, lo : lo + width]),
        "idx_wk": _bf16(_value(read, indexer + "wk.weight").T),
        "idx_k_norm_w": _fp32(_value(read, indexer + "k_norm.weight").reshape(1, IDX_HEAD_DIM)),
        "idx_k_norm_b": _fp32(_value(read, indexer + "k_norm.bias").reshape(1, IDX_HEAD_DIM)),
        "idx_weights_proj": _bf16(_value(read, indexer + "weights_proj.weight").T),
    }


def dense_layer(
    read: Reader, prefix: str, coords: RankCoords, intermediate: int = DENSE_INTERMEDIATE
) -> dict[str, torch.Tensor]:
    """Dense MLP of layers 0..2, TP8 over the intermediate axis (``intermediate`` columns a rank:
    GLM's 1536, Hy4's 18432 / 8 = 2304)."""
    lo = coords.tp_rank * intermediate
    hi = lo + intermediate
    return {
        "dense_gamma": _bf16(_value(read, prefix + "post_attention_layernorm.weight").reshape(1, HIDDEN)),
        "dense_gate_weights": _bf16(_value(read, prefix + "mlp.gate_proj.weight").T[:, lo:hi]),
        "dense_up_weights": _bf16(_value(read, prefix + "mlp.up_proj.weight").T[:, lo:hi]),
        "dense_down_weights": _bf16(_value(read, prefix + "mlp.down_proj.weight").T[lo:hi]),
    }


def router_layer(read: Reader, prefix: str) -> dict[str, torch.Tensor]:
    return {
        "router_weights": _bf16(_value(read, prefix + "mlp.gate.weight").T),
        "router_bias": _fp32(_value(read, prefix + "mlp.gate.e_score_correction_bias").reshape(1, NUM_EXPERTS)),
    }


class ExpertEmitter(Protocol):
    """One expert quantization format, producing the expert payloads and scales of a layer.

    ``format_id`` is the id the store stamps; :mod:`.formats` must know it.
    """

    format_id: str

    def expert_layer(self, read: Reader, prefix: str, coords: RankCoords) -> dict[str, torch.Tensor]:
        """``routed_*`` and ``shared_*`` payloads plus ``*_scale`` for one layer (unstacked)."""


def trn2_block_fp8(weight: torch.Tensor, scale_inv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One block-FP8 rectangle re-encoded for Trn2: ``(payload bytes, block scales)``.

    A 128x128 block holding a value above :data:`TRN2_E4M3_MAX` stores its payload halved
    and its scale doubled. That is exact for every normal E4M3 value; only odd subnormals
    round. Every other block keeps the checkpoint's bytes and scale. The payload bytes are
    in the encoding Trn2's E4M3 and E4M3FN share below 240.
    """
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"expected a float8_e4m3fn payload, got {weight.dtype}")
    rows, cols = weight.shape
    if rows % FP8_BLOCK or cols % FP8_BLOCK or tuple(scale_inv.shape) != (rows // FP8_BLOCK, cols // FP8_BLOCK):
        raise ValueError(f"payload {tuple(weight.shape)} and scales {tuple(scale_inv.shape)} are not 128x128 blocks")
    values = weight.to(torch.float32)
    scales = scale_inv.to(torch.float32)
    if not bool(torch.isfinite(values).all()) or not bool(torch.isfinite(scales).all()) or bool((scales < 0).any()):
        raise ValueError("block-FP8 payload or scales are non-finite or negative")
    blocks = values.reshape(rows // FP8_BLOCK, FP8_BLOCK, cols // FP8_BLOCK, FP8_BLOCK)
    factor = torch.where(blocks.abs().amax(dim=(1, 3)) > TRN2_E4M3_MAX, 2.0, 1.0)
    payload = (blocks / factor[:, None, :, None]).to(torch.float8_e4m3fn).reshape(rows, cols)
    return payload.view(torch.uint8), (scales * factor).contiguous()


def _blocks(axis: slice) -> slice:
    start, stop = axis.start, axis.stop
    return slice(None if start is None else start // FP8_BLOCK, None if stop is None else stop // FP8_BLOCK)


class BlockFp8Emitter:
    """Experts in the checkpoint's own block FP8, re-encoded for Trn2 (:func:`trn2_block_fp8`).

    Payload bytes cross as ``uint8`` in the kernel's ``[in, out]`` layout; the transpose is
    a pure byte permutation. The scales keep the checkpoint's ``[out block, in block]``
    orientation. A shared-expert TP8 shard is 256 intermediate columns, two whole blocks,
    so it cuts the payload and the scale grid alike.
    """

    format_id = "glm53-trn2-block-fp8-v1"

    def _block(self, read: Reader, key: str, rows: slice = slice(None), cols: slice = slice(None)):
        """``key[rows, cols]`` and its scale blocks; ``rows`` / ``cols`` are block-aligned."""
        weight = read(key)[rows, cols]
        scale = read(key + SCALE_SUFFIX)[_blocks(rows), _blocks(cols)]
        return trn2_block_fp8(weight, scale)

    def _gate_up(self, read: Reader, prefix: str, rows: slice = slice(None)):
        gate, gate_s = self._block(read, prefix + "gate_proj.weight", rows=rows)
        up, up_s = self._block(read, prefix + "up_proj.weight", rows=rows)
        return torch.stack((gate.T, up.T), dim=1).contiguous(), torch.stack((gate_s, up_s)).contiguous()

    def _down(self, read: Reader, prefix: str, cols: slice = slice(None)):
        down, scale = self._block(read, prefix + "down_proj.weight", cols=cols)
        return down.T.contiguous(), scale

    def expert_layer(self, read: Reader, prefix: str, coords: RankCoords) -> dict[str, torch.Tensor]:
        if coords.rank >= STORE_RANKS:
            raise ValueError(f"a store has {STORE_RANKS} ranks, got store rank {coords.rank}")
        gate_up, gate_up_s, down, down_s = [], [], [], []
        first = coords.rank * STORE_LOCAL_EXPERTS
        for expert in range(first, first + STORE_LOCAL_EXPERTS):
            w, s = self._gate_up(read, f"{prefix}mlp.experts.{expert}.")
            gate_up.append(w)
            gate_up_s.append(s)
            w, s = self._down(read, f"{prefix}mlp.experts.{expert}.")
            down.append(w)
            down_s.append(s)
        tp = coords.tp_rank
        shard = slice(tp * SHARED_INTERMEDIATE, (tp + 1) * SHARED_INTERMEDIATE)
        shared = prefix + "mlp.shared_experts."
        shared_gate_up, shared_gate_up_s = self._gate_up(read, shared, rows=shard)
        shared_down, shared_down_s = self._down(read, shared, cols=shard)
        return {
            "routed_gate_up_weights": torch.stack(gate_up),
            "routed_gate_up_weights_scale": torch.stack(gate_up_s),
            "routed_down_weights": torch.stack(down),
            "routed_down_weights_scale": torch.stack(down_s),
            "shared_gate_up_weights": shared_gate_up.unsqueeze(0),
            "shared_gate_up_weights_scale": shared_gate_up_s.unsqueeze(0),
            "shared_down_weights": shared_down.unsqueeze(0),
            "shared_down_weights_scale": shared_down_s.unsqueeze(0),
        }


EMITTERS: dict[str, ExpertEmitter] = {BlockFp8Emitter.format_id: BlockFp8Emitter()}


def mtp_head(read: Reader, mtp_prefix: str, coords: RankCoords) -> dict[str, torch.Tensor]:
    """Layer 78's prologue/head tensors plus the model-level ones the round needs.

    ``shared_head.head`` does not exist in the checkpoint: the draft head is tied to
    ``lm_head``, so one shard serves the draft and verify heads. ``lm_head`` is node-local.
    """
    h_out = HIDDEN // QUERY_GROUP
    cp = coords.query_position
    embed = _value(read, "model.embed_tokens.weight")
    lm_head = _value(read, "lm_head.weight")  # [V, H]; one row-slice, then transposed
    head = coords.node_rank
    return {
        "mtp_eh_proj_w": _bf16(_value(read, mtp_prefix + "eh_proj.weight").T[:, cp * h_out : (cp + 1) * h_out]),
        "mtp_enorm_w": _bf16(_value(read, mtp_prefix + "enorm.weight").reshape(1, HIDDEN)),
        "mtp_hnorm_w": _bf16(_value(read, mtp_prefix + "hnorm.weight").reshape(1, HIDDEN)),
        "mtp_head_norm_w": _bf16(_value(read, mtp_prefix + "shared_head.norm.weight").reshape(1, HIDDEN)),
        "embed_table": _bf16(embed[cp * EMBED_VOCAB_SHARD : (cp + 1) * EMBED_VOCAB_SHARD]),
        "lm_head_weight_t": _bf16(lm_head[head * HEAD_VOCAB_SHARD : (head + 1) * HEAD_VOCAB_SHARD].T),
        "model_norm_w": _bf16(_value(read, "model.norm.weight").reshape(1, HIDDEN)),
    }


__all__ = [
    "EMITTERS",
    "BlockFp8Emitter",
    "ExpertEmitter",
    "Reader",
    "attention_layer",
    "dense_layer",
    "indexer_layer",
    "mtp_head",
    "query_shards",
    "router_layer",
    "trn2_block_fp8",
]
