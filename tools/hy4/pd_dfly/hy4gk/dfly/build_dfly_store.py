"""build_dfly_store.py: Hy4's DFly drafter (``model.dfly_layers.*``) sharded for the one-node decode giga kernel.

    python build_dfly_store.py --checkpoint /mnt/nvme/models/Hy4-FP8-text --out /mnt/nvme/work/hy4gk/dfly/store_dfly

Same layout as hy4store.build_hy4_store (``<out>/store_config.json`` + ``<out>/rank{r:02d}/<name>.npy``, bf16 as
``<u2``), one stack axis ``dlayer`` over the 5 draft layers. Per draft layer (the target attention's shards, the same
functions: o_proj TP16, query group 4, ...):

* attention: ``input_norm_w``, ``wq_a``, ``wkv_a``, ``q_norm_w``, ``kv_norm_w``, ``wq_b``, ``q_absorb_w``,
  ``out_absorb_w``, ``o_proj_w``, ``gate_w``, ``sinks`` (``dfly_<name>_all``), the kernel attention layer's ABI;
* dense MLP TP8 (18432 / 8 = 2304 a rank): ``dfly_dense_gamma_all`` (post_attention_layernorm), ``dfly_dense_gate /
  up / down_weights_all``, the dense layer's ABI.

Unstacked: ``dfly_enorm_w``, ``dfly_hnorm_w``, ``dfly_fusion_gate`` [1, H]; ``dfly_eh_proj_w`` [2H, H / 4] (the
prologue's columns, sharded over the CP group: CP rank c holds output columns [c H/4, (c+1) H/4)); ``dfly_final_norm_w``,
``dfly_hidden_norm_w``, ``dfly_embed_norm_w`` [1, H]; the correction MLP TP8: ``dfly_corr_gate_w`` / ``dfly_corr_up_w``
[2H, 768] (input [hidden_norm(h), embed_norm(e)]), ``dfly_corr_down_w`` [768, H]; ``dfly_corr_gate_up_w`` [2H, 1536] the same gate / up as one projection with the
rows [embedding part; hidden part] and the columns [gate | up] (the chain kernel's mtp_prologue).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from hy4store import build_hy4_store as B
from hy4store import weights as W
from hy4store.topology import HIDDEN

PREFIX = "model.dfly_layers"
ATTN = ("input_norm_w", "wq_a", "wkv_a", "q_norm_w", "kv_norm_w", "wq_b", "q_absorb_w", "out_absorb_w", "o_proj_w",
        "gate_w", "sinks")
DENSE = ("dense_gamma", "dense_gate_weights", "dense_up_weights", "dense_down_weights")
CORR_TP = 8


def specs(cfg: B.Hy4Config, n_layers: int, corr: int) -> dict:
    base = B.layer_specs(cfg)
    out = {}
    for name in ATTN + DENSE:
        _, dtype, shape = base[f"{name}_all"]
        out[f"dfly_{name}_all"] = (dtype, (n_layers, *shape))
    h = HIDDEN
    for name in ("dfly_enorm_w", "dfly_hnorm_w", "dfly_fusion_gate", "dfly_final_norm_w", "dfly_hidden_norm_w",
                 "dfly_embed_norm_w"):
        out[name] = (B.BF16, (1, h))
    out["dfly_eh_proj_w"] = (B.BF16, (2 * h, h // B.CP4))
    out["dfly_corr_gate_w"] = (B.BF16, (2 * h, corr // CORR_TP))
    out["dfly_corr_up_w"] = (B.BF16, (2 * h, corr // CORR_TP))
    out["dfly_corr_down_w"] = (B.BF16, (corr // CORR_TP, h))
    # the chain kernel's gate/up as one mtp_prologue projection: rows [embedding part; hidden part] (the prologue's
    # concat(enorm(e), hnorm(h)) order), columns [gate shard | up shard]
    out["dfly_corr_gate_up_w"] = (B.BF16, (2 * h, 2 * (corr // CORR_TP)))
    return out


def build_rank(read, cfg, n_layers: int, corr: int, rank: int) -> dict:
    coords = B.WORLD.coords(rank)
    t = {}
    for i in range(n_layers):
        prefix = f"{PREFIX}.{i}."
        attn = W.attention_layer(read, prefix, coords)
        attn.pop("gamma")
        d = coords.oproj_position
        width = B.OPROJ_HEADS * B.V_HEAD_DIM
        gate = W._value(read, prefix + "self_attn.linear_gate.weight")
        sinks = read(prefix + "self_attn.learnable_sink_param").to(torch.float32)
        attn["gate_w"] = W._bf16(gate[d * width:(d + 1) * width].T)
        attn["sinks"] = W._fp32(sinks[d * B.OPROJ_HEADS:(d + 1) * B.OPROJ_HEADS].reshape(1, B.OPROJ_HEADS))
        dense = W.dense_layer(read, prefix, coords, intermediate=cfg.dense_intermediate)
        for name, v in {**attn, **dense}.items():
            t.setdefault(f"dfly_{name}_all", []).append(v)
    t = {k: torch.stack(v) for k, v in t.items()}

    def vec(key):
        return W._bf16(W._value(read, key).reshape(1, HIDDEN))

    t["dfly_enorm_w"] = vec(f"{PREFIX}.mtp_fusion.enorm.weight")
    t["dfly_hnorm_w"] = vec(f"{PREFIX}.mtp_fusion.hnorm.weight")
    t["dfly_fusion_gate"] = vec(f"{PREFIX}.mtp_fusion.gate")
    t["dfly_final_norm_w"] = vec(f"{PREFIX}.final_norm.weight")
    t["dfly_hidden_norm_w"] = vec(f"{PREFIX}.hidden_correction.hidden_norm.weight")
    t["dfly_embed_norm_w"] = vec(f"{PREFIX}.hidden_correction.embed_norm.weight")
    c = rank % B.CP4
    cols = HIDDEN // B.CP4
    eh = W._value(read, f"{PREFIX}.mtp_fusion.eh_proj.weight")  # [H, 2H]
    t["dfly_eh_proj_w"] = W._bf16(eh[c * cols:(c + 1) * cols].T)
    tp = rank % CORR_TP
    w = corr // CORR_TP
    g = W._value(read, f"{PREFIX}.hidden_correction.gate_proj.weight")  # [corr, 2H]
    u = W._value(read, f"{PREFIX}.hidden_correction.up_proj.weight")
    dn = W._value(read, f"{PREFIX}.hidden_correction.down_proj.weight")  # [H, corr]
    t["dfly_corr_gate_w"] = W._bf16(g[tp * w:(tp + 1) * w].T)
    t["dfly_corr_up_w"] = W._bf16(u[tp * w:(tp + 1) * w].T)
    t["dfly_corr_down_w"] = W._bf16(dn[:, tp * w:(tp + 1) * w].T)
    gs, us = g[tp * w:(tp + 1) * w], u[tp * w:(tp + 1) * w]  # [w, 2H]: input columns [hidden | embedding]
    swap = lambda m: torch.cat([m[:, HIDDEN:], m[:, :HIDDEN]], dim=1)  # -> [embedding | hidden]
    t["dfly_corr_gate_up_w"] = W._bf16(torch.cat([swap(gs), swap(us)], dim=0).T)
    return t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path("/mnt/nvme/models/Hy4-FP8-text"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ranks", default=None)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    cfg = B.Hy4Config(a.checkpoint)
    raw = cfg.raw
    n_layers = int(raw["dfly_num_hidden_layers"])
    corr = int(raw.get("dfly_hidden_correction_intermediate_size") or raw["hidden_size"])
    di = int(raw.get("dfly_intermediate_size") or raw["intermediate_size"])
    assert di == cfg.intermediate, f"drafter MLP {di} != the dense layer's {cfg.intermediate}"
    spec = specs(cfg, n_layers, corr)
    ranks = sorted({int(r) for r in a.ranks.split(",")}) if a.ranks else list(range(B.WORLD.ranks))
    read = B.LayerReader(B.Checkpoint(a.checkpoint))
    t0 = time.time()

    def one(rank):
        w = B.RankWriter(a.out, rank, spec)
        for name, tensor in build_rank(read, cfg, n_layers, corr, rank).items():
            w.put(name, None, tensor)
        w.close()

    one(ranks[0])  # warms the reader's cache (dequantized weights, rank independent)
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // a.workers))
    list(ThreadPoolExecutor(a.workers).map(one, ranks[1:]))
    st = {"format": "hy4-1node-cp4-dfly", "checkpoint": str(a.checkpoint), "dfly_layers": n_layers,
          "target_kv_layers": raw["dfly_target_kv_layers"], "block": raw["dfly_block_size"],
          "mask_token_id": raw["dfly_mask_token_id"], "correction_intermediate": corr, "built_ranks": ranks,
          "spec": {k: {"dtype": d, "shape": list(s)} for k, (d, s) in spec.items()}}
    (a.out / "store_config.json").write_text(json.dumps(st, indent=1))
    print(f"wrote {a.out}: {len(spec)} files x {len(ranks)} ranks in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
