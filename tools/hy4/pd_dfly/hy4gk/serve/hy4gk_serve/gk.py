"""The kernel's per-rank state and per-step inputs (the numpy oracle of gkt/gk_runner.py, shared)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

RANKS, TP, T_SHARD, H, SPEC, CP, BLOCK = 64, 8, 2, 6144, 8, 4, 32
SLOTS = RANKS // CP
VOCAB, V_SHARD = 120832, 1888
PERIOD, OFFSET, DENSE_LAYERS = 4, 2, 1
THETA = 1.0e7
KV_SCALE = 2.0 ** -3

ATTN_W = ("input_norm_w_all", "wq_a_all", "wkv_a_all", "q_norm_w_all", "kv_norm_w_all", "wq_b_all", "q_absorb_w_all",
          "out_absorb_w_all", "o_proj_w_all", "gate_w_all", "sinks_all", "hc_attn_fn_all", "hc_attn_affine_all",
          "hc_mlp_fn_all", "hc_mlp_affine_all")
SPARSE_W = ("gamma_all", "router_weights_all", "router_bias_all", "routed_gate_up_weights_all",
            "routed_gate_up_weights_scale_all", "routed_down_weights_all", "routed_down_weights_scale_all",
            "shared_gate_up_weights_all", "shared_gate_up_weights_scale_all", "shared_down_weights_all",
            "shared_down_weights_scale_all")
# HY4_GK_MOE_SPARSE=1 (default 0): touched-only routed experts (hy4kern/moe_sparse.py). The dense routed-expert
# weights are then not loaded; the TP-sliced store (hy4store/store_moe_ts.py; HY4_GK_STORE_TS, default store78ts next
# to HY4_GK_STORE) is, with the selection's constant table and the touched-count output buffer.
MOE_SPARSE = os.environ.get("HY4_GK_MOE_SPARSE", "0") == "1"
ROUTED_W = ("routed_gate_up_weights_all", "routed_gate_up_weights_scale_all", "routed_down_weights_all",
            "routed_down_weights_scale_all")
IDX_W = ("idx_wq_b_all", "idx_wk_all", "idx_k_norm_w_all", "idx_k_norm_b_all", "idx_weights_proj_all")
DENSE_W = ("dense_gamma_all", "dense_gate_weights_all", "dense_up_weights_all", "dense_down_weights_all")
PER_STEP = ("x_shard", "cos", "sin", "idx_cos", "idx_sin", "positions", "kv_new_slot_mapping",
            "idx_new_slot_mapping", "idx_positions")


def is_full(m: int) -> bool:
    return max(m - OFFSET + 1, 0) % PERIOD == 0


def groups() -> dict:
    return {
        "token_replica_group": tuple(tuple(range(4 * k, 4 * k + 4)) for k in range(16)),
        "cp_replica_group": tuple(tuple(range(4 * k, 4 * k + 4)) for k in range(16)),
        "key_replica_group": tuple(tuple(range(4 * k, 4 * k + 4)) for k in range(16)),
        "oproj_replica_group": tuple(tuple(range(16 * q, 16 * q + 16)) for q in range(4)),
        "ep_replica_group": (tuple(range(RANKS)),),
        "tp_replica_group": tuple(tuple(range(s, s + TP)) for s in range(0, RANKS, TP)),
        "vocab_replica_group": (tuple(range(RANKS)),),
    }


def load_weights(store: Path, rank: int, layers: int) -> dict:
    import ml_dtypes

    cfg = json.loads((store / "store_config.json").read_text())
    spec = cfg["spec"]
    s0, s1 = cfg["layer_window"]
    assert s0 == 0 and layers <= s1, f"the store covers layers {s0}:{s1}"
    ms = list(range(layers))
    full_store = [m for m in range(s0, s1) if is_full(m)]

    def arr(name):
        a = np.load(store / f"rank{rank:02d}" / f"{name}.npy", mmap_mode="r")
        return a.view(ml_dtypes.bfloat16) if spec[name]["dtype"] == "bfloat16" else a

    def take(name, idx):
        a = arr(name)
        return np.ascontiguousarray(a[idx] if idx else a[0:1])

    w = {n: take(n, ms) for n in ATTN_W}
    w["input_norm_w_all"] = w["input_norm_w_all"].astype(np.float32)
    w.update({n: take(n, [full_store.index(m) for m in ms if is_full(m)]) for n in IDX_W})
    w.update({n: take(n, [m for m in ms if m >= DENSE_LAYERS]) for n in SPARSE_W
              if not (MOE_SPARSE and n in ROUTED_W)})
    if MOE_SPARSE:
        w.update(load_moe_ts(store, rank, layers))
    w.update({n: take(n, [m for m in ms if m < DENSE_LAYERS]) for n in DENSE_W})
    for n in ("hc_head_fn", "hc_head_affine", "model_norm_w"):
        w[n] = np.ascontiguousarray(arr(n))
    w["lm_head_weight_t"] = np.ascontiguousarray(arr("lm_head_w_t"))
    return w


def load_moe_ts(store: Path, rank: int, layers: int) -> dict:
    """The touched-only experts' resident inputs of one rank: the TS store's tensors (memmaps), the layer scales, the
    selection's constant table and the [77, 4] touched-count output buffer (written in place every call)."""
    from hy4kern import moe_sparse as MS
    from hy4store import store_moe_ts as ST

    ts = Path(os.environ.get("HY4_GK_STORE_TS") or (Path(store).parent / "store78ts"))
    meta = json.loads((ts / ST.META).read_text())
    if not meta.get("complete") or layers - DENSE_LAYERS != MS.NL:
        raise ValueError(f"HY4_GK_MOE_SPARSE: {ts} is not a complete TS store of the {MS.NL + DENSE_LAYERS}-layer model")
    st = ST.load_rank(str(ts), rank)
    out = {f"moe_ts_gu{k}": st[n] for k, (n, _) in enumerate(ST.gu_files())}
    out.update({f"moe_ts_dn{k}": st[n] for k, (n, _) in enumerate(ST.dn_files())})
    out["moe_tsc"] = np.ascontiguousarray(st["tsc"], dtype=np.float32)
    out["moe_ctab"] = MS.const_table()
    out["moe_io_touched"] = np.zeros((MS.NL, 4), np.float32)
    return out


def static_inputs(rank: int, layers: int, context: int, store: Path, kv_scale: float = KV_SCALE):
    """(tensors, scalars): the rank's weights, its zero caches (one sequence slot of ``context`` positions) and its
    rank constants; the kernel's scalars."""
    import ml_dtypes

    blocks = context // BLOCK // CP
    t = load_weights(store, rank, layers)
    nfull = sum(is_full(m) for m in range(layers))
    t["kv_cache_all"] = np.zeros((layers, blocks, 1, BLOCK, 640), np.uint8)
    t["idx_k_cache_all"] = np.zeros((max(nfull, 1), context // CP, 128), ml_dtypes.bfloat16)
    bt = np.full((1, blocks + 1), -1, np.int32)
    bt[0, 1:] = np.arange(blocks, dtype=np.int32)
    t["block_table"] = bt
    t["key_offset"] = np.array([[(rank % CP) * BLOCK]], np.int32)
    t["cp_pos_offset"] = np.array([[(CP - rank % CP) * BLOCK]], np.int32)
    t["shared_affinities"] = np.ones((T_SHARD * TP, 1), ml_dtypes.bfloat16)
    t["rank_id"] = np.array([[rank]], np.uint32)
    t["shared_rank_id"] = np.zeros((1, 1), np.uint32)
    t["head_vocab_base"] = np.array([[rank * V_SHARD]], np.int32)
    s = dict(num_layers=layers, layer_offset=0, index_share_period=PERIOD, index_skip_topk_offset=OFFSET,
             dense_layers=DENSE_LAYERS, cp_degree=4, head_shard=1, token_shard=16, key_size=4, num_heads=64,
             qk_nope_head_dim=192, qk_rope_head_dim=64, kv_lora_rank=512, idx_n_heads=32, idx_rope_dim=64,
             index_topk=2048, spec=SPEC, softmax_scale=256 ** -0.5, kv_scale=float(kv_scale), rms_norm_eps=1e-5,
             latent_norm_eps=1e-5, idx_norm_eps=1e-5, hc_eps=1e-6, hc_magnitude=2.0, ep_size=RANKS, tp_size=TP,
             top_k=8, routed_scaling_factor=2.827, swiglu_limit=10.0, vocab_size=VOCAB, idx_rr_block=BLOCK)
    return t, s


def rope(pos: np.ndarray):
    inv = 1.0 / (THETA ** (np.arange(32, dtype=np.float32) * 2.0 / 64))
    a = np.outer(pos.astype(np.float32), inv)
    return np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)


def step_inputs(rank: int, start: int | None, x_row, context: int, write: bool = True) -> dict:
    """This rank's per-step inputs. ``start``: the slot's decode position (row 0 at ``start``, rows 1-7 padding that
    writes nothing), or None for an idle slot (positions 0-7, nothing written). ``x_row`` [H] bf16 the decode row's
    embedding (CP rank 0 of the slot holds row 0) or None."""
    import ml_dtypes

    c = rank % CP
    base = 0 if start is None else int(start)
    pos = np.arange(base, base + SPEC, dtype=np.int64)
    cp_shift = (CP - c) * BLOCK
    keys = context // CP
    blocks = context // BLOCK // CP
    kv_slots = np.full((1, SPEC), -1, dtype=np.int32)
    idx_slots = np.full((SPEC,), -1, dtype=np.int32)
    if start is not None and write:
        p = base
        bg = p // BLOCK
        if bg % CP == c and bg // CP < blocks:
            kv_slots[0, 0] = (bg // CP) * BLOCK + p % BLOCK
            local = (p // (BLOCK * CP)) * BLOCK + p % BLOCK
            if local < keys:
                idx_slots[0] = local

    def threshold(p):
        fb, off = divmod(int(p), BLOCK)
        owned = (fb + CP - 1 - c) // CP
        return owned * BLOCK + (off + 1 if fb % CP == c else 0) - 1

    cos, sin = rope(pos)
    x = np.zeros((T_SHARD, H), dtype=ml_dtypes.bfloat16)
    if c == 0 and x_row is not None:
        x[0] = x_row
    return {"x_shard": x, "cos": cos, "sin": sin, "idx_cos": cos, "idx_sin": sin,
            "positions": (pos + cp_shift).astype(np.int32), "kv_new_slot_mapping": kv_slots,
            "idx_new_slot_mapping": idx_slots, "idx_positions": np.array([threshold(p) for p in pos], np.int32)}


def make_shim(tensor_names: list, scalars: dict):
    import nki
    from nki.collectives import ReplicaGroup

    from hy4kern.hy4_megakernel import hy4_decode_giga_kernel_trn2

    params = ", ".join(tensor_names)
    body = (f"def shim({params}):\n"
            f"    kw = dict({', '.join(f'{n}={n}' for n in tensor_names)})\n"
            "    kw.update({k: ReplicaGroup([list(x) for x in v]) for k, v in G.items()})\n"
            "    kw.update(S)\n"
            "    return K(**kw)\n")
    ns = {"ReplicaGroup": ReplicaGroup, "G": groups(), "S": scalars, "K": hy4_decode_giga_kernel_trn2}
    exec(body, ns)
    return nki.jit(ns["shim"])


def to_torch(a: np.ndarray):
    import ml_dtypes
    import torch

    a = np.ascontiguousarray(a)
    if a.dtype == ml_dtypes.bfloat16:
        return torch.from_numpy(a.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(a)
