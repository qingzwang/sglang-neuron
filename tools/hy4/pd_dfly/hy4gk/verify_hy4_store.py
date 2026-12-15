#!/usr/bin/env python
"""verify_hy4_store.py <store> [--checkpoint DIR]: CPU checks of a Hy4 one-node GK store (hy4store.build_hy4_store).

1. RoPE: the kernel's torch-reference rotations (mla_proj_torch._rope_hf_halfsplit, indexer_torch._rope_leading) on
   the STORED weights reproduce Hy4's (sglang_neuron hy4 model.rotate over its loaders' layouts) for real layer weights.
2. Numerics: the query group's 4 shards reassemble the checkpoint's q_a / kv_a / q_b / kv_b / indexer wq_b; o_proj,
   gate, sinks, dense, router, HC, head shards; the rank's routed experts are the checkpoint's bytes (or exactly the
   same value, halved payload x doubled scale) and scales; the quantized shared expert's error.
Run with PYTHONPATH=<work>/hy4gk/src:<nki-library>/src/nkilib_src:<work>/sglang-neuron-hy4 (CPU only).
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

from hy4store import build_hy4_store as B
from hy4store import weights as W

FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAIL.append(name)


def load(store, rank, name):
    st = json.loads((store / B.STAMP).read_text())
    a = np.load(store / f"rank{rank:02d}" / f"{name}.npy", mmap_mode="r")
    t = torch.from_numpy(np.ascontiguousarray(a))
    if st["spec"][name]["dtype"] == B.BF16:
        t = t.view(torch.bfloat16)
    return t


def rope_check(store, ckpt, cfg, layer, ranks):
    from sglang_neuron.models.hy4 import weights as HW
    from sglang_neuron.models.hy4.model import rotate
    from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_torch import _layernorm, _rope_leading
    from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_proj_torch import _rope_hf_halfsplit

    print(f"RoPE (layer {layer}, real weights, random activations, fp32)")
    st = json.loads((store / B.STAMP).read_text())
    fi = st["axes"]["indexer"].index(layer)
    wi = st["axes"]["layer"].index(layer)
    g = torch.Generator().manual_seed(0)
    T = 8
    pos = torch.tensor([0, 1, 7, 100, 4095, 65536, 500000, 1048575], dtype=torch.float32)
    theta = B.Hy4Config(ckpt.path).raw["rope_parameters"]["rope_theta"]
    inv = 1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    freqs = pos[:, None] * inv[None]
    cos64, sin64 = torch.cat([freqs, freqs], -1).cos(), torch.cat([freqs, freqs], -1).sin()  # Hy4's [T, 64]
    cos32, sin32 = freqs.cos(), freqs.sin()  # the kernel's [T, 32]
    x = torch.randn(T, B.HIDDEN, generator=g) * 0.05
    q_lat = torch.randn(T, B.Q_LORA_RANK, generator=g)
    p = layer
    f32 = lambda k: ckpt.get(k).float()
    a = f"model.layers.{p}.self_attn."
    nope, rope, d = 192, 64, 256
    # --- Hy4: its loaders' layouts (rope rows to halves), then model.rotate over halves
    order_q = torch.cat([torch.arange(nope), nope + HW.rope_halves(rope)])
    qb = f32(a + "q_b_proj.weight").view(64, d, -1)[:, order_q]  # [heads, d, q_lora]
    hy_q = torch.einsum("tc,hdc->thd", q_lat, qb)
    hy_qpe = rotate(hy_q[..., nope:], cos64, sin64)
    kv = f32(a + "kv_a_proj_with_mqa.weight")
    order_kv = torch.cat([torch.arange(512), 512 + HW.rope_halves(rope)])
    hy_kpe = rotate((x @ kv[order_kv].T)[:, 512:], cos64, sin64)
    hy_scores = torch.einsum("thd,sd->ths", hy_qpe, hy_kpe)
    for r in ranks:
        c = B.WORLD.coords(r)
        qp = c.query_position
        wq_b = load(store, r, "wq_b_all")[wi].float()  # [q_lora, 16 heads x 256]
        kq = (q_lat @ wq_b).view(T, 16, d)
        k_qpe = _rope_hf_halfsplit(kq[..., nope:], cos32[:, None], sin32[:, None])
        # k_pe: the first 64 wkv_a columns, which query position 0 holds
        wkv0 = load(store, 0, "wkv_a_all")[wi].float()
        k_kpe = _rope_hf_halfsplit((x @ wkv0[:, :64])[:, None], cos32[:, None], sin32[:, None])[:, 0]
        heads = slice(16 * qp, 16 * qp + 16)
        err_v = (k_qpe - hy_qpe[:, heads]).abs().max().item()
        k_scores = torch.einsum("thd,sd->ths", k_qpe, k_kpe)
        ref = hy_scores[:, heads]
        rel = ((k_scores - ref).norm() / ref.norm()).item()
        check(f"MLA rank {r} (heads {heads.start}..{heads.stop - 1}): kernel-rotated q_pe == Hy4's", err_v < 1e-3,
              f"max|diff| {err_v:.2e}")
        check(f"MLA rank {r}: q_pe.k_pe scores", rel < 1e-5, f"rel err {rel:.2e}")
    # discriminating: had the store applied Hy4's halves order (the wrong choice), the scores would not match
    wrong = (q_lat @ load(store, 0, "wq_b_all")[wi].float()).view(T, 16, d)[..., nope:][..., HW.rope_halves(rope)]
    wk = _rope_hf_halfsplit(wrong, cos32[:, None], sin32[:, None])
    wkp = _rope_hf_halfsplit((x @ load(store, 0, "wkv_a_all")[wi].float()[:, :64][:, HW.rope_halves(rope)])[:, None],
                             cos32[:, None], sin32[:, None])[:, 0]
    rel_wrong = ((torch.einsum("thd,sd->ths", wk, wkp) - hy_scores[:, :16]).norm() / hy_scores[:, :16].norm()).item()
    check("MLA control: a NeoX (halves) permutation would be wrong", rel_wrong > 0.1, f"rel err {rel_wrong:.2f}")

    # --- indexer: Hy4 rotates each head's TRAILING 64 as halves; the kernel the LEADING 64 as interleaved pairs
    ix = a + "indexer."
    ih, idim = 32, 128
    hq = (q_lat @ f32(ix + "wq_b.weight").T).view(T, ih, idim)
    hq = torch.cat([hq[..., :64], rotate(hq[..., 64:], cos64, sin64)], -1)
    kn = torch.nn.functional.layer_norm(x @ f32(ix + "wk.weight").T, (idim,), f32(ix + "k_norm.weight"),
                                        f32(ix + "k_norm.bias"), 1e-6)
    hk = torch.cat([kn[..., :64], rotate(kn[..., 64:], cos64, sin64)], -1)
    hy_is = torch.einsum("thd,sd->ths", hq, hk)
    for r in ranks:
        qp = B.WORLD.coords(r).query_position
        wq = load(store, r, "idx_wq_b_all")[fi].float()  # [q_lora, 8 heads x 128]
        wk = load(store, r, "idx_wk_all")[fi].float()
        nw, nb = load(store, r, "idx_k_norm_w_all")[fi], load(store, r, "idx_k_norm_b_all")[fi]
        k_new = _layernorm(x @ wk, nw, nb, 1e-6)
        k_rot = _rope_leading(k_new[:, None], cos32[:, None], sin32[:, None], 64)[:, 0]
        q_rot = _rope_leading((q_lat @ wq).view(T, 8, idim), cos32[:, None], sin32[:, None], 64)
        heads = slice(8 * qp, 8 * qp + 8)
        ks = torch.einsum("thd,sd->ths", q_rot, k_rot)
        rel = ((ks - hy_is[:, heads]).norm() / hy_is[:, heads].norm()).item()
        check(f"indexer rank {r} (heads {heads.start}..{heads.stop - 1}): q.k scores == Hy4's", rel < 1e-5,
              f"rel err {rel:.2e}")
        # the kernel's rotated key is Hy4's up to one fixed channel order: [rot first half, rot second half, nope]
        order = torch.cat([torch.arange(64, 128), torch.arange(64)])
        err = (k_rot - hk[:, order]).abs().max().item()
        check(f"indexer rank {r}: kernel key == Hy4 key in order [64..127, 0..63]", err < 1e-4, f"max|diff| {err:.2e}")
    # control: the unpermuted (raw checkpoint) indexer under the kernel's convention
    raw_q = (q_lat @ f32(ix + "wq_b.weight").T).view(T, ih, idim)[:, :8]
    raw_k = _layernorm(x @ f32(ix + "wk.weight").T, f32(ix + "k_norm.weight")[None], f32(ix + "k_norm.bias")[None], 1e-6)
    rs = torch.einsum("thd,sd->ths", _rope_leading(raw_q, cos32[:, None], sin32[:, None], 64),
                      _rope_leading(raw_k[:, None], cos32[:, None], sin32[:, None], 64)[:, 0])
    rel_raw = ((rs - hy_is[:, :8]).norm() / hy_is[:, :8].norm()).item()
    check("indexer control: without the permutation the scores differ", rel_raw > 0.1, f"rel err {rel_raw:.2f}")


def deq(t, s):
    return t.float() * W._block_grid(s.float(), *t.shape)


def numerics_check(store, ckpt, cfg, st, ranks):
    print("numerics")
    start, stop = st["layer_window"]
    read = B.LayerReader(ckpt)
    lidx = lambda l: l - start
    full_w = [l for l in cfg.full_layers if start <= l < stop]
    for layer in (l for l in (0, 1, 5) if start <= l < stop):
        a = f"model.layers.{layer}.self_attn."
        read.clear()
        val = lambda k: W._value(read, k).float()
        # query group 0..3: ranks 1..3 built in memory, rank 0 (and rank 5 = position 1) from the store
        shards = {}
        for qp in range(4):
            src = [r for r in ranks if r % 4 == qp]
            if src:
                shards[qp] = {n: load(store, src[0], f"{n}_all")[lidx(layer)] for n in ("wq_a", "wkv_a", "wq_b", "q_absorb_w")}
                if layer in full_w:
                    shards[qp]["idx_wq_b"] = load(store, src[0], "idx_wq_b_all")[full_w.index(layer)]
            else:
                built = B.build_layer(read, cfg, layer, B.WORLD.coords(qp))
                shards[qp] = {**built["layer"], **built["indexer"]}
        cat = lambda n, dim: torch.cat([shards[q][n].float() for q in range(4)], dim)
        check(f"L{layer} wq_a group reassembly == q_a_proj.T", torch.equal(cat("wq_a", 1), val(a + "q_a_proj.weight").T.bfloat16().float()))
        kv = val(a + "kv_a_proj_with_mqa.weight")
        check(f"L{layer} wkv_a group reassembly == [k_pe | latent] of kv_a.T",
              torch.equal(cat("wkv_a", 1), torch.cat([kv[512:], kv[:512]]).T.bfloat16().float()))
        check(f"L{layer} wq_b group reassembly == q_b_proj.T", torch.equal(cat("wq_b", 1), val(a + "q_b_proj.weight").T.bfloat16().float()))
        kvb = val(a + "kv_b_proj.weight").view(64, 448, 512)
        check(f"L{layer} q_absorb group reassembly == kv_b nope rows", torch.equal(cat("q_absorb_w", 0), kvb[:, :192].bfloat16().float()))
        if layer in full_w:
            perm = B.indexer_rope_perm()
            ref = ckpt.get(a + "indexer.wq_b.weight").float().view(32, 128, -1)[:, perm].reshape(4096, -1).T
            check(f"L{layer} idx_wq_b group reassembly == permuted indexer.wq_b.T", torch.equal(cat("idx_wq_b", 1), ref.bfloat16().float()))
        o = val(a + "o_proj.weight")
        gate = val(a + "linear_gate.weight")
        sinks = read(a + "learnable_sink_param").float()
        for r in ranks:
            d = r % 16
            cols = slice(d * 1024, (d + 1) * 1024)
            check(f"L{layer} r{r} o_proj_w == dequant(o_proj)[:, heads {4 * d}..{4 * d + 3}].T",
                  torch.equal(load(store, r, "o_proj_w_all")[lidx(layer)].float(), o[:, cols].T.bfloat16().float()))
            check(f"L{layer} r{r} out_absorb_w == kv_b value rows of those heads",
                  torch.equal(load(store, r, "out_absorb_w_all")[lidx(layer)].float(),
                              kvb[4 * d:4 * d + 4, 192:].permute(2, 0, 1).bfloat16().float()))
            check(f"L{layer} r{r} gate_w == dequant(linear_gate)[those heads].T",
                  torch.equal(load(store, r, "gate_w_all")[lidx(layer)].float(), gate[cols].T.bfloat16().float()))
            check(f"L{layer} r{r} sinks == learnable_sink_param[{4 * d}:{4 * d + 4}]",
                  torch.equal(load(store, r, "sinks_all")[lidx(layer)], sinks[4 * d:4 * d + 4].reshape(1, 4)))
            for hc, name in (("hc_attn", "hc_attn_layer"), ("hc_mlp", "hc_mlp_layer")):
                fn = read(f"model.layers.{layer}.{name}.hc_pre.hc_fn")
                sc = read(f"model.layers.{layer}.{name}.hc_pre.hc_scale")
                ba = read(f"model.layers.{layer}.{name}.hc_pre.hc_base")
                aff = load(store, r, f"{hc}_affine_all")[lidx(layer)]
                check(f"L{layer} r{r} {hc} fn / [scale; base]", torch.equal(load(store, r, f"{hc}_fn_all")[lidx(layer)], fn)
                      and torch.equal(aff[1], ba) and torch.equal(aff[0], torch.cat([sc[0].repeat(4), sc[1].repeat(4)])))
        m = f"model.layers.{layer}.mlp."
        if layer in cfg.dense_layers:
            for r in ranks:
                tp = r % 8
                c = slice(tp * 2304, (tp + 1) * 2304)
                dl = cfg.dense_layers.index(layer)
                ok = (torch.equal(load(store, r, "dense_gate_weights_all")[dl], read(m + "gate_proj.weight")[c].T.contiguous())
                      and torch.equal(load(store, r, "dense_up_weights_all")[dl], read(m + "up_proj.weight")[c].T.contiguous())
                      and torch.equal(load(store, r, "dense_down_weights_all")[dl], read(m + "down_proj.weight")[:, c].T.contiguous()))
                check(f"L{layer} r{r} dense TP8 shard {tp} (2304 cols)", ok)
                check(f"L{layer} r{r} sparse stacks are zero at the dense layer",
                      not load(store, r, "routed_gate_up_weights_all")[lidx(layer)].any().item())
            continue
        for r in ranks:
            check(f"L{layer} r{r} router", torch.equal(load(store, r, "router_weights_all")[lidx(layer)], read(m + "gate.weight").T.contiguous())
                  and torch.equal(load(store, r, "router_bias_all")[lidx(layer)][0], read(m + "gate.e_score_correction_bias")))
            gu = load(store, r, "routed_gate_up_weights_all")[lidx(layer)]
            gus = load(store, r, "routed_gate_up_weights_scale_all")[lidx(layer)]
            dn = load(store, r, "routed_down_weights_all")[lidx(layer)]
            dns = load(store, r, "routed_down_weights_scale_all")[lidx(layer)]
            n_el, n_diff, worst, halved, nblk, same_bytes = 0, 0, 0.0, 0, 0, True
            pieces = []
            for j, e in enumerate(range(4 * r, 4 * r + 4)):
                for k, pay in enumerate(("gate", "up")):
                    pieces.append((gu[j, :, k, :].T.contiguous(), gus[j, k], f"{m}experts.{e}.{pay}_proj"))
                pieces.append((dn[j].T.contiguous(), dns[j], f"{m}experts.{e}.down_proj"))
            for mine_u8, ms, key in pieces:
                w, s = ckpt.get(key + ".weight"), ckpt.get(key + ".weight_scale").float()
                mine = mine_u8.view(torch.float8_e4m3fn)
                kept = torch.isclose(ms, s)
                ok_scale = torch.equal(ms[~kept], 2 * s[~kept])
                halved += int((~kept).sum()) if ok_scale else -10**9
                nblk += kept.numel()
                grid = W._block_grid(kept.float(), *w.shape) > 0
                same_bytes &= torch.equal(mine_u8[grid], w.view(torch.uint8)[grid])
                diff = (deq(mine, ms) - deq(w, s)).abs() / W._block_grid(s, *w.shape)
                n_el += diff.numel()
                n_diff += int((diff > 0).sum())
                worst = max(worst, diff.max().item())
            check(f"L{layer} r{r} routed experts {4 * r}..{4 * r + 3}: values == checkpoint's up to halved-subnormal rounding",
                  halved >= 0 and worst <= 2.0 ** -9 * (1 + 1e-5),
                  f"({halved}/{nblk} blocks halved with scale x2; {n_diff}/{n_el} elements differ, max "
                  f"{worst:.2e} x scale <= 2^-9)")
            check(f"L{layer} r{r} routed experts: bytes identical in the blocks kept as is", bool(same_bytes))
            tp = r % 8
            c = slice(tp * 256, (tp + 1) * 256)
            sh = f"{m}shared_experts."
            sgu = load(store, r, "shared_gate_up_weights_all")[lidx(layer), 0]
            sgus = load(store, r, "shared_gate_up_weights_scale_all")[lidx(layer), 0]
            sdn = load(store, r, "shared_down_weights_all")[lidx(layer), 0]
            sdns = load(store, r, "shared_down_weights_scale_all")[lidx(layer), 0]
            errs = []
            for k, pay in enumerate(("gate", "up")):
                ref = ckpt.get(sh + f"{pay}_proj.weight")[c].float()
                got = deq(sgu[:, k, :].T.contiguous().view(torch.float8_e4m3fn), sgus[k])
                errs.append(((got - ref).norm() / ref.norm()).item())
            ref = ckpt.get(sh + "down_proj.weight")[:, c].float()
            got = deq(sdn.T.contiguous().view(torch.float8_e4m3fn), sdns)
            errs.append(((got - ref).norm() / ref.norm()).item())
            maxpay = max(sgu.view(torch.float8_e4m3fn).float().abs().max().item(), sdn.view(torch.float8_e4m3fn).float().abs().max().item())
            check(f"L{layer} r{r} shared TP8 shard {tp}: block-FP8 quantization rel err gate/up/down",
                  max(errs) < 0.05 and maxpay <= 240, " / ".join(f"{e:.4f}" for e in errs) + f", max |payload| {maxpay:g}")
    if st.get("head"):
        read.clear()
        for r in ranks:
            qp, n = r % 4, r % 64
            e, h = cfg.vocab // 4, cfg.vocab // 64
            check(f"head r{r}: embed rows {qp * e}.., lm_head rows {n * h}.. (T), norm, hc_head",
                  torch.equal(load(store, r, "embed_tokens_w"), read("model.embed_tokens.weight")[qp * e:(qp + 1) * e])
                  and torch.equal(load(store, r, "lm_head_w_t"), read("lm_head.weight")[n * h:(n + 1) * h].T.contiguous())
                  and torch.equal(load(store, r, "hc_head_fn"), read("model.hc_head.hc_head_fn"))
                  and torch.equal(load(store, r, "hc_head_affine")[1], read("model.hc_head.hc_head_base")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("store", type=Path)
    ap.add_argument("--checkpoint", type=Path, default=Path("/mnt/nvme/models/Hy4-FP8-text"))
    args = ap.parse_args()
    st = json.loads((args.store / B.STAMP).read_text())
    cfg = B.Hy4Config(args.checkpoint)
    ckpt = B.Checkpoint(args.checkpoint)
    ranks = st["built_ranks"]
    problems = B.verify(args.store)
    check("file headers == stamp spec", not problems, str(problems[:3]))
    rope_layer = next(l for l in cfg.full_layers if l >= 1 and st["layer_window"][0] <= l < st["layer_window"][1])
    rope_check(args.store, ckpt, cfg, rope_layer, ranks)
    numerics_check(args.store, ckpt, cfg, st, ranks)
    print(f"\n{'ALL OK' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
