"""CPU check of the TP4 x CP16 layer (prefill_cp/layer.py) against Hy4's own graph (model.Hy4Graph.run_layer at one
rank), on a tiny random Hy4 (3 layers: full dense, full MoE, shared MoE) over a 1024-token chunk: every key is
selected (<= index_topk), so the two must agree up to the FP8 KV rows' rounding.

  SGLANG_NEURON_CPU_MODE=1 torchrun --nproc-per-node 64 tests/cpu_layer_check.py
"""
import os
import sys
import types
import zlib

import torch
import torch.distributed as dist

N = 1024
CFG = dict(vocab_size=4096, hidden_size=256, intermediate_size=512, moe_intermediate_size=2048, num_hidden_layers=3,
           num_attention_heads=64, q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=64, qk_rope_head_dim=64,
           v_head_dim=64, n_routed_experts=256, num_experts_per_tok=8, n_shared_experts=1, routed_scaling_factor=2.827,
           rms_norm_eps=1e-5, rope_theta=1e7, index_n_heads=32, index_head_dim=128, index_topk=2048,
           indexer_full=(True, True, False), mlp_dense=(True, False, False), hc_mult=4, hc_magnitude=2.0, hc_eps=1e-6,
           swiglu_limit=10.0)


class FakeCkpt:
    """Deterministic random checkpoint tensors by key (each process builds the same values)."""

    def __init__(self, cfg):
        self.c = cfg
        self.cache = {}

    def shape(self, key):
        c = self.c
        H, ql, kl, nope, rope, v, nh = (c.hidden_size, c.q_lora_rank, c.kv_lora_rank, c.qk_nope_head_dim,
                                        c.qk_rope_head_dim, c.v_head_dim, c.num_attention_heads)
        tail = key.split(".")
        name = ".".join(tail[3:]) if key.startswith("model.layers.") else key
        if key == "model.embed_tokens.weight":
            return (c.vocab_size, H), torch.bfloat16
        table = {
            "self_attn.q_a_proj.weight": ((ql, H), torch.bfloat16),
            "self_attn.q_a_layernorm.weight": ((ql,), "norm"),
            "self_attn.q_b_proj.weight": ((nh * (nope + rope), ql), torch.bfloat16),
            "self_attn.kv_a_proj_with_mqa.weight": ((kl + rope, H), torch.bfloat16),
            "self_attn.kv_a_layernorm.weight": ((kl,), "norm_half"),
            "self_attn.kv_b_proj.weight": ((nh * (nope + v), kl), torch.bfloat16),
            "self_attn.linear_gate.weight": ((nh * v, H), "fp8"),
            "self_attn.linear_gate.weight_scale": ((nh * v // 128, H // 128), "scale"),
            "self_attn.o_proj.weight": ((H, nh * v), "fp8"),
            "self_attn.o_proj.weight_scale": ((H // 128, nh * v // 128), "scale"),
            "self_attn.learnable_sink_param": ((nh,), torch.float32),
            "self_attn.indexer.wq_b.weight": ((c.index_n_heads * c.index_head_dim, ql), torch.bfloat16),
            "self_attn.indexer.wk.weight": ((c.index_head_dim, H), torch.bfloat16),
            "self_attn.indexer.k_norm.weight": ((c.index_head_dim,), "norm"),
            "self_attn.indexer.k_norm.bias": ((c.index_head_dim,), "bias"),
            "self_attn.indexer.weights_proj.weight": ((c.index_n_heads, H), torch.bfloat16),
            "input_layernorm.weight": ((H,), "norm"),
            "post_attention_layernorm.weight": ((H,), "norm"),
            "mlp.gate_proj.weight": ((c.intermediate_size, H), torch.bfloat16),
            "mlp.up_proj.weight": ((c.intermediate_size, H), torch.bfloat16),
            "mlp.down_proj.weight": ((H, c.intermediate_size), torch.bfloat16),
            "mlp.gate.weight": ((c.n_routed_experts, H), torch.bfloat16),
            "mlp.gate.e_score_correction_bias": ((c.n_routed_experts,), "bias"),
            "mlp.shared_experts.gate_proj.weight": ((c.moe_intermediate_size, H), torch.bfloat16),
            "mlp.shared_experts.up_proj.weight": ((c.moe_intermediate_size, H), torch.bfloat16),
            "mlp.shared_experts.down_proj.weight": ((H, c.moe_intermediate_size), torch.bfloat16),
        }
        for hc in ("hc_attn_layer", "hc_mlp_layer"):
            table[f"{hc}.hc_pre.hc_fn"] = ((2 * c.hc_mult, c.hc_mult * H), "hcfn")
            table[f"{hc}.hc_pre.hc_base"] = ((2 * c.hc_mult,), "bias")
            table[f"{hc}.hc_pre.hc_scale"] = ((2,), "norm")
        if name in table:
            return table[name]
        if ".mlp.experts." in key:
            proj = tail[-2]
            if key.endswith("weight_scale"):
                return (((c.moe_intermediate_size // 128, H // 128) if proj != "down_proj" else
                         (H // 128, c.moe_intermediate_size // 128)), "scale")
            return ((c.moe_intermediate_size, H) if proj != "down_proj" else (H, c.moe_intermediate_size)), "fp8"
        raise KeyError(key)

    def __getitem__(self, key):
        if key in self.cache:
            return self.cache[key]
        shape, kind = self.shape(key)
        g = torch.Generator().manual_seed(zlib.crc32(key.encode()))
        x = torch.randn(shape, generator=g)
        if kind == "norm":
            t = 1.0 + 0.1 * x
        elif kind == "norm_half":
            t = 0.5 + 0.05 * x
        elif kind == "bias":
            t = 0.1 * x
        elif kind == "scale":
            t = (0.5 + 0.5 * torch.rand(shape, generator=g)) / 64
        elif kind == "fp8":
            t = (x * 4).clamp(-200, 200).to(torch.float8_e4m3fn)
        elif kind == "hcfn":
            t = 0.02 * x
        else:
            fan = shape[-1] if len(shape) > 1 else 1
            t = (x / fan ** 0.5).to(kind)
        if kind in ("norm", "norm_half", "bias", "scale", "hcfn"):
            t = t.float()
        self.cache[key] = t
        return t


def load(module, mappings, ckpt, rank):
    from sglang_neuron.utils.weight_loader import get_weight_loader

    for name, p in list(module.named_parameters()):
        keys = mappings.get(name, name)
        keys = keys if isinstance(keys, list) else [keys]
        t = get_weight_loader(p).load([ckpt[k] for k in keys], rank)
        owner, _, attr = name.rpartition(".")
        mod = module.get_submodule(owner) if owner else module
        mod._parameters[attr] = torch.nn.Parameter(t.to(p.dtype).contiguous(), requires_grad=False)


class _G1:
    """Hy4's attention group at one rank: identity collectives."""

    size = 1

    def all_reduce(self, x, op="sum"):
        return x

    def all_gather(self, x, dim):
        return x

    def reduce_scatter(self, x, dim):
        return x


def reference(cfg, ckpt, ids):
    """Hy4Graph.run_layer at one rank (bf16 KV), the final streams [N, hc, H] and per-layer streams."""
    from sglang_neuron.models.hy4 import model as M

    M.groups.get_neuron_attn_tp_group = lambda: types.SimpleNamespace(world_size=1)
    if os.environ.get("REF_FP8_LATENT", "1") == "1":
        # the latent rows rounded as the packed FP8 rows hold them: the comparison then isolates the layout
        from sglang_neuron.models.hy4.prefill_cp import kv_rows as KR

        plain = M._write

        def fp8_write(cache, rows, values):
            if values.shape[-1] == cfg.compact_dim:
                lat = values[:, :512].float() / KR.KV_SCALE
                lat = lat.clamp(-240, 240).to(torch.float8_e4m3fn).float() * KR.KV_SCALE
                values = torch.cat([lat.to(values.dtype), values[:, 512:]], -1)
            return plain(cache, rows, values)

        M._write = fp8_write
    g = types.SimpleNamespace(config=cfg, phase="prefill", sparse_cap=M.SPARSE_CAP, group=_G1(), dfly=None)
    for fn in ("run_layer", "_select", "_compact", "_attend_sparse", "_attend", "_sparse", "prologue", "defers_hc"):
        setattr(g, fn, types.MethodType(getattr(M.Hy4Graph, fn), g))
    layers = torch.nn.ModuleList([M.DecoderLayer(cfg, i, "prefill", g.group) for i in range(cfg.num_hidden_layers)])
    for ly in layers:
        if not ly.dense:
            for name in ("router_pm", "sh_gate_up_pm"):
                if hasattr(ly.mlp, name):
                    delattr(ly.mlp, name)
    g.layers = layers
    maps = M.Hy4Graph.hf_weight_mappings(g, 0)
    root = torch.nn.Module()
    root.layers = layers
    load(root, maps, ckpt, 0)
    page = 1024
    rope = cfg.qk_rope_head_dim
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, rope, 2, dtype=torch.float32) / rope))
    pos = torch.arange(N)
    cos, sin = M.rope_cos_sin(pos, inv)
    caches = [torch.zeros(2 * page, cfg.compact_dim, dtype=torch.bfloat16) for _ in layers]
    icaches = {i: torch.zeros(2 * page, cfg.index_head_dim, dtype=torch.bfloat16) for i in range(len(layers))
               if cfg.indexer_full[i]}
    write = (pos + page)  # page 1
    key_rows = (torch.arange(page) + page)[None]
    valid = (pos[None, :] <= pos[:, None]).to(torch.uint8)
    step = (cos, sin, write, key_rows, valid, torch.ones(N))
    emb = ckpt["model.embed_tokens.weight"][ids.long()]
    streams = emb[:, None, :].expand(-1, cfg.hc_mult, -1).contiguous()
    state, outs = None, []
    rank0 = torch.zeros(1, dtype=torch.int32)
    for i, ly in enumerate(layers):
        streams, state = g.run_layer(ly, caches[i], icaches.get(i), streams, step, state, rank0, replicated=(i == 0))
        outs.append(streams)
    return outs, caches, icaches


def cp_run(cfg, ckpt, ids, rank):
    from sglang_neuron.models.hy4 import weights as W
    from sglang_neuron.models.hy4.prefill_cp import layer as CPL
    from sglang_neuron.models.hy4.prefill_cp import layout as L

    tp_pg = [dist.new_group(g) for g in L.tp_groups()][rank // 4]
    cp_all = [dist.new_group(g) for g in L.cp_groups()]
    cp_pg = cp_all[rank % 4]
    comm = CPL.Comm(tp_pg, cp_pg, dist.group.WORLD)
    root = torch.nn.Module()
    root.layers = torch.nn.ModuleList([CPL.CPDecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
    maps = {}
    for ly in root.layers:
        maps.update(ly.mappings(rank))
    load(root, maps, ckpt, rank)
    ctx_pages = N // L.GRANULE
    table = torch.arange(1, ctx_pages + 1, dtype=torch.int32)
    rope = cfg.qk_rope_head_dim
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, rope, 2, dtype=torch.float32) / rope))
    s = CPL.build_step(torch.arange(N), table, torch.tensor([N]), torch.tensor([rank]), inv, n=N, ctx_pages=ctx_pages)
    per = cfg.vocab_size // 64
    emb_w = W.vocab_rows_loader(per, cfg.hidden_size).load([ckpt["model.embed_tokens.weight"]], rank)
    x = CPL.embed_world(emb_w, ids, torch.tensor([rank]), comm, cfg.vocab_size, N)
    streams = x[:, None, :].expand(-1, cfg.hc_mult, -1).contiguous()
    lat = [torch.zeros((ctx_pages + 1) * L.SUB, 320, dtype=torch.bfloat16) for _ in root.layers]
    idx = [torch.zeros((ctx_pages + 1) * L.BLOCK, 128, dtype=torch.bfloat16) for _ in root.layers]
    kern = CPL.Kernels()
    sel, outs = None, []
    for i, ly in enumerate(root.layers):
        streams, sel = CPL.attention_block(ly, cfg, streams, s, sel, comm, kern, lat[i], idx[i] if ly.full else None,
                                           n=N, ctx_pages=ctx_pages, replicated=(i == 0))
        streams = CPL.mlp_block(ly, cfg, streams, s, comm, kern)
        outs.append(comm.world_gather(streams.contiguous(), 0))
    return outs, lat, idx, s


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(2)
    from sglang_neuron.models.hy4.config import Hy4Config
    from sglang_neuron.models.hy4.prefill_cp import kv_rows as KR
    from sglang_neuron.models.hy4.prefill_cp import layout as L

    cfg = Hy4Config(**CFG)
    ckpt = FakeCkpt(cfg)
    ids = torch.randint(0, cfg.vocab_size, (N,), generator=torch.Generator().manual_seed(5)).to(torch.int32)
    outs, lat, idx, s = cp_run(cfg, ckpt, ids, rank)
    # every rank's KV rows to rank 0
    kvd = {"lat": [l[s["lat_slots"]] for l in lat], "kvpos": s["pos"][s["kv"]], "pos": s["pos"],
           "idx": [i[s["idx_slots"]] for i in idx]}
    allkv = [None] * world
    dist.gather_object(kvd, allkv if rank == 0 else None, dst=0)
    if rank == 0:
        order = L.world_order(N)
        ref, rcache, ricache = reference(cfg, ckpt, ids)
        ok = True
        for i, (o, r) in enumerate(zip(outs, ref)):
            got = torch.empty_like(o)
            got[order] = o
            a, b = got.float().flatten(), r.float().flatten()
            cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
            rel = float((a - b).abs().max() / b.abs().max())
            print(f"layer {i}: streams cos {cos:.6f} max|d|/max|ref| {rel:.4f}", flush=True)
            ok &= cos > 0.999
        for i in range(cfg.num_hidden_layers):
            rows = torch.cat([d["lat"][i] for d in allkv])
            kpos = torch.cat([d["kvpos"] for d in allkv]).long()
            latv, pe = KR.unpack(rows)
            want = rcache[i][1024 + kpos]
            c_lat = float(torch.nn.functional.cosine_similarity(latv.float().flatten(), want[:, :512].float().flatten(),
                                                                dim=0))
            d_pe = float((pe.float() - want[:, 512:][:, KR.MLA_ROPE_TO_ROW].float()).abs().max())
            cover = torch.zeros(N, dtype=torch.int64)
            cover[kpos] += 1
            print(f"layer {i}: KV rows cover {bool((cover == 1).all())}, latent cos {c_lat:.6f}, k_pe max|d| {d_pe:.4f}")
            ok &= bool((cover == 1).all()) and c_lat > 0.999 and d_pe < 0.05
            if i in ricache:
                keys = torch.cat([d["idx"][i] for d in allkv[::4]])  # one TP rank of each CP index
                pos = torch.cat([d["pos"] for d in allkv[::4]]).long()
                dk = float((keys.float() - ricache[i][1024 + pos][:, KR.INDEX_TO_ROW].float()).abs().max())
                print(f"layer {i}: index keys max|d| {dk:.5f}")
                ok &= dk < 0.05
        print("PASS" if ok else "FAIL", flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
