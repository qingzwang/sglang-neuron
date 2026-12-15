"""dfly_ref.py: a torch (CPU) reference of Hy4's DFly drafter over the decode giga kernel's caches.

The semantics are sglang_neuron/models/hy4/dfly.py's DFlyStep (the served drafter): a block of Q = 7 rows at
positions P .. P + 6 (P the bonus token's position): row 0 the bonus embedding fused with the target's final hidden of
the accepted row (norm(hc_head(streams)) at P - 1), rows 1-6 the mask token; 5 dense pre-norm layers, each an MLA
attention (sinks, sigmoid output gate) over its target layer's selected keys of the accepted row plus the block's own
keys up to the row (causal), the block keys written to / read from the cache format (k_pe bf16, latent e4m3 at
kv_scale); final norm; then the 6-step hidden-correction chain through the target's LM head (greedy).

Weights from the checkpoint, the block-FP8 ones dequantized, in the checkpoint's layout (reference.py's conventions:
interleaved RoPE pairs taken in halves order, as the kernel caches k_pe).
"""
from __future__ import annotations

import json

import ml_dtypes
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

BF16 = torch.bfloat16
CHECKPOINT = "/mnt/nvme/models/Hy4-FP8-text"
PREFIX = "model.dfly_layers"


def rms(x, w, eps):
    x32 = x.float()
    return w * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def rope_tables(pos, rd=64, theta=1.0e7):
    inv = 1.0 / (theta ** (torch.arange(0, rd, 2, dtype=torch.float) / rd))
    f = torch.as_tensor(pos)[:, None].float() * inv
    emb = torch.cat([f, f], dim=-1)
    return emb.cos().to(BF16), emb.sin().to(BF16)


def latent_byte_map():
    from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_attention_torch import _latent_byte_map

    return np.asarray(_latent_byte_map(512))


def unpack_rows(rows: np.ndarray, kv_scale: float, bmap=None) -> np.ndarray:
    """GK latent cache rows [n, 640] u8 -> [n, 576] fp32 = (latent 512, k_pe 64), the attention's compact order."""
    bmap = latent_byte_map() if bmap is None else bmap
    rows = np.ascontiguousarray(rows)
    kpe = rows[:, :128].copy().view(ml_dtypes.bfloat16).astype(np.float32) * kv_scale
    lat = rows[:, bmap].copy().view(ml_dtypes.float8_e4m3).astype(np.float32) * kv_scale
    return np.concatenate([lat, kpe], axis=1)


def quantize_like_cache(lat: torch.Tensor, kpe: torch.Tensor, kv_scale: float):
    """(latent, k_pe) through the cache's storage formats (e4m3 / kv_scale clamped at 240, bf16 / kv_scale)."""
    q = np.clip(lat.float().numpy() / kv_scale, -240, 240).astype(ml_dtypes.float8_e4m3).astype(np.float32) * kv_scale
    k = (kpe.float() / kv_scale).to(BF16).float() * kv_scale
    return torch.from_numpy(q), k


class DFlyRef:
    def __init__(self, path: str = CHECKPOINT, lm_head: bool = True):
        self.cfg = json.load(open(f"{path}/config.json"))
        self.map = json.load(open(f"{path}/model.safetensors.index.json"))["weight_map"]
        self.path = path
        self.files = {}
        c = self.cfg
        self.eps = c["rms_norm_eps"]
        self.nl = c["dfly_num_hidden_layers"]
        self.Q = c["dfly_block_size"]
        self.mask_id = c["dfly_mask_token_id"]
        self.kv_layers = list(c["dfly_target_kv_layers"])
        rd = c["qk_rope_head_dim"]
        self.halves = torch.cat([torch.arange(0, rd, 2), torch.arange(1, rd, 2)])
        self.L = []
        for i in range(self.nl):
            p = f"{PREFIX}.{i}"
            a = f"{p}.self_attn"
            self.L.append({
                "in_ln": self.get(f"{p}.input_layernorm.weight", BF16),
                "post_ln": self.get(f"{p}.post_attention_layernorm.weight", BF16),
                "q_a": self.lin(f"{a}.q_a_proj"), "q_a_ln": self.get(f"{a}.q_a_layernorm.weight", BF16),
                "q_b": self.lin(f"{a}.q_b_proj"), "kv_a": self.lin(f"{a}.kv_a_proj_with_mqa"),
                "kv_a_ln": self.get(f"{a}.kv_a_layernorm.weight", BF16), "kv_b": self.lin(f"{a}.kv_b_proj"),
                "gate": self.lin(f"{a}.linear_gate"), "o": self.lin(f"{a}.o_proj"),
                "sinks": self.get(f"{a}.learnable_sink_param", torch.float32),
                "mlp_g": self.lin(f"{p}.mlp.gate_proj"), "mlp_u": self.lin(f"{p}.mlp.up_proj"),
                "mlp_d": self.lin(f"{p}.mlp.down_proj")})
        self.final_norm = self.get(f"{PREFIX}.final_norm.weight", BF16)
        self.enorm = self.get(f"{PREFIX}.mtp_fusion.enorm.weight", BF16)
        self.hnorm = self.get(f"{PREFIX}.mtp_fusion.hnorm.weight", BF16)
        self.eh_proj = self.get(f"{PREFIX}.mtp_fusion.eh_proj.weight", BF16)  # [H, 2H]
        self.fusion_gate = self.get(f"{PREFIX}.mtp_fusion.gate", BF16)
        self.hidden_norm = self.get(f"{PREFIX}.hidden_correction.hidden_norm.weight", BF16)
        self.embed_norm = self.get(f"{PREFIX}.hidden_correction.embed_norm.weight", BF16)
        self.cg = self.lin(f"{PREFIX}.hidden_correction.gate_proj")
        self.cu = self.lin(f"{PREFIX}.hidden_correction.up_proj")
        self.cd = self.lin(f"{PREFIX}.hidden_correction.down_proj")
        self.model_norm = self.get("model.norm.weight", BF16)
        self.embed = self._slice("model.embed_tokens.weight")
        self.lm_head = self.get("lm_head.weight", torch.float32) if lm_head else None

    # -- checkpoint ------------------------------------------------------------------------------------------------
    def _file(self, key):
        f = self.map[key]
        if f not in self.files:
            self.files[f] = safe_open(f"{self.path}/{f}", "pt")
        return self.files[f]

    def _slice(self, key):
        return self._file(key).get_slice(key)

    def get(self, key, dtype=None):
        t = self._file(key).get_tensor(key)
        return t if dtype is None else t.to(dtype)

    def lin(self, prefix):
        """[out, in] bf16, dequantized from its block scales (partial edge blocks allowed)."""
        w = self.get(f"{prefix}.weight")
        sk = f"{prefix}.weight_scale"
        if sk in self.map:
            s = self.get(sk).float()
            o, i = w.shape
            s = s.repeat_interleave(128, 0)[:o].repeat_interleave(128, 1)[:, :i]
            w = w.float() * s
        return w.to(BF16)

    def embed_rows(self, ids):
        return torch.stack([self.embed[int(i):int(i) + 1][0] for i in ids]).to(BF16)

    # -- drafter ---------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def draft(self, hidden_mix: torch.Tensor, bonus: int, P: int, hist: list, kv_scale: float = 0.125,
              return_hidden: bool = False):
        """Drafts [Q - 1] of one request: ``hidden_mix`` [H] the target's hc_head mix of the accepted row (before the
        final norm: the GK's ``out``), ``bonus`` the new bonus token at position ``P``, ``hist[i]`` [K_i, 576] fp32
        (latent, k_pe) the cache rows draft layer i attends besides the block (the target layer's selection of the
        accepted row)."""
        c = self.cfg
        Q, eps = self.Q, self.eps
        H, nope, rd, v = c["num_attention_heads"], c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
        lat_dim = c["kv_lora_rank"]
        hidden = rms(hidden_mix.to(BF16)[None], self.model_norm, eps)  # [1, H]
        ids = [bonus] + [self.mask_id] * (Q - 1)
        x = self.embed_rows(ids)  # [Q, H]
        x0 = x[0:1]
        fused = torch.cat([rms(x0, self.enorm, eps), rms(hidden, self.hnorm, eps)], dim=-1) @ self.eh_proj.t()
        x = torch.cat([x0 + self.fusion_gate * fused, x[1:]], dim=0)
        cos, sin = rope_tables(torch.arange(P, P + Q))
        causal = torch.ones(Q, Q, dtype=torch.bool).tril()
        scale = (nope + rd) ** -0.5
        for i, Lw in enumerate(self.L):
            h = rms(x, Lw["in_ln"], eps)
            q_lat = rms(h @ Lw["q_a"].t(), Lw["q_a_ln"], eps)
            q = (q_lat @ Lw["q_b"].t()).view(Q, H, nope + rd)
            q_nope = q[..., :nope]
            q_pe = q[..., nope:][..., self.halves]
            q_pe = q_pe * cos[:, None] + rotate_half(q_pe) * sin[:, None]
            ckv = h @ Lw["kv_a"].t()
            lat = rms(ckv[:, :lat_dim], Lw["kv_a_ln"], eps)
            k_pe = ckv[:, lat_dim:][:, self.halves]
            k_pe = k_pe * cos + rotate_half(k_pe) * sin
            lat_q, kpe_q = quantize_like_cache(lat, k_pe, kv_scale)  # the block's keys as the cache holds them
            kvb = Lw["kv_b"].view(H, nope + v, lat_dim)
            w_uk, w_uv = kvb[:, :nope], kvb[:, nope:]
            q_abs = torch.einsum("thd,hdr->thr", q_nope.float(), w_uk.float())  # [Q, H, 512]
            hk = torch.as_tensor(hist[i], dtype=torch.float32)  # [K, 576]
            keys_lat = torch.cat([hk[:, :lat_dim], lat_q], dim=0)  # [K + Q, 512]
            keys_pe = torch.cat([hk[:, lat_dim:], kpe_q], dim=0)
            s = (torch.einsum("thr,kr->thk", q_abs, keys_lat) + torch.einsum("thd,kd->thk", q_pe.float(), keys_pe))
            s = s * scale
            K = hk.shape[0]
            allowed = torch.cat([torch.ones(Q, K, dtype=torch.bool), causal], dim=1)  # [Q, K + Q]
            s = s.masked_fill(~allowed[:, None, :], float("-inf"))
            sinks = Lw["sinks"][None, :, None].expand(Q, H, 1)
            p = torch.softmax(torch.cat([s, sinks], dim=-1), dim=-1)[..., :-1]
            o_lat = torch.einsum("thk,kr->thr", p, keys_lat)  # [Q, H, 512]
            vals = torch.einsum("thr,hdr->thd", o_lat, w_uv.float())  # [Q, H, v]
            gate = torch.sigmoid((h @ Lw["gate"].t()).float()).view(Q, H, v)
            attn = (vals * gate).to(BF16).reshape(Q, H * v) @ Lw["o"].t()
            x = x + attn
            h2 = rms(x, Lw["post_ln"], eps)
            x = x + (F.silu(h2 @ Lw["mlp_g"].t()) * (h2 @ Lw["mlp_u"].t())) @ Lw["mlp_d"].t()
        hs = rms(x, self.final_norm, eps)
        drafts, hks = self.chain(hs, bonus)
        if return_hidden:
            return drafts, hs, hks
        return drafts

    @torch.no_grad()
    def chain(self, hs: torch.Tensor, bonus: int):
        """The hidden-correction chain over a block's final-normed hidden rows ``hs`` [>= Q, H]: (drafts, corrected
        hidden [Q - 1, H])."""
        eps = self.eps
        hs = hs.to(BF16)
        prev = bonus
        drafts, hks = [], []
        for k in range(self.Q - 1):
            e = self.embed_rows([prev])
            hk = hs[k + 1:k + 2]
            inp = torch.cat([rms(hk, self.hidden_norm, eps), rms(e, self.embed_norm, eps)], dim=-1)
            hk = hk + (F.silu(inp @ self.cg.t()) * (inp @ self.cu.t())) @ self.cd.t()
            hks.append(hk)
            logits = hk.float() @ self.lm_head.t()
            prev = int(logits.argmax(-1))
            drafts.append(prev)
        return drafts, torch.cat(hks)
