"""Device kernels for the Hy4 TP x CP prefill layer (sglang_neuron/models/hy4/prefill_cp/layer.py Kernels hook):
the internal exact top-2048 indexer and the packed sparse MLA attention with Hy4 sinks (glm_kernels/), and a bitcast."""
import torch

LNC = 2


def _wrap(k):
    from torch_neuronx.nki_hop import wrap_nki

    return wrap_nki(k)


_BITCAST = None


def _bitcast_kernel():
    """Wrapped once, outside any trace (a wrap inside one breaks dynamo's graph)."""
    global _BITCAST
    if _BITCAST is None:
        import nki
        import nki.isa as nisa
        import nki.language as nl

        @nki.jit
        def _bitcast_bf16(data):
            v = data.view(nl.bfloat16)
            out = nl.ndarray(v.shape, nl.bfloat16, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=v)
            return out

        _BITCAST = _wrap(_bitcast_bf16)
    return _BITCAST


def bitcast(t, dtype):
    """fp8 [n, w] -> bf16 [n, w / 2] (same bytes) on the device; a view on the host."""
    if t.device.type == "cpu":
        return t.view(dtype)
    assert dtype == torch.bfloat16 and t.dtype == torch.float8_e4m3fn
    return _BITCAST[LNC](t)


def make_kernels(indexer=True, attention=True, moe=True, linear=True, live_gather=None):
    from sglang_neuron.models.hy4.prefill_cp import kv_rows as KR
    from sglang_neuron.models.hy4.prefill_cp import layout as L
    from sglang_neuron.models.hy4.prefill_cp.layer import Kernels

    _bitcast_kernel()
    k = Kernels(bitcast=bitcast)
    import os

    if live_gather is None:
        live_gather = os.environ.get("HY4CP_LIVE_GATHER", "0") == "1"
    if live_gather:
        # the context gathers of the live 16K-token pieces only (layer.attention_block: HY4CP_LIVE_GATHER)
        from hy4pf.glm_kernels.cp_key_pieces_gather import cp_key_pieces_gather_live
        from hy4pf.glm_kernels.tp_pieces_gather import tp_pieces_gather_live

        lat_k, key_k = _wrap(tp_pieces_gather_live), _wrap(cp_key_pieces_gather_live)
        cp_cells = tuple(tuple(g) for g in L.cp_groups())
        tp_cells = tuple(tuple(g) for g in L.tp_groups())

        def ctx_gather(local, live, pieces):
            return lat_k[LNC](local, live.reshape(1, 1).to(torch.int32), pieces=int(pieces), cp_cells=cp_cells,
                              tp_cells=tp_cells)

        def key_gather(local, live, pieces):
            return key_k[LNC](local, live.reshape(1, 1).to(torch.int32), pieces=int(pieces), block=L.BLOCK,
                              cp_cells=cp_cells)

        k.extras["ctx_gather"], k.extras["key_gather"] = ctx_gather, key_gather
    if indexer:
        from hy4pf.glm_kernels.prefill_indexer import indexer_prefill_topk

        ik = _wrap(indexer_prefill_topk)

        def run_indexer(q, k8, w, qpos, qvalid, vcs, live_tiles=False, live_rows=False, own_tile=None):
            # live_tiles / live_rows (layer.py: HY4CP_IDX_LIVE_TILES / HY4CP_IDX_LIVE_ROWS): the kernel skips the
            # query tiles / the row blocks without a computed row; own_tile ([1] int): the one 128-row tile whose
            # selections the caller reads. Without them the kernel call is the old one
            live = {k: True for k, on in (("live_tiles", live_tiles), ("live_rows", live_rows)) if on}
            if own_tile is not None:
                live["own_tile"] = own_tile.reshape(1).to(torch.int32)
            return ik[LNC](q, k8, w.to(torch.float32), qpos.to(torch.int32), qvalid.to(torch.int32),
                           vcs.reshape(1).to(torch.int32), torch.zeros_like(qpos, dtype=torch.int32), **live)

        k.indexer = run_indexer
    if attention:
        from hy4pf.glm_kernels.sparse_mla_prefill_packed_sinks import sparse_mla_prefill_packed_sinks

        ak = _wrap(sparse_mla_prefill_packed_sinks)

        def run_attention(ctx, sel, qa, qr, qpos, qv, vcs, sinks, scale, pieces=1):
            s2 = sinks.to(torch.float32).repeat(2).contiguous()  # the kernel's two queries a group
            return ak[LNC](ctx, sel.to(torch.int32), qa, qr, qpos.to(torch.int32), qv.to(torch.int32),
                           vcs.reshape(1).to(torch.int32), torch.zeros_like(qpos, dtype=torch.int32), s2,
                           float(scale), float(KR.KV_SCALE), L.CP, L.BLOCK, L.TP, int(pieces))

        k.attention = run_attention
    if moe:
        from hy4pf.glm_kernels.moe_cte_weights_outer import moe_fp8_weights_outer_kernel

        mk = _wrap(moe_fp8_weights_outer_kernel)

        def run_moe(x, aff, tpti, b2e, cond, gu, dn, B, limit, gu_s=None, dn_s=None):
            # per-channel FP8 weights with their scales, or bf16 (dequantized) weights with unit scales
            E, H, _, I = gu.shape
            one_gu = gu_s if gu_s is not None else torch.ones(E, 1, 2 * I, dtype=torch.float32, device=x.device)
            one_dn = dn_s if dn_s is not None else torch.ones(E, 1, H, dtype=torch.float32, device=x.device)
            return mk[LNC](hidden_states=x, expert_affinities_masked=aff.to(torch.bfloat16).reshape(-1, 1),
                           gate_up_proj_weight=gu, down_proj_weight=dn, token_position_to_id=tpti,
                           block_to_expert=b2e, conditions=cond, gate_up_proj_scale=one_gu,
                           down_proj_scale=one_dn, block_size=B, limit=float(limit))

        k.moe = run_moe
    if linear:
        from hy4pf.glm_kernels.fp8_block_linear import run_fp8_block_linear

        k.linear = lambda x, w, s: run_fp8_block_linear(x.to(torch.bfloat16), w, s)
    return k
