"""Hy4CPPrefillRuntime: the prefill family of sglang-neuron's Hy4 host run on the TP4 x CP16 layout
(sglang_neuron/models/hy4/prefill_cp) with its own weights and KV pool.

Hosted by SGLANG_NEURON_EXTERNAL_RUNTIME_PREFILL=serve.runtime:Hy4CPPrefillRuntime and
SGLANG_NEURON_SKIP_GRAPH_WEIGHTS=prefill (PYTHONPATH holds /mnt/nvme/work/hy4pf). A step is the prologue (embedding,
the step's addressing, layers 0 and 1), one group program called once a group of 4 layers over that group's weights,
and the head (hc_head, norm, the vocabulary shard of the sampled row's logits) followed by the platform's device
sampler. Each program exists once per context bucket (HY4CP_CTX_BUCKETS, tokens), the chunk is SGLang's prefill bucket
(--chunked-prefill-size, a multiple of 512).

SGLang addressing: --page-size 512 (one 32-token block on each of the 16 CP indices), so SGLang's page p is page p of
this runtime's pool on every rank: MLA packed rows [pages x 8, 320] bf16 words (each rank its TP sub-block) and index keys
[pages x 32, 128] bf16 a full layer. A chunk's prior is a whole number of pages."""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

import torch
from torch import nn

from sglang_neuron.models.hy4.runtime import Hy4StagedRuntime

from serve import nrt_prof as _nrt_prof
# HY4_PROF_DIR (serve/nrt_prof.py): a device profile of the first chunk of >= HY4_PROF_CHUNK tokens (16384) whose prior
# context is >= HY4_PROF_MIN_ACTIVE tokens, past HY4_PROF_MIN_STEP chunk steps
PROF_CHUNK = int(os.environ.get("HY4_PROF_CHUNK", "16384"))

logger = logging.getLogger(__name__)
CTX_BUCKETS = tuple(int(b) for b in os.environ.get("HY4CP_CTX_BUCKETS", "16384,65536").split(",") if b.strip())
# the chunk programs below SGLang's chunk (each a multiple of 2048: the indexer's 128-row query tiles a CP index); a
# chunk runs in the smallest that holds it
CHUNKS = tuple(int(b) for b in os.environ.get("HY4CP_CHUNKS", "4096").split(",") if b.strip())
# HY4CP_TIMING=1: rank 0 logs each program's device time (a sync after each) and the step's host overhead
TIMING = os.environ.get("HY4CP_TIMING") == "1"
# HY4CP_DUMP_DIR=<dir>: after each step every rank saves the request's pool rows (its pages: 78 layers of 640-byte
# latent rows, 21 full layers of index keys) with the page table, the chunk's start and length (debugging the PD rows)
DUMP_DIR = os.environ.get("HY4CP_DUMP_DIR", "")
# HY4CP_DUMP_TOTAL=<tokens>: dump only the step that completes a request of this many tokens (prior + chunk)
DUMP_TOTAL = int(os.environ.get("HY4CP_DUMP_TOTAL", "0") or 0)
# HY4CP_MEMLOG=1: the torch-neuronx allocator's bytes (allocated / reserved / peak) at each build stage and after the
# warm-up and each of the first steps (HBM attribution; neuron-monitor shows the runtime's side)
MEMLOG = os.environ.get("HY4CP_MEMLOG") == "1"


def memlog(tag, rank=0):
    if not MEMLOG or rank not in (0, 63):
        return
    try:
        st = torch.neuron.memory_stats()
        g = lambda k: st.get(k, 0) / 1e9  # noqa: E731
        logger.info("HY4CP_MEM %s rank %d: allocated %.3f GB, reserved %.3f GB, peak allocated %.3f GB, "
                    "peak reserved %.3f GB", tag, rank, g("allocated_bytes.all.current"),
                    g("reserved_bytes.all.current"), g("allocated_bytes.all.peak"), g("reserved_bytes.all.peak"))
    except Exception as error:  # noqa: BLE001
        logger.info("HY4CP_MEM %s: %s", tag, error)


class _Head(nn.Module):
    """The sampler's graph: the sampled row's logits shard [1, V / 64] from the step's final residual streams."""

    def __init__(self, root, cfg, comm, inv_order, rows: int, lm_head_tp_group, rank_t):
        super().__init__()
        self.__dict__["root"] = root
        self.__dict__["comm"] = comm
        self.cfg_ = cfg
        self.config = cfg
        self.lm_head_tp_group = lm_head_tp_group
        self.__dict__["inv"] = inv_order
        self.rows = rows
        self.__dict__["rank_t"] = rank_t

    def forward(self, streams, positions, sampling_positions):
        import torch.distributed._functional_collectives as funcol

        root, cfg = self.root, self.cfg_
        g = self.inv.index_select(0, sampling_positions.reshape(-1)[:1].to(torch.int64))
        owner = torch.div(g, self.rows, rounding_mode="trunc")
        row = g - owner * self.rows
        mine = (owner == self.rank_t.reshape(1).to(torch.int64)).to(streams.dtype)
        x = streams.index_select(0, row) * mine[:, None, None]
        x = funcol.all_reduce(x.contiguous(), "sum", self.comm.world_pg)
        h = root.norm(root.hc_head.head(x))
        logits = h.float() @ root.lm_head.float().t()
        per = root.lm_head.shape[0]
        ids = torch.arange(per, device=logits.device)[None] + self.rank_t.reshape(1, 1).to(torch.int64) * per
        return torch.where(ids < cfg.vocab_size, logits, torch.full_like(logits, -1e30))


class CPStoreView:
    """The runtime's KV pool as models/hy4/kv.py's accounting pool reads a store for a PD transfer."""

    def __init__(self, latent, index, block, index_layers, page, pages):
        self._latent, self.index, self.block, self.index_layers = latent, index, block, tuple(index_layers)
        # HiCache's host tier (models/hy4/kv.py Hy4HostPool) views each region as [pages, block, width]: SGLang's
        # 512-token page p is rows [p * block, (p + 1) * block) of every region on every rank
        self.page, self.pages = int(page), int(pages)
        self._seen = False

    @property
    def latent(self):
        if not self._seen:
            self._seen = True
            logger.info("Hy4 CP prefill: PD regions read (%d + %d)", len(self._latent), len(self.index))
        return self._latent


class _CPStep:
    """The step as the runtime calls its compiled graph (``**kwargs``): one context bucket's programs."""

    def __init__(self, rt):
        self.rt = rt
        self.warmed = False

    def __call__(self, **kwargs):
        rt = self.rt
        cp = kwargs["cp_inputs"]
        if not self.warmed:
            # the warm-up compiles every (chunk, context) program set, each on its own warm inputs, the served last
            out = None
            for (n, b) in sorted(rt.cp_programs):
                out = rt.run_bucket(n, b, rt.warm_inputs(n), dict(kwargs, sampling_positions=rt.warm_sampling(n)))
                memlog(f"after-warm-{n}-{b}", int(rt.tp_rank))
            self.warmed = True
            out = rt.run_bucket(kwargs["cp_n"], kwargs["cp_ctx"], cp, kwargs)
        else:
            out = rt.run_bucket(kwargs["cp_n"], kwargs["cp_ctx"], cp, kwargs)
        if DUMP_DIR:
            rt.dump_rows()
        rt.cp_steps = getattr(rt, "cp_steps", 0) + 1
        if rt.cp_steps <= 8:
            memlog(f"after-step-{rt.cp_steps}-n{kwargs['cp_n']}-ctx{kwargs['cp_ctx']}", int(rt.tp_rank))
        return out


class Hy4CPPrefillRuntime(Hy4StagedRuntime):
    def build_compiled(self):
        if self.graphs != "prefill":
            return super().build_compiled()
        import torch._dynamo

        from sglang_neuron.backend import stack
        from sglang_neuron.model_executor import program_fence
        from sglang_neuron.model_executor.graph_runner import _NO_EAGER_FALLBACK
        from sglang_neuron.model_executor.runtime_init import neuron_device
        from sglang_neuron.models.host import SampledExecution
        from sglang_neuron.models.hy4 import weights as W
        from sglang_neuron.models.hy4.config import DTYPE
        from sglang_neuron.models.hy4.prefill_cp import layer as CPL
        from sglang_neuron.models.hy4.prefill_cp import layout as L
        from sglang_neuron.parallel.state import _make_group
        from sglang_neuron.utils.checkpoints import SafetensorsCheckpoint
        from sglang_neuron.utils.weight_loader import set_weight_loader

        torch._dynamo.config.cache_size_limit = 2**62
        torch._dynamo.config.accumulated_cache_size_limit = 2**62
        options = self._compile_options()
        self.compiler_args = options.pop("compiler_args")
        options = {**options, **_NO_EAGER_FALLBACK}
        backend = stack.compile_backend_name(cpu_mode=False)

        def compile_fn(fn, tensor_guards_only=False):
            opts = dict(options)
            if tensor_guards_only:
                opts["guard_filter_fn"] = torch.compiler.keep_tensor_guards_unsafe
            return torch.compile(fn, backend=backend, fullgraph=True, dynamic=False, options=opts)

        sampled = isinstance(self.execution_model, SampledExecution)
        graph = self.execution_model.model_graph if sampled else self.execution_model
        cfg = graph.config
        rank, world = int(self.tp_rank), int(self.tp_size)
        if world != L.WORLD:
            raise ValueError(f"Hy4CPPrefillRuntime runs on {L.WORLD} ranks, not {world}")
        if int(self.block_size) != L.GRANULE:
            raise ValueError(f"Hy4CPPrefillRuntime needs --page-size {L.GRANULE}, got {self.block_size}")
        self.cp_chunk = int(self.buckets.prefill_token_buckets[-1])
        L.check_chunk(self.cp_chunk)
        dev = neuron_device()
        self.cp_dev = dev
        memlog("build-start", rank)
        self._release_base_store()
        memlog("after-release-base-store", rank)
        t0 = time.time()
        # the TP x CP groups (every rank builds them in the same order)
        wg = _make_group([list(range(world))], rank, "hy4cp_world")
        tg = _make_group(L.tp_groups(), rank, "hy4cp_tp")
        cg = _make_group(L.cp_groups(), rank, "hy4cp_cp")
        comm = CPL.Comm(tg.device_group, cg.device_group, wg.device_group)
        self.cp_comm = comm
        from hy4pf.kernels import make_kernels

        kern = make_kernels()

        class Root(nn.Module):
            def __init__(self):
                super().__init__()
                from sglang_neuron.models.hy4.model import HyperConnection
                from sglang_neuron.models.transformer.model import RMSNorm

                per = -(-cfg.vocab_size // L.WORLD)
                self.embed = nn.Parameter(torch.empty(per, cfg.hidden_size, dtype=DTYPE))
                self.lm_head = nn.Parameter(torch.empty(per, cfg.hidden_size, dtype=DTYPE))
                set_weight_loader(self.embed, W.vocab_rows_loader(per, cfg.hidden_size))
                set_weight_loader(self.lm_head, W.vocab_rows_loader(per, cfg.hidden_size))
                self.layers = nn.ModuleList([CPL.CPDecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
                self.hc_head = HyperConnection(cfg, cfg.hc_mult)
                self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

        with torch.device("meta"):
            root = Root()
        for layer in root.layers:  # loaders whose index tensors were built under the meta device
            set_weight_loader(layer.self_attn.q_b, CPL._tp_rank(W.q_b_loader(cfg, layer.self_attn.heads)))
        maps = {"embed": "model.embed_tokens.weight", "lm_head": "lm_head.weight", "norm.weight": "model.norm.weight",
                "hc_head.fn": "model.hc_head.hc_head_fn", "hc_head.base": "model.hc_head.hc_head_base",
                "hc_head.scale": "model.hc_head.hc_head_scale"}
        for layer in root.layers:
            maps.update(layer.mappings(rank))
        path = self.sgl_model.hf_config._name_or_path
        st = SafetensorsCheckpoint(path).load_sharded_pipelined(rank, world, root, maps, dev).state_dict
        root.load_state_dict(st, strict=False, assign=True)
        del st
        rope = cfg.qk_rope_head_dim
        self.cp_inv_freq = (1.0 / (cfg.rope_theta ** (torch.arange(0, rope, 2).float() / rope))).to(dev)
        missing = [k for k, p in root.named_parameters() if p.device.type == "meta"]
        if missing:
            raise RuntimeError(f"Hy4CPPrefillRuntime: unloaded parameters {missing[:4]}")
        for p in root.parameters():
            p.requires_grad_(False)
        self.cp_root = root
        memlog("after-weights", rank)
        logger.info("Hy4 CP prefill: rank %d weights %.2f GiB loaded in %.0fs", rank,
                    sum(p.numel() * p.element_size() for p in root.parameters()) / 2**30, time.time() - t0)
        # the KV pool: SGLang's pages (its reserved page 0 included)
        pool_tokens = int(getattr(self.model_runner, "max_total_num_tokens", 0) or 0) or int(
            os.environ.get("HY4CP_POOL_TOKENS", "1048576"))
        pages = pool_tokens // L.GRANULE + 2
        self.cp_lat = [torch.zeros(pages * L.SUB, 320, dtype=DTYPE, device=dev) for _ in root.layers]
        fulls = [i for i in range(cfg.num_hidden_layers) if cfg.indexer_full[i]]
        self.cp_idx = {i: torch.zeros(pages * L.BLOCK, 128, dtype=DTYPE, device=dev) for i in fulls}
        logger.info("Hy4 CP prefill: KV pool %d pages (%d tokens), %.2f GiB a rank", pages, pages * L.GRANULE,
                    (sum(t.numel() for t in self.cp_lat) + sum(t.numel() for t in self.cp_idx.values())) * 2 / 2**30)
        memlog("after-pool", rank)
        self._bind_pd_store(pages, fulls, L)
        # the context buckets this server needs: each a whole number of pages, the last covering the context
        max_len = int(self.buckets.max_model_len)
        # each a power-of-two number of pages (the sparse attention kernel's context map) and a multiple of 4096 keys
        # (the indexer's key tiles); the last one covers the context
        def pow2_pages(t):
            p = 1
            while p * L.GRANULE < t:
                p *= 2
            return p * L.GRANULE

        buckets = sorted({pow2_pages(b) for b in CTX_BUCKETS if b < max_len} | {pow2_pages(max_len)})
        self.ctx_buckets = [b for b in buckets if b >= max(self.cp_chunk, 4096)]
        self.cp_programs = {}
        groups = [list(range(2 + 4 * g, 6 + 4 * g)) for g in range((cfg.num_hidden_layers - 2) // 4)]
        self.cp_groups = groups
        self.cp_rank_t = torch.tensor([rank], dtype=torch.int64, device=dev)
        mode = getattr(self.execution_model, "mode", "greedy")
        self.cp_chunks = sorted({c for c in CHUNKS if c < self.cp_chunk and c % 2048 == 0} | {self.cp_chunk})
        self.cp_heads = {}
        for n in self.cp_chunks:
            order = L.world_order(n)
            inv = torch.empty_like(order)
            inv[order] = torch.arange(n)
            head = _Head(root, cfg, comm, inv.to(dev), n // L.WORLD, graph.lm_head_tp_group, self.cp_rank_t)
            self.cp_heads[n] = compile_fn(SampledExecution(head, mode) if sampled else head)
            for b in self.ctx_buckets:
                if b >= max(n, 4096):
                    self.cp_programs[(n, b)] = self._programs(n, b, root, cfg, comm, kern, compile_fn, CPL, L)
        self.staged = None
        self.compiled = program_fence.wrap_compiled(_CPStep(self), programs=3 * len(self.cp_programs))
        self.direct_submit = None
        self.direct_launch = None
        logger.info("Hy4 CP prefill: chunks %s, context buckets %s, programs %s, %d groups of 4", self.cp_chunks,
                    self.ctx_buckets, sorted(self.cp_programs), len(groups))

    def _release_base_store(self):
        """Free Hy4's own context-parallel KV store (models/hy4/kv.py, sized by --max-total-tokens: ~0.8 KB a token a
        rank, 1.7 GB at 2M tokens), which no graph of this runtime reads, before this runtime's weights and pool."""
        import gc

        freed = 0
        holders = [getattr(self, "sgl_model", None), getattr(self.model_runner, "model", None)]
        for owner in holders:
            store = getattr(owner, "kv_store", None)
            if store is None:
                continue
            freed = max(freed, sum(t.numel() * t.element_size() for t in list(store.latent) + list(store.index)))
            store.latent, store.index = [], []
            for g in (getattr(owner, "model_graphs", None) or {}).values():
                for layer in getattr(g, "layers", []):
                    attn = getattr(layer, "self_attn", None)
                    if attn is not None:
                        attn.cache, attn.index_cache = None, None
        gc.collect()
        try:
            torch.neuron.empty_cache()
        except Exception:  # noqa: BLE001 - an allocator without the call keeps the freed blocks for reuse
            pass
        logger.info("Hy4 CP prefill: released Hy4's own KV store (%.2f GiB a rank)", freed / 2**30)

    def _bind_pd_store(self, pages, fulls, L):
        """The PD transfer's source regions: this runtime's pool on the accounting pool (models/hy4/kv.py reads its
        ``hy4_store``): 78 latent regions of 5120 B a page, then 21 index regions of 8192 B a page; and the NIXL send
        side (serve/handoff.py)."""
        from sglang_neuron.models.hy4.prefill_cp import kv_rows as KR

        pool = None
        for owner in (self.model_runner, getattr(self, "sgl_model", None)):
            pool = getattr(owner, "token_to_kv_pool", None)
            if pool is not None:
                break
        if pool is None or not hasattr(type(pool), "hy4_store"):
            logger.warning("Hy4 CP prefill: no Hy4 accounting pool to bind (%s): PD sends have no source", type(pool))
        else:
            pool.hy4_store = CPStoreView(self.cp_lat, [self.cp_idx[i].view(pages * L.SUB, -1) for i in fulls],
                                         L.SUB, fulls, L.GRANULE, pages)
            logger.info("Hy4 CP prefill: PD source regions bound (%d latent x %d B, %d index x %d B, %d pages)",
                        len(self.cp_lat), L.SUB * 640, len(fulls), L.BLOCK * 256,
                        pages)
        from serve import handoff

        handoff.install(KR.KV_SCALE)

    def dump_rows(self):
        """HY4CP_DUMP_DIR: this rank's rows of the last step's request pages (host side; no program changes)."""
        last = getattr(self, "cp_last", None)
        if last is None:
            return
        from sglang_neuron.models.hy4.prefill_cp import layout as L

        table, start, n_real, ids = last
        if DUMP_TOTAL and start + n_real != DUMP_TOTAL:
            self.cp_last = None
            return
        pages = -(-(start + n_real) // L.GRANULE)
        pt = table[:pages].to(torch.int64)
        lat_rows = (pt[:, None] * L.SUB + torch.arange(L.SUB)[None]).reshape(-1).to(self.cp_dev)
        idx_rows = (pt[:, None] * L.BLOCK + torch.arange(L.BLOCK)[None]).reshape(-1).to(self.cp_dev)
        lat = torch.stack([c.index_select(0, lat_rows) for c in self.cp_lat]).cpu()  # [78, pages*8, 320] bf16 words
        fulls = sorted(self.cp_idx)
        idx = torch.stack([self.cp_idx[i].index_select(0, idx_rows) for i in fulls]).cpu()  # [21, pages*32, 128]
        self.cp_dump_n = getattr(self, "cp_dump_n", 0) + 1
        d = os.path.join(DUMP_DIR, f"step{self.cp_dump_n:03d}")
        os.makedirs(d, exist_ok=True)
        torch.save({"rank": int(self.tp_rank), "pages": pt, "start": start, "n_real": n_real, "ids": ids,
                    "lat": lat.view(torch.uint8), "idx": idx, "full_layers": fulls}, os.path.join(d, f"r{int(self.tp_rank)}.pt"))
        self.cp_last = None

    def warm_inputs(self, n):
        """A warm-up chunk of n tokens at position 0 over SGLang's reserved page 0 (it writes nothing live)."""
        from sglang_neuron.backend.device_io import upload_many
        from sglang_neuron.models.hy4.prefill_cp import layout as L

        width = self.ctx_buckets[-1] // L.GRANULE + n // L.GRANULE
        return tuple(upload_many([torch.ones(n, dtype=torch.int32), torch.arange(n, dtype=torch.int32),
                                  torch.zeros(width, dtype=torch.int32), torch.tensor([n], dtype=torch.int32)],
                                 self.cp_dev))

    def warm_sampling(self, n):
        from sglang_neuron.backend.device_io import upload

        return upload(torch.tensor([n - 1], dtype=torch.long), self.cp_dev)

    def _programs(self, n, ctx_tokens, root, cfg, comm, kern, compile_fn, CPL, L):
        ctx_pages = ctx_tokens // L.GRANULE
        inv_freq = self.cp_inv_freq

        def prologue(ids_, pos_, tbl_, val_, rk, lat0, lat1, idx0, idx1):
            s = CPL.build_step(pos_, tbl_, val_, rk, inv_freq, n=n, ctx_pages=ctx_pages)
            x = CPL.embed_world(root.embed, ids_, rk, comm, cfg.vocab_size, n)
            streams = x[:, None, :].expand(-1, cfg.hc_mult, -1).contiguous()
            sel = None
            for i, lc, ic in zip((0, 1), (lat0, lat1), (idx0, idx1)):
                ly = root.layers[i]
                streams, sel = CPL.attention_block(ly, cfg, streams, s, sel, comm, kern, lc, ic, n=n,
                                                   ctx_pages=ctx_pages, replicated=(i == 0))
                streams = CPL.mlp_block(ly, cfg, streams, s, comm, kern)
            return streams, sel, s

        class GroupMod(nn.Module):
            def __init__(self, ids, template):
                super().__init__()
                if template:
                    with torch.device("meta"):
                        self.layers = nn.ModuleList([CPL.CPDecoderLayer(cfg, i) for i in ids])
                else:
                    self.layers = nn.ModuleList([root.layers[i] for i in ids])

            def forward(self, streams, sel, s, lats, idxs):
                it = iter(idxs)
                for j, ly in enumerate(self.layers):
                    ic = next(it) if ly.full else None
                    streams, sel = CPL.attention_block(ly, cfg, streams, s, sel, comm, kern, lats[j], ic, n=n,
                                                       ctx_pages=ctx_pages)
                    streams = CPL.mlp_block(ly, cfg, streams, s, comm, kern)
                return streams, sel

        template = GroupMod(self.cp_groups[0], True)
        if not hasattr(self, "cp_gparams"):
            self.cp_gparams = [dict(GroupMod(ids, False).named_parameters()) for ids in self.cp_groups]
            self.cp_glats = [[self.cp_lat[i] for i in ids] for ids in self.cp_groups]
            self.cp_gidxs = [[self.cp_idx[i] for i in ids if i in self.cp_idx] for ids in self.cp_groups]

        def group_fn(params, streams, sel, s, lats, idxs):
            return torch.func.functional_call(template, params, (streams, sel, s, lats, idxs))

        return compile_fn(prologue), compile_fn(group_fn, tensor_guards_only=True)

    def run_bucket(self, n, ctx_tokens, cp, kwargs):
        cpro, cgrp = self.cp_programs[(n, ctx_tokens)]
        self._prof_steps = getattr(self, "_prof_steps", 0) + 1
        _nrt_prof.window(self._prof_steps, getattr(self, "_prof_start", 0) if n >= PROF_CHUNK else -1, self.tp_rank)
        ids_d, pos_d, tbl_d, val_d = cp
        lat, idx = self.cp_lat, self.cp_idx
        timing = TIMING and self.tp_rank == 0
        t = [time.perf_counter()]
        mark = (lambda x: (x.reshape(-1)[:1].to("cpu"), t.append(time.perf_counter()))) if timing else (lambda x: None)
        streams, sel, s = cpro(ids_d, pos_d, tbl_d, val_d, self.cp_rank_t, lat[0], lat[1], idx[0], idx[1])
        mark(streams)
        for gi in range(len(self.cp_groups)):
            streams, sel = cgrp(self.cp_gparams[gi], streams, sel, s, self.cp_glats[gi], self.cp_gidxs[gi])
            mark(streams)
        head_kwargs = {k: v for k, v in kwargs.items() if k.startswith("sampling_")}
        out = self.cp_heads[n](streams=streams, positions=kwargs["positions"], **head_kwargs)
        if timing:
            t.append(time.perf_counter())
            g = [(t[i + 1] - t[i]) * 1e3 for i in range(1, len(t) - 2)]
            logger.info("Hy4 CP timing chunk %d ctx %d: prologue %.1f, groups %.1f (%.1f-%.1f), head+launch %.1f ms",
                        n, ctx_tokens, (t[1] - t[0]) * 1e3, sum(g), min(g), max(g), (t[-1] - t[-2]) * 1e3)
        return out

    def build_model_inputs(self, md, token_ids, bucket, temperatures=None, token_plan=None, seeds=None,
                           filters=None, *, context=None):
        out = super().build_model_inputs(md, token_ids, bucket, temperatures, token_plan, seeds, filters,
                                         context=context)
        if self.graphs != "prefill":
            return out
        from sglang_neuron.backend.device_io import upload_many
        from sglang_neuron.models.hy4.prefill_cp import layout as L

        n_real = int(md.num_tokens)
        start = int(md.positions[0]) if n_real else 0
        self._prof_start = start
        if start % L.GRANULE:
            raise RuntimeError(f"Hy4 CP prefill: a chunk at prior {start}, not a whole {L.GRANULE}-token page")
        T = next(c for c in self.cp_chunks if c >= n_real)  # this runtime's chunk program, not SGLang's bucket
        out["cp_n"] = T
        ids = torch.zeros(T, dtype=torch.int32)
        ids[:n_real] = token_ids.reshape(-1)[:n_real].to(torch.int32)
        pos = (torch.arange(T, dtype=torch.int32) + start)
        width = self.ctx_buckets[-1] // L.GRANULE + T // L.GRANULE
        table = torch.full((width,), -1, dtype=torch.int32)
        bt = md.block_table[0]
        w = min(int(bt.shape[0]), width)
        table[:w] = bt[:w].to(torch.int32)
        valid = torch.tensor([max(n_real, 1)], dtype=torch.int32)
        out["cp_inputs"] = tuple(upload_many([ids, pos, table, valid], self.cp_dev))
        self.cp_last = (table.clone(), int(start), int(n_real), ids[:n_real].clone())
        need = max(start + T, 4096)
        top = self.ctx_buckets[-1]
        if need > top and start + n_real <= top and os.environ.get("HY4CP_CLAMP_CTX", "1") == "1":
            # HY4CP_CLAMP_CTX: only the chunk program's padding passes the largest bucket (see the patch tool)
            need = top
        cand = [b for b in self.ctx_buckets if b >= need and (T, b) in self.cp_programs]
        if not cand:
            raise RuntimeError(f"Hy4 CP prefill: no context bucket for prior {start} + {n_real} real tokens "
                               f"(chunk program {T}, buckets {self.ctx_buckets})")
        out["cp_ctx"] = cand[0]
        return out
