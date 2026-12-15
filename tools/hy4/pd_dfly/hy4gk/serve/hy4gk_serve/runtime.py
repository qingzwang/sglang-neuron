"""Hy4GKDecodeRuntime: the decode family of sglang-neuron's Hy4 host run by the one-node decode giga kernel.

A subclass of the model's staged runtime with its decode step replaced (build_compiled, build_model_inputs): one call
of the kernel (all 16 sequence slots of the node, 8 rows each; row 0 of a slot is its request's decode row, rows 1-7
padding that writes nothing), then the platform's device sampler over the decode rows of the kernel's logits shard,
which is the vocabulary-parallel layout Hy4's own head returns, so greedy / temperature / top-k-top-p follow each
request's sampling parameters exactly as on the Hy4 graphs.

Slots: a request is keyed by its request-pool index; a key seen first (or seen again at a position that does not
continue its last one) is admitted: its KV is moved from Hy4's context-parallel store (where the prefill or the PD
transfer left it) into its slot's caches (remap.py). A key absent from a decode batch frees its slot.

Environment: HY4_GK_STORE (the one-node store: weights), HY4_GK_KV_SCALE (2^-3), HY4_GK_CONTEXT (positions a slot
holds; default the server's context length)."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn

from sglang_neuron.model_executor.graph_runner import NeuronModelRuntime
from sglang_neuron.models.hy4.runtime import Hy4StagedRuntime

from . import gk
from .remap import Remapper

logger = logging.getLogger(__name__)
CHECKPOINT_EMBED = "model.embed_tokens.weight"
BACKEND_OPTION = "--skip-pass=address_rotation_sb"


class _GKHead(nn.Module):
    """The sampler's 'graph': the decode rows (``gk_rows``) of the kernel's logits shard."""

    def __init__(self, graph):
        super().__init__()
        self.lm_head_tp_group = graph.lm_head_tp_group
        self.config = graph.config

    def forward(self, streams, positions, sampling_positions, gk_rows):
        return streams.index_select(0, gk_rows).float()


class _GKHeadIO(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, streams, positions, gk_rows, **sampling):
        return self.head(streams=streams, positions=positions, gk_rows=gk_rows, **sampling)


class GKStep:
    """The decode step as the runtime calls its compiled graph (``**kwargs``)."""

    def __init__(self, kernel_fn, resident: dict, head_fn):
        self.kernel_fn, self.resident, self.head_fn = kernel_fn, resident, head_fn
        self.names = sorted(resident)

    def __call__(self, **kwargs):
        args = [self.resident[n] for n in self.names] + list(kwargs["gk_inputs"])
        res = self.kernel_fn(*args)
        logits = res[-2]
        sampling = {k: v for k, v in kwargs.items() if k.startswith("sampling_")}
        return self.head_fn(streams=logits, positions=kwargs["positions"], gk_rows=kwargs["gk_rows"], **sampling)


class Hy4GKDecodeRuntime(Hy4StagedRuntime):
    # the kernel embeds nothing: the step's ids come on the host (no device token relay)
    host_input_ids = True

    def _init_decode_token_io(self) -> None:
        self.decode_token_width = 0
        self.decode_token_assemble = False

    # ---- build -----------------------------------------------------------------------------------------------------
    def build_compiled(self):
        if self.graphs != "decode":
            return super().build_compiled()
        import torch._dynamo

        from sglang_neuron.backend import stack
        from sglang_neuron.backend.stack import wrap_nki
        from sglang_neuron.model_executor import program_fence
        from sglang_neuron.model_executor.graph_runner import _NO_EAGER_FALLBACK
        from sglang_neuron.model_executor.runtime_init import neuron_device
        from sglang_neuron.models.host import SampledExecution

        torch._dynamo.config.cache_size_limit = 2**62
        torch._dynamo.config.accumulated_cache_size_limit = 2**62
        options = self._compile_options()
        self.compiler_args = _with_backend_option(options.pop("compiler_args"), BACKEND_OPTION)
        options = {**options, **_NO_EAGER_FALLBACK}

        def compile_fn(fn):
            return torch.compile(fn, backend=stack.compile_backend_name(cpu_mode=False), fullgraph=True,
                                 dynamic=False, options=dict(options))

        graph = self.execution_model.model_graph if isinstance(self.execution_model, SampledExecution) \
            else self.execution_model
        self._gk_graph = graph
        cfg = graph.config
        rank, world = int(self.tp_rank), int(self.tp_size)
        if world != gk.RANKS:
            raise ValueError(f"the Hy4 decode giga kernel runs on {gk.RANKS} ranks, not {world}")
        self._gk_rank = rank
        self._gk_slot = rank // gk.CP
        self._gk_context = int(os.environ.get("HY4_GK_CONTEXT", "0")) or int(self.buckets.max_model_len)
        unit = gk.BLOCK * gk.CP * 128 // 32  # whole 128-key indexer tiles a rank
        self._gk_context = -(-self._gk_context // unit) * unit
        self._gk_kv_scale = float(os.environ.get("HY4_GK_KV_SCALE", str(gk.KV_SCALE)))
        store = Path(os.environ["HY4_GK_STORE"])
        dev = neuron_device()
        t0 = time.time()
        import torch.distributed as dist
        from sglang.srt.distributed import parallel_state as sgl_ps

        self._gk_cpu_group = sgl_ps.get_tp_group().cpu_group
        self._gk_push = os.environ.get("HY4_GK_ADMIT", "remap") == "push"
        if self._gk_push:
            import gc

            import torch_neuronx

            from . import p3

            before = torch_neuronx.memory_allocated()
            p3.release_store(self.sgl_model.kv_store, graph)
            gc.collect()
            torch_neuronx.empty_cache()
            logger.info("Hy4 GK P3: CP64 store dropped before the weights load: device allocated %.2f -> %.2f GiB",
                        before / 2**30, torch_neuronx.memory_allocated() / 2**30)
        # weights in waves of 16 ranks: each rank's host copies are its whole weight set (11-17 GB at 78 layers)
        for wave in range(world // 16):
            if rank // 16 == wave:
                tensors, scalars = gk.static_inputs(rank, int(cfg.num_hidden_layers), self._gk_context, store,
                                                    self._gk_kv_scale)
                resident = {n: gk.to_torch(tensors[n]).to(dev) for n in sorted(tensors)}
                del tensors
            dist.barrier(group=self._gk_cpu_group)
        self._gk_resident = resident
        self._gk_scalars = scalars
        logger.info("Hy4 GK decode: rank %d slot %d, %d layers, %d positions a slot, weights resident in %.0fs "
                    "(resident %.2f GiB; device allocated %.2f GiB, reserved %.2f GiB)",
                    rank, self._gk_slot, cfg.num_hidden_layers, self._gk_context, time.time() - t0,
                    sum(v.numel() * v.element_size() for v in resident.values()) / 2**30,
                    _mem()[0], _mem()[1])
        names = sorted(resident) + list(gk.PER_STEP)
        kernel = wrap_nki(gk.make_shim(names, scalars), alias_outputs_in_place=True)[2]
        kernel_fn = compile_fn(lambda *a: kernel(*a))
        head = _GKHead(graph)
        mode = getattr(self.execution_model, "mode", "greedy")
        head_fn = compile_fn(_GKHeadIO(SampledExecution(head, mode) if isinstance(self.execution_model,
                                                                                 SampledExecution) else head))
        self.staged = None
        self._gk_step = GKStep(kernel_fn, resident, head_fn)
        self.compiled = program_fence.wrap_compiled(self._gk_step, programs=2 * len(self._warm_shapes()))
        self.direct_submit = None
        self.direct_launch = None
        logger.info("Hy4 GK decode: HBM after compile: device allocated %.2f GiB, reserved %.2f GiB", *_mem())
        # host state: slots, the embedding rows, the remap
        self._gk_slots = {}  # req_pool_index -> (slot, last position)
        self._gk_fb = None
        self._gk_bufs = {}
        self._gk_turn = 0
        self._gk_write_times = []
        from safetensors import safe_open

        ckpt = Path(os.environ.get("HY4_GK_CHECKPOINT") or self.sgl_model.hf_config._name_or_path)
        index = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
        self._gk_embed = safe_open(str(ckpt / index[CHECKPOINT_EMBED]), framework="pt").get_slice(CHECKPOINT_EMBED)
        port = os.environ.get("MASTER_PORT", "0")
        self._gk_remap = Remapper(rank, world, lambda: dist.barrier(group=self._gk_cpu_group), f"s{port}")
        if self._gk_push:
            # P3: the prefill pushes the packed rows straight into the slot caches (p3.py); no remap, no CP64 store
            # (its tensors were dropped before the weights load; here the store becomes the slot caches' view)
            p3.bind_store(self.sgl_model.kv_store, resident, int(cfg.num_hidden_layers), graph)
            p3.install(int(resident["kv_cache_all"].shape[1]), self._gk_kv_scale)
        elif os.environ.get("HY4_GK_REMAP", "direct") == "direct":
            kv = resident["kv_cache_all"]
            self._gk_remap.make_stage(int(kv.shape[0]), int(resident["idx_k_cache_all"].shape[0]),
                                      int(kv.shape[1]) * gk.BLOCK)

    # ---- steps -----------------------------------------------------------------------------------------------------
    def run_decode(self, fb, md, bucket: int, context: Optional[int] = None, pp_proxy=None):
        n = getattr(self, "_gk_steps", 0)
        self._gk_steps = n + 1
        if n in (0, 1000) or (n and n % 20000 == 0):
            logger.info("Hy4 GK decode: HBM at step %d: device allocated %.2f GiB, reserved %.2f GiB (rank %d)", n,
                        _mem()[0], _mem()[1], self._gk_rank)
        self._gk_fb = fb
        try:
            return super().run_decode(fb, md, bucket, context=context, pp_proxy=pp_proxy)
        finally:
            self._gk_fb = None

    def build_model_inputs(self, md, token_ids, bucket, temperatures=None, token_plan=None, seeds=None,
                           filters=None, *, context=None):
        if self.graphs != "decode":
            return super().build_model_inputs(md, token_ids, bucket, temperatures, token_plan, seeds, filters,
                                              context=context)
        from sglang_neuron.model_executor.runtime_init import neuron_device

        out = NeuronModelRuntime.build_model_inputs(self, md, token_ids, bucket, temperatures, token_plan, seeds,
                                                    filters, context=context)
        n = int(md.batch_size)
        fb = self._gk_fb
        rows = np.zeros(bucket, np.int64)
        mine = None  # (position, id) of this rank's slot's decode row
        if fb is not None and n:
            keys = fb.req_pool_indices.to("cpu").reshape(-1)[:n].tolist()
            positions = md.positions.reshape(-1)[:n].tolist()
            ids = token_ids.reshape(-1)[:n].tolist()
            slots = self._gk_assign(keys, positions, md)
            for j, (s, p, t) in enumerate(zip(slots, positions, ids)):
                rows[j] = gk.SPEC * s
                if s == self._gk_slot:
                    mine = (int(p), int(t))
        x_row = None
        if mine is not None and self._gk_rank % gk.CP == 0:
            x_row = self._gk_embed[mine[1]:mine[1] + 1].to(torch.float32).numpy()[0]
        per = gk.step_inputs(self._gk_rank, None if mine is None else mine[0], x_row, self._gk_context)
        dev = neuron_device()
        hosts = [gk.to_torch(per[k]) for k in gk.PER_STEP] + [torch.from_numpy(rows)]
        # fixed device buffers, two a step input written in turn: a new tensor each step is a new IO address set for
        # the kernel, for each of which the runtime builds (and caches, NEURON_RT_IO_RING_CACHE_SIZE) a DMA ring out
        # of the HBM the resident weights and caches leave (a server died in "Failed to build dynamic ring" ~250 steps
        # in). The copies are blocking, on the launching stream: a queued copy into a reused buffer is not ordered
        # before the kernel that reads it (device_io.UploadRing's side-stream copies gave the kernel a buffer two
        # steps old: greedy chat17 degenerated after 12 tokens). The host has the previous step's tokens before it
        # builds this step, so no launch still reads the buffer being overwritten.
        self._gk_turn ^= 1
        uploaded = []
        for name, host in zip(list(gk.PER_STEP) + ["gk_rows"], hosts):
            key = (name, tuple(host.shape))
            pair = self._gk_bufs.get(key)
            if pair is None:
                pair = self._gk_bufs[key] = [torch.empty(tuple(host.shape), dtype=host.dtype, device=dev)
                                             for _ in range(2)]
            buf = pair[self._gk_turn]
            buf.copy_(host)
            uploaded.append(buf)
        out["gk_inputs"] = uploaded[:-1]
        out["gk_rows"] = uploaded[-1]
        return out

    def _gk_assign(self, keys: list, positions: list, md) -> list:
        """The slot of each batch row; new requests admitted (their KV moved into their slot's caches)."""
        live = {}
        admit = []
        pushed = []
        free = sorted(set(range(gk.SLOTS)) - {s for s, _ in self._gk_slots.values()})
        held = dict(self._gk_slots)
        # rows that continue their key's request keep its slot
        for j, (k, p) in enumerate(zip(keys, positions)):
            if k in held and held[k][1] + 1 == p:
                live[k] = (held.pop(k)[0], p)
        free = sorted(set(free) | {s for s, _ in held.values()})
        for j, (k, p) in enumerate(zip(keys, positions)):
            if k in live:
                continue
            if self._gk_push:
                from .p3 import slot_of

                s = slot_of(k)  # where the prefill pushed it (the request-pool row, p3.slot_of)
                if s not in free:
                    raise RuntimeError(f"Hy4 GK decode: request-pool row {k}'s slot {s} is held by another request")
                free.remove(s)
                live[k] = (s, p)
                pushed.append((s, int(p)))
                continue
            if not free:
                raise RuntimeError(f"Hy4 GK decode: more than {gk.SLOTS} running requests")
            s = free.pop(0)
            live[k] = (s, p)
            pages = [int(b) for b in md.block_table[j].tolist() if int(b) >= 0]
            admit.append((s, pages[: -(-int(p) // 1024)] if p else [], int(p)))
        self._gk_slots = live
        dump_dir = os.environ.get("HY4_GK_DUMP_ADMIT")
        if pushed and dump_dir and self._gk_slot in [a[0] for a in pushed] and \
                max(a[1] for a in pushed) <= int(os.environ.get("HY4_GK_DUMP_MAX", "4096")):
            self._gk_dumps = getattr(self, "_gk_dumps", 0) + 1
            self._gk_dump(dump_dir, "pushed", max(a[1] for a in pushed))
        if pushed and self._gk_rank == 0:
            logger.info("Hy4 GK decode: %d pushed request(s) start (slots %s, lengths %s)", len(pushed),
                        [a[0] for a in pushed], [a[1] for a in pushed])
        if admit:
            dump = os.environ.get("HY4_GK_DUMP_ADMIT")
            if dump and max(a[2] for a in admit) > int(os.environ.get("HY4_GK_DUMP_MAX", "4096")):
                dump = None
            if dump and self._gk_slot in [a[0] for a in admit]:
                self._gk_dump(dump, "pre", max(a[2] for a in admit))
            t0 = time.time()
            if os.environ.get("HY4_GK_REMAP", "direct") == "direct":
                self._gk_remap.admit_direct(self.sgl_model.kv_store, admit, self._gk_slot,
                                            int(self._gk_resident["kv_cache_all"].shape[1]), self._gk_write_dense)
            else:
                self._gk_remap.admit(self.sgl_model.kv_store, admit, self._gk_slot, self._gk_write_caches)
            if (self._gk_rank % gk.CP == 0 and self._gk_slot in [a[0] for a in admit]) or \
                    os.environ.get("HY4_GK_ADMIT_LOG_ALL") == "1":
                logger.info("Hy4 GK decode: admitted %d request(s) (slots %s, lengths %s) in %.2fs; phases %s write %s",
                            len(admit), [a[0] for a in admit], [a[2] for a in admit], time.time() - t0,
                            getattr(self._gk_remap, "last_times", None), getattr(self, "_gk_write_times", None))
        if admit and dump and self._gk_slot in [a[0] for a in admit]:
            self._gk_dump(dump, "post", max(a[2] for a in admit))
        return [live[k][0] for k in keys]

    def _gk_dump(self, root: str, tag: str, length: int) -> None:
        """Debug (HY4_GK_DUMP_ADMIT=dir): this rank's slot cache rows of the first ``length`` positions' blocks."""
        import torch_neuronx

        torch_neuronx.synchronize()
        nb = min(int(self._gk_resident["kv_cache_all"].shape[1]), -(-(-(-max(length, 1) // gk.BLOCK)) // gk.CP))
        self._gk_dumps = getattr(self, "_gk_dumps", 0) + (tag == "pre")
        if tag == "pushed":
            self._gk_dumps -= 0
        d = Path(root) / f"{self._gk_dumps}"
        d.mkdir(parents=True, exist_ok=True)
        kv = self._gk_resident["kv_cache_all"][:, :nb].cpu().numpy()
        idx = self._gk_resident["idx_k_cache_all"][:, :nb * gk.BLOCK].cpu().view(torch.uint16).numpy()
        np.savez(d / f"{tag}_{self._gk_rank}.npz", kv=kv, idx=idx, length=length)

    def _gk_write_dense(self, lat, keys, layers, R) -> None:
        """This rank's slot caches <- leading rows [0, R) (whole blocks) of ``lat`` [L, R', 640] u8 for ``layers``
        and of ``keys`` [Lf, R', 128] bf16 (if given): a host-to-device copy of a contiguous range a layer, no device
        program, queued (HY4_GK_ADMIT_ASYNC, default 1); ``layers`` None: wait for the queued copies."""
        import torch_neuronx

        if layers is None:
            t0 = time.time()
            torch_neuronx.synchronize()
            self._gk_write_times = (self._gk_write_times or []) + [round(time.time() - t0, 3)]
            return
        kv = self._gk_resident["kv_cache_all"]
        idx = self._gk_resident["idx_k_cache_all"]
        nb = R // gk.BLOCK
        nonblocking = os.environ.get("HY4_GK_ADMIT_ASYNC", "1") == "1"
        t0 = time.time()
        if layers.start == 0:
            self._gk_write_times = []
        for layer in layers:
            kv[layer, :nb].copy_(torch.from_numpy(lat[layer, :R]).reshape(nb, 1, gk.BLOCK, 640),
                                 non_blocking=nonblocking)
        if keys is not None:
            for f in range(keys.shape[0]):
                idx[f, :R].copy_(gk.to_torch(keys[f, :R]), non_blocking=nonblocking)
        self._gk_write_times.append(round(time.time() - t0, 3))

    def _gk_write_caches(self, lat: np.ndarray, keys: np.ndarray, rows: np.ndarray) -> None:
        """This rank's slot caches <- the admitted request's rows: the leading blocks that hold them (host-to-device
        copies of contiguous ranges, no device program), the rest of the slot left as it is (never read below the
        request's length)."""
        kv = self._gk_resident["kv_cache_all"]
        idx = self._gk_resident["idx_k_cache_all"]
        L, blocks = kv.shape[0], kv.shape[1]
        need = int(rows.max()) // gk.BLOCK + 1 if rows.size else 1
        nb = min(blocks, need)
        t0 = time.time()
        host = np.zeros((nb * gk.BLOCK, 640), np.uint8)
        hidx = np.zeros((nb * gk.BLOCK, 128), keys.dtype)
        for layer in range(L):
            host[:] = 0
            host[rows] = lat[layer]
            kv[layer, :nb].copy_(torch.from_numpy(host.reshape(nb, 1, gk.BLOCK, 640)))
        t1 = time.time()
        for f in range(keys.shape[0]):
            hidx[:] = 0
            hidx[rows] = keys[f]
            idx[f, :nb * gk.BLOCK].copy_(gk.to_torch(hidx))
        t2 = time.time()
        import torch_neuronx

        torch_neuronx.synchronize() if hasattr(torch_neuronx, "synchronize") else None
        self._gk_write_times = [round(t1 - t0, 3), round(t2 - t1, 3), round(time.time() - t2, 3)]


def _mem():
    """(allocated, reserved) GiB of this rank's device, torch-neuronx's view (NEFF code / IO rings excluded)."""
    try:
        import torch_neuronx

        return torch_neuronx.memory_allocated() / 2**30, torch_neuronx.memory_reserved() / 2**30
    except Exception:  # noqa: BLE001 - diagnostics only
        return float("nan"), float("nan")


def _with_backend_option(args: list, option: str) -> list:
    prefix = "--internal-backend-options="
    out, found = [], False
    for a in args:
        if a.startswith(prefix):
            found = True
            if option not in a:
                a = f"{a} {option}"
        out.append(a)
    return out if found else out + [prefix + option]
