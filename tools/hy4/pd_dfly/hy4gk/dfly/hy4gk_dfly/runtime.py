"""Hy4GKDFlyRuntime: the Hy4 GK decode runtime (hy4gk_serve.runtime.Hy4GKDecodeRuntime) with DFly speculative decoding,
the drafter inside the kernel (hy4_megakernel_dfly / hy4_dfly.py), driven by sglang-neuron's stock DFly worker
(models/hy4/dfly_worker.py, --speculative-algorithm DFLASH --speculative-num-draft-tokens 7).

The worker's protocol (models/hy4/runtime.py's DFly step): a decode batch is Q = 7 rows a request at positions L .. L+6
(L its committed length, row 0 its bonus token); the compiled step returns the sampled token of every row, the
accepted drafts of each request and the next drafts. Here the drafts of a request are made by the kernel IN the call
that verifies them, from the last call's outputs of the request's slot: the target's hc_head mix of its accepted row
(output 0) and the selections of the draft layers' target layers there (the export), kept on the device and copied into
fixed device buffers for the next call. The worker's own held drafts (the cand ids of rows 1-6) are not used; the step
returns zeros for them.

Rows of a request: kernel rows 8 s .. 8 s + 6 of its slot s, row 7 padding. Every row is sampled - greedy, or the
request's temperature - IN the kernel: its head scores logits / T + Gumbel noise with the platform sampler's own
(seed, position, token)-keyed noise (mtp_greedy_tail.gumbel_scores), so its argmax is the platform sampler's draw. A
step with a filtered row (top-k / top-p / min-p) takes the platform sampler program on the kernel's logits instead
(SGLANG_NEURON_SAMPLER=topk_topp). Draft j is accepted while it equals the sampled token of row j - 1. A request's
first step in its slot (an admission, or a step after one it missed) runs without drafts (accept 0). Logprobs are not
produced on the in-kernel sampling path.

Host side of a step: the worker's decode is a lean one (_lean_decode_factory: no platform metadata, which only the
platform graphs read; the full decode for a filtered row or without ADMIT=push); the ~20 small step inputs go to the
device as one packed buffer the kernel reads views of (_dfly_pack_upload); rank 0's tokens / drafts reach the 64 local
ranks through shared memory (_shm_broadcast).

Environment (besides hy4gk_serve's): HY4_DFLY_STORE (the drafter store, dfly/build_dfly_store.py), HY4_DFLY_KERNEL
(module:function of the kernel), HY4_DFLY_SYNTHETIC_AL (benchmark only: a mean acceptance length 1..7 the accept pins,
AgentX's golden-AL rule; unset = the real acceptance; HY4_DFLY_SYNTHETIC_SEED seeds the draws)."""
from __future__ import annotations

import importlib
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch

from hy4gk_dfly import nrt_prof as _nrt_prof
from hy4gk_serve import gk
from hy4gk_serve.runtime import Hy4GKDecodeRuntime
from sglang_neuron.model_executor.graph_runner import NeuronModelRuntime
from sglang_neuron.models.hy4.runtime import Hy4StagedRuntime

logger = logging.getLogger(__name__)

Q = 7
DFLY_KV_LAYERS = (61, 65, 69, 73, 77)
TOPK, CAP = 2048, 1024
MASK_ID = 120009
PAD = 120002
KERNEL = os.environ.get("HY4_DFLY_KERNEL",
                        "hy4kern.hy4_megakernel_dfly:hy4_dfly_decode_giga_kernel_trn2")
_TIMING = os.environ.get("HY4_DFLY_TIMING", "0") in ("1", "2")
_TIMING_SPLIT = os.environ.get("HY4_DFLY_TIMING", "0") == "2"


def _parse_synthetic_al():
    """HY4_DFLY_SYNTHETIC_AL: None (real acceptance) or a mean acceptance length in [1, Q]."""
    raw = os.environ.get("HY4_DFLY_SYNTHETIC_AL", "").strip()
    if not raw:
        return None
    value = float(raw)
    if not 1.0 <= value <= float(Q):
        raise ValueError(f"HY4_DFLY_SYNTHETIC_AL={raw}: an acceptance length is 1 to {Q} tokens a step "
                         f"({Q - 1} drafts), or leave it unset for the real acceptance")
    return value


_SYNTHETIC_AL = _parse_synthetic_al()
_SYNTHETIC_SEED = int(os.environ.get("HY4_DFLY_SYNTHETIC_SEED", "0"))


def _synthetic_accept(length: float, num_drafts: int, step: int, slot: int) -> int:
    """Accepted drafts of one request-step for a mean acceptance ``length`` (bonus token included), the
    minimum-variance schedule of SGLang's match-expected / vLLM's synthetic rejection sampling: the first
    floor(length - 1) drafts always, the next with the fractional part, none after. The draw depends only on
    (seed, step, slot), so all ranks agree without communication."""
    import random

    kept = length - 1.0
    n = min(int(kept), num_drafts)
    frac = kept - int(kept)
    if n < num_drafts and frac > 0.0:
        if random.Random((_SYNTHETIC_SEED * 1_000_003 + step) * 64 + slot).random() < frac:
            n += 1
    return n
# HY4_GK_MOE_SPARSE=1 (default 0): touched-only routed experts (hy4kern/moe_sparse.py) on the TP-sliced store. One
# decode program a size VARIANT (hy4kern/moe_sizes.py, HY4_GK_MOE_SIZES); the step's variant is picked from its number
# of live request slots, the live-row mask goes up with the packed step inputs, and rank 0 reads the kernel's touched /
# overflow-trip counts (HY4_GK_MOE_COUNT_EVERY, default every step) into the "MOE_SPARSE" log line (experts dropped
# must be 0). HY4_GK_MOE_TOUCHED_LOG=<file>: one line a counted step (variant, live slots, the 77 touched counts) -
# the data the size tables are fitted on. HY4_GK_MOE_SP_SHARED_FIRST (default 1): the shared expert ahead of the slot
# loop, its weights prefetched under the dispatch all-gather (measured -1.0 to -2.4 ms a step against shared after:
# nothing but the combine is left behind the overflow region's drain); 0: after the slots.
_MOE_SPARSE = gk.MOE_SPARSE
# HY4_GK_STEP_LOG=<file> (default off): rank 0 appends "<step> <unix time> <live request slots> <program variant>" at
# every launch with a request - the step period by load (gkt/step_log.py).
_STEP_LOG = os.environ.get("HY4_GK_STEP_LOG", "")
# HY4_DFLY_LIVE_DRAFTS=<k> (default 6 = all): only the first k drafts of a request can be accepted. With the sparse MoE
# rows k + 1 .. 6 of a slot are not live (their experts are not touched) and the size variant is picked for
# ceil(live slots * (k + 1) / 7) slots (the same number of live rows). The kernel's shape is unchanged.
_LIVE_DRAFTS = int(os.environ.get("HY4_DFLY_LIVE_DRAFTS", "6"))
# Debug only, default off. HY4_GK_STREAMS_DUMP=<dir>: the kernel also returns every layer's exit streams (this changes
# the program: emit_streams_trace), and the first rank of a slot writes row 0's [78, 4, 6144] streams of the first
# step of each of the slot's first HY4_GK_STREAMS_DUMP_N (3) requests to <dir>/first<k>_slot<s>.npy. A request's first
# step has no drafts and depends only on the handed-over KV and the bonus token, so two builds (dense / sparse) can be
# compared layer by layer on identical inputs (gkt/streams_cmp.py); two requests with the same prompt in one build
# give the run-to-run floor.
_STREAMS_DUMP = os.environ.get("HY4_GK_STREAMS_DUMP", "")
_STREAMS_DUMP_N = int(os.environ.get("HY4_GK_STREAMS_DUMP_N", "3"))
_O = 1 if _STREAMS_DUMP else 0  # the streams trace sits at output 4: the outputs after it move by one


def _streams_dump(rt, trace, plan) -> None:
    mine = [p for p in plan if p[0] == rt._gk_slot and not p[2]]
    k = rt.__dict__.get("_sdump_n", 0)
    if rt._gk_rank % gk.CP or not mine or k >= _STREAMS_DUMP_N:
        return
    rt._sdump_n = k + 1
    os.makedirs(_STREAMS_DUMP, exist_ok=True)
    a = trace.to("cpu").to(torch.float32).numpy()[:, 0]  # row 0 of this rank = the slot's bonus row: [L, 4, H]
    np.save(os.path.join(_STREAMS_DUMP, f"first{k}_slot{rt._gk_slot}.npy"), a)
    logger.info("Hy4 GK streams dump: request %d of slot %d, position %d -> %s", k, rt._gk_slot, mine[0][1], _STREAMS_DUMP)


# HY4_GK_QUEUE_DEPTH (default 1 = one step a scheduler call, launched and read in the call). 2: launch-ahead - the
# next step of the batch is launched right after this step's tokens are read and accepted, BEFORE the call returns to
# the scheduler, so the device runs it while the scheduler processes the results and builds the next batch; the next
# call starts by reading it. Works with the real acceptance (the accept of step n is on the host before step n + 1 is
# built). The steps are decoupled from the scheduler's calls by a per-request FIFO of committed tokens: a call hands
# each request up to 7 of them (_lean_decode_factory._decode_q). Lean decode path only (ADMIT=push, unfiltered rows).
_QUEUE_DEPTH = int(os.environ.get("HY4_GK_QUEUE_DEPTH", "1"))
if _QUEUE_DEPTH not in (1, 2):
    raise ValueError(f"HY4_GK_QUEUE_DEPTH={_QUEUE_DEPTH}: 1 (default) or 2 (launch-ahead)")
_QUEUE_FIFO_MAX = int(os.environ.get("HY4_GK_QUEUE_FIFO_MAX", "64"))  # no launch-ahead while a request holds this many
_MOE_COUNT_EVERY = int(os.environ.get("HY4_GK_MOE_COUNT_EVERY", "1"))
_MOE_LOG_EVERY = int(os.environ.get("HY4_GK_MOE_LOG_EVERY", "1024"))
_MOE_TOUCHED_LOG = os.environ.get("HY4_GK_MOE_TOUCHED_LOG", "")
_MOE_SHARED_FIRST = os.environ.get("HY4_GK_MOE_SP_SHARED_FIRST", "1") == "1"
# HY4_DFLY_CHAIN_V2=1: the chain's faster variant (one TP8 gather of the pair's hidden rows, pair embeddings direct)
CHAIN_V2 = os.environ.get("HY4_DFLY_CHAIN_V2", "0") == "1"
DFLY_STEP = ("dfly_x_draft", "dfly_fuse_mask", "dfly_bonus_embed", "dfly_prev_out", "dfly_acc_row",
             "dfly_prev_selections", "dfly_block_selection", "dfly_tp_slot", "dfly_ids", "dfly_row0",
             "dfly_slot_rank") + (
    ("dfly_pair_row", "dfly_bonus_embed2") if CHAIN_V2 else ()) + (
    # in-kernel sampling: the kernel's head draws the platform sampler's Gumbel-max token itself
    # (mtp_greedy_tail.gumbel_scores, the noise of sglang_neuron.sampling.gumbel_noise); a step whose live rows are
    # all unfiltered (top_k all, top_p 1, min_p 0 - the model's generation-config defaults) skips the platform sampler
    "dfly_sample_keys", "dfly_sample_inv", "dfly_sample_neg") + (("moe_live",) if _MOE_SPARSE else ())
_LANE31 = 0x7FFFFFFF
# Packed step inputs: the step's small host inputs (rank_rows + DFLY_STEP, ~20 tensors) go to the device as ONE packed
# byte buffer (one blocking copy instead of one each, 0.80 -> 0.10 ms); the kernel shim reads each input as a typed
# view of it. The carry (prev_out / prev_selections, kept on the device between steps) stays separate inputs. The
# layout is fixed by the first step, so the kernel is built then.
_PACK_KEEP = ("dfly_prev_out", "dfly_prev_selections")
_NL_DT = {torch.bfloat16: "bfloat16", torch.float32: "float32", torch.int32: "int32", torch.uint32: "uint32",
          torch.int16: "int16", torch.uint8: "uint8", torch.float16: "float16"}


def _mix31_np(h):
    """sglang_neuron.sampling._mix31 on numpy int64 lanes (31-bit values in, int64 out)."""
    h = np.asarray(h, np.int64) & _LANE31
    h = h ^ (h >> 16)
    h = (h * 0x05EBCA6B) & _LANE31
    h = h ^ (h >> 13)
    h = (h * 0x42B2AE35) & _LANE31
    return h ^ (h >> 16)


def _fold_seeds_np(seeds):
    """sglang_neuron.sampling.fold_seeds on numpy int64."""
    s_ = np.asarray(seeds, np.int64)
    word = (s_ ^ (s_ >> 32)) & 0xFFFFFFFF
    return (word ^ (word >> 31)) & _LANE31


def draft_layers(n_layers: int) -> tuple:
    """The draft layers' target model layers; a truncated model (bring-up): its last full layer for all five."""
    ls = [m for m in DFLY_KV_LAYERS if m < n_layers]
    if len(ls) < len(DFLY_KV_LAYERS):
        ls = [max(m for m in range(n_layers) if gk.is_full(m))] * len(DFLY_KV_LAYERS)
    return tuple(ls)


def io_buffers(n_export: int) -> dict:
    """The kernel's persistent output buffers (written in place each call: one IO address set, one DMA-ring build)."""
    import ml_dtypes

    rows_all = gk.RANKS * gk.T_SHARD
    return {"dfly_io_out": np.zeros((gk.T_SHARD, gk.H), ml_dtypes.bfloat16),
            "dfly_io_streams": np.zeros((gk.T_SHARD, 4, gk.H), ml_dtypes.bfloat16),
            "dfly_io_selections": np.zeros((n_export, gk.SPEC, TOPK), np.int32),
            "dfly_io_hidden": np.zeros((gk.T_SHARD, gk.H), ml_dtypes.bfloat16),
            "dfly_io_drafts": np.zeros((Q - 1, gk.RANKS), np.uint32),
            "dfly_io_logits": np.zeros((rows_all, gk.V_SHARD), np.float32),
            "dfly_io_tokens": np.zeros((rows_all, 1), np.uint32)}


def load_dfly(store: Path, rank: int) -> dict:
    import ml_dtypes

    spec = json.loads((store / "store_config.json").read_text())["spec"]
    out = {}
    for name, e in spec.items():
        if name in ("dfly_corr_gate_w", "dfly_corr_up_w"):  # superseded by dfly_corr_gate_up_w
            continue
        a = np.load(store / f"rank{rank:02d}" / f"{name}.npy")
        out[name] = a.view(ml_dtypes.bfloat16) if e["dtype"] == "bfloat16" else a
    out["dfly_input_norm_w_all"] = out["dfly_input_norm_w_all"].astype(np.float32)  # as the trunk's (gk.load_weights)
    return out


def make_shim(tensor_names: list, scalars: dict, pack=None):
    """``pack`` (packed step inputs): (packed param name, [(input name, byte offset, bytes, shape, nl dtype name)]) - those
    inputs are views of the packed buffer, not parameters."""
    import nki
    import nki.language as nl  # noqa: F401
    from nki.collectives import ReplicaGroup

    mod, fn = KERNEL.split(":")
    params = ", ".join(tensor_names)
    views = ""
    if pack is not None:
        pn, entries = pack
        views = "".join(f"    kw[{n!r}] = {pn}[{off}:{off + nb}].view(nl.{dt}).reshape({tuple(shp)})\n"
                        for n, off, nb, shp, dt in entries)
    kw_names = [n for n in tensor_names if pack is None or n != pack[0]]
    body = (f"def shim({params}):\n"
            f"    kw = dict({', '.join(f'{n}={n}' for n in kw_names)})\n" + views +
            "    kw.update({k: ReplicaGroup([list(x) for x in v]) for k, v in G.items()})\n"
            "    kw.update(S)\n"
            "    return K(**kw)\n")
    ns = {"ReplicaGroup": ReplicaGroup, "G": gk.groups(), "S": scalars, "nl": nl,
          "K": getattr(importlib.import_module(mod), fn)}
    exec(body, ns)
    return nki.jit(ns["shim"])


def rank_rows(rank: int, start: int, live: int, context: int) -> dict:
    """This rank's trunk inputs for its slot's rows at start .. start + 7, rows < ``live`` writing their KV (the
    numpy oracle of the development runner)."""
    import ml_dtypes

    c = rank % gk.CP
    pos = np.arange(start, start + gk.SPEC, dtype=np.int64)
    keys = context // gk.CP
    blocks = context // gk.BLOCK // gk.CP
    kv_slots = np.full((1, gk.SPEC), -1, dtype=np.int32)
    idx_slots = np.full((gk.SPEC,), -1, dtype=np.int32)
    for j in range(live):
        p = int(pos[j])
        bg = p // gk.BLOCK
        if bg % gk.CP == c and bg // gk.CP < blocks:
            kv_slots[0, j] = (bg // gk.CP) * gk.BLOCK + p % gk.BLOCK
            local = (p // (gk.BLOCK * gk.CP)) * gk.BLOCK + p % gk.BLOCK
            if local < keys:
                idx_slots[j] = local

    def threshold(p):
        fb, off = divmod(int(p), gk.BLOCK)
        owned = (fb + gk.CP - 1 - c) // gk.CP
        return owned * gk.BLOCK + (off + 1 if fb % gk.CP == c else 0) - 1

    cos, sin = gk.rope(pos)
    return {"x_shard": np.zeros((gk.T_SHARD, gk.H), ml_dtypes.bfloat16), "cos": cos, "sin": sin, "idx_cos": cos,
            "idx_sin": sin, "positions": (pos + (gk.CP - c) * gk.BLOCK).astype(np.int32),
            "kv_new_slot_mapping": kv_slots, "idx_new_slot_mapping": idx_slots,
            "idx_positions": np.array([threshold(p) for p in pos], np.int32)}


def _variant_fn(k, name: str):
    """The python function torch.compile gets for one size variant's kernel: its own code object (Dynamo keeps its
    compiled entries per code object; a second program under one shared lambda is a recompile)."""
    def f(*x):
        return k(*x)
    f.__code__ = f.__code__.replace(co_name=f"hy4_gk_dfly_{name}")
    return f


def _moe_count(rt, v: int, res7, live_slots: int) -> None:
    """Rank 0: the touched / overflow-trip counts of one call of variant v into rt._moe_stats and the log. A drop is
    a touched expert neither a static slot nor an overflow trip evaluated (0 by construction; counted, not assumed)."""
    name, _, sizes = rt._moe_variants[v]
    arr = res7.to("cpu").numpy().astype(np.float32)  # [77, 4]: per program (touched, trips)
    sz = np.asarray(sizes, np.float32)
    touched, trips = arr[:, 0], arr[:, 1]
    over = np.maximum(touched - sz, 0.0)
    drop = np.maximum(touched - (sz + 8.0 * trips), 0.0)
    st = rt._moe_stats
    st["calls"] += 1
    st["region_layers"] += int((trips > 0).sum())
    st["trips"] += int(trips.sum())
    st["region_wrong"] += int((trips != np.ceil(over / 8.0)).sum())
    st["prog_diff"] += int((arr[:, 0:2] != arr[:, 2:4]).any(axis=1).sum())
    st["dropped"] += int(drop.sum())
    st["touched_sum"] += float(touched.mean())
    st["size_sum"] += float(sz.mean())
    st["live_sum"] += live_slots
    st["switches"] += int(st["last_v"] != v)
    st["last_v"] = v
    bv = st["by_variant"].setdefault(name, [0, 0, 0])
    bv[0] += 1
    bv[1] += int((trips > 0).sum())
    bv[2] += int(trips.sum())
    if _MOE_TOUCHED_LOG:
        f = rt.__dict__.get("_moe_tl")
        if f is None:
            f = rt._moe_tl = open(_MOE_TOUCHED_LOG, "a", buffering=1 << 16)
        f.write("%d %s %d %s\n" % (rt._dfly_steps, name, live_slots, " ".join("%d" % x for x in touched)))
        if st["calls"] % 64 == 0:
            f.flush()
    bad = int(drop.sum()) or int((arr[:, 0:2] != arr[:, 2:4]).any())
    if (bad and st["bad_logged"] < 20) or (_MOE_LOG_EVERY and st["calls"] % _MOE_LOG_EVERY == 0):
        st["bad_logged"] += int(bool(bad))
        n = max(st["calls"], 1)
        logger.warning(
            "Hy4 GK MOE_SPARSE: step %d variant %s live slots %d touched mean %.0f max %.0f; counted calls %d: experts "
            "dropped %d, region_wrong %d, programs disagree %d layer-calls; overflow region entered in %d of %d "
            "layer-calls, %d trips; mean touched %.1f, mean compiled size %.1f, mean live slots %.2f, %d variant "
            "switches; by variant (calls, region layer-calls, trips) %s", rt._dfly_steps, name, live_slots,
            float(touched.mean()), float(touched.max()), st["calls"], st["dropped"], st["region_wrong"], st["prog_diff"],
            st["region_layers"], st["calls"] * len(sz), st["trips"], st["touched_sum"] / n, st["size_sum"] / n,
            st["live_sum"] / n, st["switches"], st["by_variant"])


def _free_hbm_gb(cpu_group=None) -> float:
    """This NeuronCore's free HBM (GB; the minimum over ``cpu_group``'s ranks when given), as the platform reads it."""
    try:
        from sglang.srt.platforms import current_platform

        free = (float(current_platform.get_device_total_memory(0)) - float(current_platform.get_current_memory_usage())) \
            / 2 ** 30
    except Exception:  # noqa: BLE001 - a log only
        return float("nan")
    if cpu_group is not None:
        import torch.distributed as dist

        t = torch.tensor([free], dtype=torch.float32)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=cpu_group)
        free = float(t.item())
    return free


def _shm_broadcast(rt, canon, dist):
    """Rank 0's int64 tokens / drafts to the 64 local ranks through shared memory
    instead of a gloo broadcast. Layout int64 [seq, n, data...]: rank 0 writes the data, then seq = the call count;
    the others wait for seq. Rank 0 writes again only after the next kernel, which needs every rank's launch, so a
    reader never sees a half-overwritten buffer. Set up on the first call (create on rank 0, barrier, attach)."""
    import numpy as _np
    from multiprocessing import shared_memory

    st = rt.__dict__.get("_shm_bc")
    if st is None:
        name = "hy4gk_dfly_bc"
        size = 8 * (2 + 8192)
        if rt._gk_rank == 0:
            try:
                old = shared_memory.SharedMemory(name=name)
                old.close(); old.unlink()
            except FileNotFoundError:
                pass
            shm = shared_memory.SharedMemory(name=name, create=True, size=size)
            _np.ndarray((2 + 8192,), _np.int64, buffer=shm.buf)[:] = 0
        dist.barrier(group=rt._gk_cpu_group)
        if rt._gk_rank != 0:
            shm = shared_memory.SharedMemory(name=name)  # the ranks share one resource tracker: no unregister
        arr = _np.ndarray((2 + 8192,), _np.int64, buffer=shm.buf)
        st = rt._shm_bc = [shm, arr, 0]
        dist.barrier(group=rt._gk_cpu_group)
    shm, arr, seq = st
    seq += 1
    st[2] = seq
    n = int(canon.numel())
    if rt._gk_rank == 0:
        arr[2:2 + n] = canon.numpy()
        arr[1] = n
        arr[0] = seq
    else:
        while int(arr[0]) != seq:
            time.sleep(0)
        canon.copy_(torch.from_numpy(arr[2:2 + int(arr[1])].copy()))


_SCHED_T = {}


def _install_sched_timers():
    """HY4_DFLY_TIMING: time the PD-decode scheduler loop's phases (sglang Scheduler methods, wrapped
    at the class) so the host gap between two kernels is attributed; logged with the DFly timing (rank 0)."""
    from sglang.srt.managers.scheduler import Scheduler

    if getattr(Scheduler, "_hy4gk_timed", False):
        return
    Scheduler._hy4gk_timed = True

    def wrap(name, label):
        fn = getattr(Scheduler, name, None)
        if fn is None:
            return

        def timed(self, *a, **k):
            t = time.perf_counter()
            try:
                return fn(self, *a, **k)
            finally:
                _SCHED_T[label] = _SCHED_T.get(label, 0.0) + time.perf_counter() - t
        setattr(Scheduler, name, timed)

    for name, label in (("ingest_requests", "sched ingest_requests"), ("process_decode_queue", "sched process_decode_queue"),
                        ("get_next_disagg_decode_batch_to_run", "sched next_batch"),
                        ("run_batch", "sched run_batch (total)"), ("process_batch_result", "sched process_batch_result")):
        wrap(name, label)
    inc = Scheduler.increment_scheduler_iterations

    def mark(self):
        t = time.perf_counter()
        last = _SCHED_T.get("_t_loop")
        if last is not None:
            _SCHED_T["sched loop iteration"] = _SCHED_T.get("sched loop iteration", 0.0) + t - last
            _SCHED_T["_iters"] = _SCHED_T.get("_iters", 0) + 1
        _SCHED_T["_t_loop"] = t
        return inc(self)
    Scheduler.increment_scheduler_iterations = mark


class DFlyGKStep:
    """The compiled step: the kernel, the platform sampler over every request's 7 rows, the accept on the host."""

    def __init__(self, runtime, kernel_fn, resident: dict, head_fn):
        self.rt, self.kernel_fn, self.resident, self.head_fn = runtime, kernel_fn, resident, head_fn
        self.names = sorted(resident)

    def __call__(self, **kwargs):
        rt = self.rt
        t0 = time.perf_counter()
        if _TIMING and getattr(rt, "_t_sync", None) is not None:
            # host time from the last step's broadcast (all ranks in step) to this launch: a rank whose host lags
            # here holds every rank's kernel at its first collective
            g = t0 - rt._t_sync
            st = rt.__dict__.setdefault("_gap", [0.0, 0.0, 0])
            st[0] += g; st[1] = max(st[1], g); st[2] += 1
        args = [self.resident[n] for n in self.names] + list(kwargs["gk_inputs"])
        if self.kernel_fn is None:  # built once the first step fixed the packed input layout
            self.kernel_fn = rt._dfly_packed_kernel()
        if _MOE_SPARSE:
            # one program a size variant, all built (compiled and run once, on every rank alike) by the first step
            fns = self.__dict__.setdefault("moe_fns", {})
            if not fns:
                t_w = time.perf_counter()
                for v in range(len(rt._moe_variants)):
                    fns[v] = self.kernel_fn if v == 0 else rt._dfly_packed_kernel(v)
                    t_v = time.perf_counter()
                    fns[v](*args)[-1].to("cpu")
                    if rt._gk_rank == 0:
                        logger.info("Hy4 GK MOE_SPARSE: variant %s (max %d live slots, mean size %.1f) built and run "
                                    "once in %.1f s; HBM free %.2f GB", rt._moe_variants[v][0], rt._moe_variants[v][1],
                                    float(np.mean(rt._moe_variants[v][2])), time.perf_counter() - t_v,
                                    _free_hbm_gb(None))
                if rt._gk_rank == 0:
                    logger.info("Hy4 GK MOE_SPARSE: %d variant(s) ready in %.1f s", len(fns), time.perf_counter() - t_w)
            res = fns[rt._moe_variant](*args)
        else:
            res = self.kernel_fn(*args)
        if _TIMING_SPLIT:  # HY4_DFLY_TIMING=2: wait for the kernel alone (splits kernel / sampler device time)
            res[-1].to("cpu")
            rt._dfly_time("wait kernel (split)", time.perf_counter() - t0)
        t1 = time.perf_counter()
        if kwargs.get("dfly_launch_only"):  # HY4_GK_QUEUE_DEPTH=2: the caller reads this launch later (finish)
            return {"dfly_res": res, "dfly_t": (t0, t1)}
        return self.finish(res, kwargs, t0, t1)

    def finish(self, res, kwargs, t0, t1):
        """The host side of a launched step: wait for its tokens and drafts, rank 0's copies to every rank, the accept."""
        rt = self.rt
        rows = int(kwargs["gk_rows"].shape[0])
        ks = getattr(rt, "_dfly_ksample", None)
        if ks is not None and ks[3]:
            # the kernel's tokens are the draw: its [rows_all, 1] token buffer at the request rows (no sampler program;
            # logprobs are not produced on this path)
            kt = res[-1].to("cpu").reshape(-1).to(torch.int64)
            gr = torch.from_numpy(ks[4].astype(np.int64))
            tokens = torch.zeros(rows, dtype=torch.int32)
            tokens[:gr.numel()] = kt.index_select(0, gr).to(torch.int32)
            sampled = {"token_ids": tokens, "logprobs": torch.zeros(rows, dtype=torch.float32)}
            rt._dfly_kstats = getattr(rt, "_dfly_kstats", [0, 0]); rt._dfly_kstats[0] += 1
        else:  # a filtered row: the platform sampler program on the kernel's logits
            rt._dfly_kstats = getattr(rt, "_dfly_kstats", [0, 0]); rt._dfly_kstats[1] += 1
            sampling = {k: v for k, v in kwargs.items() if k.startswith("sampling_")}
            sampled = self.head_fn(streams=res[-2], positions=kwargs["positions"], gk_rows=kwargs["gk_rows"], **sampling)
            tokens = sampled["token_ids"] if isinstance(sampled, dict) else sampled
        plan = getattr(rt, "_dfly_plan", None) or []
        t2 = time.perf_counter()
        tok = tokens.to("cpu").reshape(-1)[:rows].to(torch.int64)
        t3 = time.perf_counter()
        drafts = res[6 + _O].to("cpu").to(torch.int64)  # [6, 64]: column r = rank r's slot's drafts
        # the carry of the next call (this rank's hc_head mix rows and its selection shares) stays on the device; the
        # next build copies it device to device into its fixed input buffer before that launch
        rt._dfly_prev_out = res[0]
        rt._dfly_prev_sel = res[4 + _O]
        t4 = time.perf_counter()
        rt._dfly_time("kernel launch", t1 - t0)
        rt._dfly_time("sampler launch", t2 - t1)
        rt._dfly_time("wait tokens", t3 - t2)
        rt._dfly_time("carry + drafts D2H", t4 - t3)
        # canonical across the 64 ranks: rank 0's sampled tokens and drafts (one broadcast), so every rank's accept,
        # committed tokens and next-step state are the same whatever a rank computed locally
        slot_drafts = drafts[:, ::gk.CP].reshape(-1)  # [6 x 16]: each slot's first rank's column
        mine = torch.cat([tok, slot_drafts])
        canon = mine.clone()
        import torch.distributed as dist

        _shm_broadcast(rt, canon, dist)  # all 64 ranks are local: shared memory instead of a gloo broadcast
        if not torch.equal(canon, mine):
            rt._dfly_noncanon = getattr(rt, "_dfly_noncanon", 0) + 1
            if rt._dfly_noncanon <= 20:
                bad = (canon != mine).nonzero().reshape(-1)[:8].tolist()
                logger.warning("Hy4 GK DFly: rank %d's tokens / drafts differ from rank 0's at %s (step %d; %d token "
                               "rows first): own %s vs rank 0 %s; rank 0's are used", rt._gk_rank, bad, rt._dfly_steps,
                               rows, [int(mine[i]) for i in bad], [int(canon[i]) for i in bad])
        rt._t_sync = time.perf_counter()
        tok = canon[:rows]
        drafts = torch.zeros_like(drafts)
        drafts[:, ::gk.CP] = canon[rows:].reshape(drafts.shape[0], -1)
        b = rows // Q
        accepted = torch.zeros(b, dtype=torch.int32)
        state = {}
        syn = _SYNTHETIC_AL
        if syn is not None:
            rt._dfly_syn_calls = getattr(rt, "_dfly_syn_calls", 0) + 1
        for i, (slot, P, drafting) in enumerate(plan):
            t = tok[i * Q:(i + 1) * Q]
            d = drafts[:, gk.CP * slot]
            n = 0
            if drafting:
                if syn is None:
                    while n < min(Q - 1, _LIVE_DRAFTS) and int(d[n]) == int(t[n]):
                        n += 1
                else:
                    # synthetic acceptance (AgentX golden-AL rule): keep n drafts whatever their tokens, from the same
                    # draw on every rank (the step count and the slot seed it); the committed tokens are the real drafts
                    # d[0..n-1] then the target's own token after them, t[n] - the rows the kernel verified with those
                    # drafts as inputs, so the KV of rows 0..n is the KV of the committed tokens
                    n = _synthetic_accept(syn, min(Q - 1, _LIVE_DRAFTS), rt._dfly_syn_calls, slot)
                    t[:n] = d[:n]
            accepted[i] = n
            state[slot] = (P, n)
        rt._dfly_last = state  # slot -> (P, accepted): the slots the next call may draft for
        rt._dfly_time("accept", time.perf_counter() - t4)
        if _MOE_SPARSE and rt._gk_rank == 0 and plan and _MOE_COUNT_EVERY and rt._dfly_steps % _MOE_COUNT_EVERY == 0:
            t5 = time.perf_counter()
            _moe_count(rt, rt._moe_variant, res[7 + _O], len(plan))
            rt._dfly_time("moe counts", time.perf_counter() - t5)
        if _STREAMS_DUMP:
            _streams_dump(rt, res[4], plan)
        rt._dfly_stats[0] += sum(int(a) for a in accepted[:len(plan)])
        rt._dfly_stats[1] += len(plan)
        rt._dfly_stats[2] += sum(1 for p in plan if p[2])
        out = dict(sampled) if isinstance(sampled, dict) else {"token_ids": tokens}
        out["token_ids"] = tok.to(torch.int32)
        out["dfly_accepted"] = accepted
        out["dfly_drafts"] = torch.zeros((b, Q - 1), dtype=torch.int32)
        return out


class Hy4GKDFlyRuntime(Hy4GKDecodeRuntime):
    def _init_decode_token_io(self) -> None:
        # the DFly row buckets (Q a request) of the Hy4 staged runtime; ids from the host
        Hy4StagedRuntime._init_decode_token_io(self)
        self.decode_token_width = 0
        self.decode_token_assemble = False

    def build_compiled(self):
        super().build_compiled()
        if self.graphs != "decode":
            return
        from sglang_neuron.backend.stack import wrap_nki
        from sglang_neuron.model_executor import program_fence
        from sglang_neuron.model_executor.runtime_init import neuron_device

        _install_worker()
        if _TIMING:
            _install_sched_timers()
        q = self._dfly_block()
        if q != Q:
            raise ValueError(f"Hy4GKDFlyRuntime needs a DFly launch with Q = {Q} (got {q}: --speculative-algorithm "
                             "DFLASH --speculative-num-draft-tokens 7)")
        dev = neuron_device()
        rank = self._gk_rank
        L = int(self._gk_graph.config.num_hidden_layers)
        layers = draft_layers(L)
        store = Path(os.environ.get("HY4_DFLY_STORE") or os.path.join(os.environ.get("HY4_WORK", "/mnt/nvme/work"), "hy4gk/dfly/store_dfly"))
        import ml_dtypes

        extra = load_dfly(store, rank)
        gk_store = Path(os.environ["HY4_GK_STORE"])
        extra["embed_tokens_w"] = np.load(gk_store / f"rank{rank:02d}" / "embed_tokens_w.npy").view(ml_dtypes.bfloat16)
        extra["embed_vocab_base"] = np.array([[(rank % gk.CP) * (gk.VOCAB // gk.CP)]], np.int32)
        extra.update(io_buffers(len(layers)))
        # in-kernel sampling's per-rank tables: the column hash mix31(id ^ salt) of this rank's vocab shard and its
        # padding mask, replicated to the 128 head rows (the kernel loads them as plain rows)
        ids = rank * gk.V_SHARD + np.arange(gk.V_SHARD, dtype=np.int64)
        rows_all = gk.RANKS * gk.T_SHARD
        ch = _mix31_np(ids ^ 0x1E3779B9).astype(np.int32).reshape(1, -1)
        extra["dfly_sample_colhash"] = np.ascontiguousarray(np.broadcast_to(ch, (rows_all, ch.shape[1])))
        vocab = int(self._gk_graph.config.vocab_size)
        cb = np.where(ids >= vocab, -np.inf, 0.0).astype(np.float32).reshape(1, -1)
        extra["dfly_sample_colbias"] = np.ascontiguousarray(np.broadcast_to(cb, (rows_all, cb.shape[1])))
        for n in sorted(extra):
            self._gk_resident[n] = gk.to_torch(extra[n]).to(dev)
        scalars = dict(self._gk_scalars, export_full_layers=layers, dfly_kv_layers=layers, dfly_in_kernel_drafts=True)
        if _STREAMS_DUMP:
            scalars["emit_streams_trace"] = True
        self._moe_variant = 0
        if _MOE_SPARSE:
            from hy4kern import moe_sizes

            self._moe_variants = moe_sizes.variants()
            self._moe_stats = {"calls": 0, "region_layers": 0, "trips": 0, "region_wrong": 0, "prog_diff": 0,
                               "dropped": 0, "touched_sum": 0.0, "size_sum": 0.0, "live_sum": 0, "switches": 0,
                               "last_v": 0, "bad_logged": 0, "by_variant": {}}
            # the dense routed weights are not loaded (gk.load_weights): the kernel takes None for them
            scalars.update({n: None for n in gk.ROUTED_W}, moe_shared_first=_MOE_SHARED_FIRST)
            if rank == 0:
                logger.info("Hy4 GK MOE_SPARSE: touched-only routed experts, variants %s, shared expert first %s",
                            [(nm, mx, round(float(np.mean(sz)), 1)) for nm, mx, sz in self._moe_variants],
                            _MOE_SHARED_FIRST)
        self._gk_scalars = scalars
        old = self._gk_step
        import torch._dynamo  # noqa: F401
        from sglang_neuron.backend import stack
        from sglang_neuron.model_executor.graph_runner import _NO_EAGER_FALLBACK

        options = {**self._compile_options(), **_NO_EAGER_FALLBACK}
        options.pop("compiler_args", None)
        res_names = sorted(self._gk_resident)

        def _packed_kernel(variant: int = 0):
            # the kernel's inputs: the resident tensors, the packed step buffer and the device-resident carry
            sc = scalars
            if _MOE_SPARSE:  # one program a size variant, each under its own python function
                sc = dict(scalars, moe_sizes=tuple(self._moe_variants[variant][2]))
            pk = wrap_nki(make_shim(res_names + ["dfly_step_pack"] + list(_PACK_KEEP), sc,
                                    pack=("dfly_step_pack", self._pack_layout)), alias_outputs_in_place=True)[2]
            fn = _variant_fn(pk, self._moe_variants[variant][0]) if _MOE_SPARSE else (lambda *a: pk(*a))
            return torch.compile(fn, backend=stack.compile_backend_name(cpu_mode=False),
                                 fullgraph=True, dynamic=False, options=dict(options))
        self._dfly_packed_kernel = _packed_kernel
        if _QUEUE_DEPTH == 2 and self._gk_push:
            from hy4gk_serve import p3

            p3.before_transfer(self._q_quiesce)
        self._pack_layout = None
        self._gk_step = DFlyGKStep(self, None, self._gk_resident, old.head_fn)  # kernel built on the first step
        self.compiled = program_fence.wrap_compiled(self._gk_step, programs=2 * len(self._warm_shapes()))
        self._dfly_layers = layers
        self._dfly_keys = None
        self._dfly_last = {}
        self._dfly_plan = []
        self._dfly_prev_out = torch.zeros((gk.T_SHARD, gk.H), dtype=torch.bfloat16)
        self._dfly_prev_sel = torch.full((len(layers), gk.SPEC, TOPK), -1, dtype=torch.int32)
        self._dfly_stats = [0, 0, 0]
        self._dfly_steps = 0
        self._dfly_t = time.perf_counter()
        free = _free_hbm_gb(self._gk_cpu_group)
        logger.info("Hy4 GK DFly decode: rank %d, draft layers %s, drafter weights + embedding resident (%.2f GB a "
                    "rank); HBM free (min over ranks) %.2f GB before warm-up", rank, layers,
                    sum(int(np.asarray(v).nbytes) for v in extra.values()) / 2 ** 30, free)

    # ---- steps -----------------------------------------------------------------------------------------------------
    def build_model_inputs(self, md, token_ids, bucket, temperatures=None, token_plan=None, seeds=None,
                           filters=None, *, context=None):
        if self.graphs != "decode":
            return super().build_model_inputs(md, token_ids, bucket, temperatures, token_plan, seeds, filters,
                                              context=context)
        import ml_dtypes

        from sglang_neuron.model_executor.runtime_init import neuron_device

        b0 = time.perf_counter()
        if getattr(md, "lean", False):
            # the lean worker decode (_lean_decode_factory): the GK step reads only gk_* (+ positions / sampling_* on
            # the platform-sampler path, which the lean decode never takes): no platform inputs
            out = {"positions": md.positions}
        else:
            out = NeuronModelRuntime.build_model_inputs(self, md, token_ids, bucket, temperatures, token_plan, seeds,
                                                        filters, context=context)
        self._dfly_time("platform inputs", time.perf_counter() - b0)
        b1 = time.perf_counter()
        rows_n = int(md.batch_size)
        n = rows_n // Q
        gk_rows = np.zeros(bucket, np.int64)
        plan = []
        mine = None  # (P, bonus id, drafting, accepted row of the last call)
        bonus_of = {}
        keys = self._dfly_keys
        if keys is None:
            n = 0  # a warm-up / idle step (synthetic rows): every slot idle
        if n:
            positions = md.positions.reshape(-1)[:rows_n].tolist()
            ids = token_ids.reshape(-1)[:rows_n].tolist()
            P = [int(positions[i * Q]) for i in range(n)]
            slots = self._dfly_assign(list(keys[:n]), P, md)
            for i, s in enumerate(slots):
                last = self._dfly_last.get(s)
                drafting = last is not None and last[0] + last[1] + 1 == P[i]
                plan.append((s, P[i], drafting))
                bonus_of[s] = int(ids[i * Q])
                gk_rows[i * Q:(i + 1) * Q] = gk.SPEC * s + np.arange(Q)
                if s == self._gk_slot:
                    mine = (P[i], int(ids[i * Q]), drafting, last[1] if drafting else 0)
        self._dfly_plan = plan
        # in-kernel sampling inputs
        # kernel row SPEC * slot + j <- request row i * Q + j: its draw key (folded seed, input position),
        # 1 / T and the noise sign (greedy rows and idle rows: inv 1, no noise)
        rows_all = gk.RANKS * gk.T_SHARD
        keys_k = np.zeros((rows_all, 1), np.int32)
        inv_k = np.ones((rows_all, 1), np.float32)
        neg_k = np.zeros((rows_all, 1), np.float32)
        ok = True
        if n and temperatures is not None:
            t = np.zeros(rows_n, np.float32)
            tt = temperatures.to("cpu", torch.float32).reshape(-1).numpy()[:rows_n]
            t[:tt.size] = tt
            samp = t > 0
            if filters is not None:
                ff = filters.to("cpu", torch.float32).numpy()[:rows_n]
                m = samp[:ff.shape[0]]
                # a filtered row: this step takes the platform sampler
                ok = not bool((m & ((ff[:, 0] < (1 << 30)) | (ff[:, 1] < 1) | (ff[:, 2] > 0))).any())
            if samp.any():
                sd = np.zeros(rows_n, np.int64)
                if seeds is not None:
                    ss = seeds.to("cpu").reshape(-1).numpy()[:rows_n].astype(np.int64)
                    sd[:ss.size] = ss
                pos_all = md.positions.reshape(-1)[:rows_n].to("cpu").numpy().astype(np.int64)
                keys = _mix31_np(_mix31_np(_fold_seeds_np(sd)) ^ (pos_all & _LANE31))
                r = gk_rows[:rows_n][samp]
                keys_k[r, 0] = keys[samp].astype(np.int32)
                inv_k[r, 0] = np.float32(1.0) / t[samp]
                neg_k[r, 0] = -1.0
        self._dfly_ksample = (keys_k, inv_k, neg_k, ok, gk_rows[:rows_n].copy())
        self._dfly_time("slot assign", time.perf_counter() - b1)
        b2 = time.perf_counter()
        rank, c = self._gk_rank, self._gk_rank % gk.CP
        per = rank_rows(rank, 0 if mine is None else mine[0], 0 if mine is None else Q, self._gk_context)
        bonus = PAD if mine is None else mine[1]
        emb = lambda t: self._gk_embed[t:t + 1].to(torch.float32).numpy()[0].astype(ml_dtypes.bfloat16)  # noqa: E731
        rows8 = [bonus] + [MASK_ID] * (gk.SPEC - 1)
        x_draft = np.stack([emb(t) for t in rows8[gk.T_SHARD * c:gk.T_SHARD * (c + 1)]])
        fm = np.zeros((gk.T_SHARD, 1), np.float32)
        fm[0, 0] = 1.0 if c == 0 else 0.0
        blk = np.full((gk.SPEC, TOPK - CAP), -1, np.int32)
        ids8 = np.full((gk.SPEC, 1), PAD, np.int32)
        if mine is not None:
            for j in range(Q):
                blk[j, :j + 1] = np.arange(mine[0], mine[0] + j + 1)
            ids8[0, 0] = bonus
            if mine[2]:
                ids8[1:Q, 0] = -1  # rows 1-6: the kernel's drafts
        prev_out = self._dfly_prev_out
        prev_sel = self._dfly_prev_sel
        dstep = {"dfly_x_draft": x_draft, "dfly_fuse_mask": fm, "dfly_bonus_embed": emb(bonus)[None],
                 "dfly_prev_out": prev_out, "dfly_acc_row": np.array([[0 if mine is None else mine[3]]], np.int32),
                 "dfly_prev_selections": prev_sel, "dfly_block_selection": blk,
                 "dfly_tp_slot": np.array([[(rank % 8) // gk.CP]], np.int32), "dfly_ids": ids8,
                 "dfly_row0": np.array([[gk.T_SHARD * c]], np.int32),
                 "dfly_slot_rank": np.array([[gk.CP * (rank // gk.CP)]], np.int32),
                 "dfly_pair_row": np.array([[8 * (rank // 8)]], np.int32),
                 "dfly_bonus_embed2": np.stack([emb(bonus_of.get(2 * (self._gk_slot // 2) + h, PAD)) for h in (0, 1)])}
        dstep.update(dfly_sample_keys=self._dfly_ksample[0], dfly_sample_inv=self._dfly_ksample[1],
                     dfly_sample_neg=self._dfly_ksample[2])
        if _MOE_SPARSE:
            # the live rows: rows 0 .. 6 of every slot with a request (row 7 and idle slots are padding); the step's
            # program variant from the number of live slots - the same on every rank (host work: the device has no
            # way to choose its own program)
            from hy4kern import moe_sizes

            lv = np.zeros((rows_all, 1), np.float32)
            for s, _, _ in plan:
                lv[gk.SPEC * s:gk.SPEC * s + min(Q, _LIVE_DRAFTS + 1), 0] = 1.0
            dstep["moe_live"] = lv
            self._moe_variant = moe_sizes.pick(self._moe_variants, -(-len(plan) * min(Q, _LIVE_DRAFTS + 1) // Q))
        hosts = [gk.to_torch(per[k]) for k in gk.PER_STEP] + \
                [v if isinstance(v, torch.Tensor) else gk.to_torch(v) for v in (dstep[k] for k in DFLY_STEP)] + \
                [torch.from_numpy(gk_rows)]
        names = list(gk.PER_STEP) + list(DFLY_STEP) + ["gk_rows"]
        self._dfly_time("host step arrays", time.perf_counter() - b2)
        b3 = time.perf_counter()
        return self._dfly_pack_upload(out, names, hosts, neuron_device(), b3, n)

    def _q_quiesce(self) -> None:
        """HY4_GK_QUEUE_DEPTH=2, before a new request's push may start (p3.before_transfer): wait for the launch in
        flight. It may still write KV rows of the request that just left the slot the new one gets; once it has
        finished on every rank (the prefill pushes only after every rank handed out its destination ids), no decode
        program writes that slot until the new request's first step. The launch stays to be read by the next call."""
        st = self.__dict__.get("_q_state")
        if st is not None and st["flight"] is not None:
            import torch_neuronx

            torch_neuronx.synchronize()
            st["quiesced"] = st.get("quiesced", 0) + 1

    def _dfly_time(self, phase: str, dt: float) -> None:
        """HY4_DFLY_TIMING=1: per-phase host times of the step, averaged over 64 steps in the log (rank 0)."""
        if not _TIMING:
            return
        t = self.__dict__.setdefault("_dfly_tm", {})
        t[phase] = t.get(phase, 0.0) + dt

    def _dfly_pack_upload(self, out, names, hosts, dev, b3, n):
        """The small step inputs into one fixed host byte buffer and ONE copy to its fixed device buffer (the kernel reads
        typed views of it). The carry and gk_rows go to their own fixed device buffers (no new IO address sets); a
        host input whose value did not change since the last step is not copied again (the buffer still holds it)."""
        items = [(nm, h) for nm, h in zip(names[:-1], hosts[:-1]) if nm not in _PACK_KEEP]
        if self._pack_layout is None:
            lay, off = [], 0
            for nm, h in items:
                if h.dtype not in _NL_DT:
                    raise ValueError(f"packed step inputs: {nm} has dtype {h.dtype}")
                nb = h.numel() * h.element_size()
                lay.append((nm, off, nb, tuple(h.shape), _NL_DT[h.dtype]))
                off += (nb + 63) // 64 * 64
            self._pack_layout = lay
            self._pack_host = torch.zeros(off, dtype=torch.uint8)
            self._pack_dev = torch.empty(off, dtype=torch.uint8, device=dev)
            self._pack_sig = [(nm, tuple(h.shape), h.dtype) for nm, h in items]
        elif [(nm, tuple(h.shape), h.dtype) for nm, h in items] != self._pack_sig:
            raise RuntimeError("packed step inputs: their shapes / dtypes changed after the layout was fixed")
        for (nm, off, nb, _, _), (_, h) in zip(self._pack_layout, items):
            self._pack_host[off:off + nb].copy_(h.contiguous().reshape(-1).view(torch.uint8))
        self._pack_dev.copy_(self._pack_host)
        rest = []
        for nm in list(_PACK_KEEP) + ["gk_rows"]:
            h = hosts[names.index(nm)]
            key = (nm, tuple(h.shape), h.dtype)
            pair = self._gk_bufs.get(key)
            if pair is None:
                pair = self._gk_bufs[key] = [torch.empty(tuple(h.shape), dtype=h.dtype, device=dev) for _ in range(2)]
            buf = pair[0]
            if h.device.type == "cpu":
                if not hasattr(self, "_gk_last_up"):
                    self._gk_last_up = {}
                last = self._gk_last_up.get(key)
                if last is not None and torch.equal(last, h):
                    rest.append(buf)
                    continue
                self._gk_last_up[key] = h.clone()
            buf.copy_(h)
            rest.append(buf)
        out["gk_inputs"] = [self._pack_dev] + rest[:-1]
        out["gk_rows"] = rest[-1]
        self._dfly_time("uploads", time.perf_counter() - b3)
        self._dfly_log(n)
        return out

    def _dfly_log(self, n: int) -> None:
        if not n:
            return
        self._dfly_steps += 1
        if _STEP_LOG and self._gk_rank == 0:
            f = self.__dict__.get("_step_log_f")
            if f is None:
                f = self._step_log_f = open(_STEP_LOG, "a", buffering=1 << 16)
            f.write("%d %.6f %d %d\n" % (self._dfly_steps, time.time(), n, getattr(self, "_moe_variant", 0)))
            if self._dfly_steps % 256 == 0:
                f.flush()
        _nrt_prof.window(self._dfly_steps, n, self._gk_rank)  # HY4_PROF_DIR: a device profile of a chosen step
        if self._dfly_steps % 1024 == 1 and self._gk_rank % 16 == 0:
            logger.info("Hy4 GK DFly: rank %d HBM free %.2f GB at step %d", self._gk_rank, _free_hbm_gb(None),
                        self._dfly_steps)
        if self._dfly_steps % 1024 == 1 and self._gk_rank == 0:
            logger.info("Hy4 GK DFly kernel sampling: steps drawn in kernel / by the platform sampler %s",
                        getattr(self, "_dfly_kstats", [0, 0]))
        if _TIMING and self._dfly_steps % 64 == 0:
            import torch.distributed as dist

            st = self.__dict__.get("_gap", [0.0, 0.0, 0])
            mine = torch.tensor([st[0] / max(st[2], 1), st[1]], dtype=torch.float64)
            allg = [torch.zeros_like(mine) for _ in range(gk.RANKS)]
            dist.all_gather(allg, mine, group=self._gk_cpu_group)
            self._gap = [0.0, 0.0, 0]
            if self._gk_rank == 0:
                a = torch.stack(allg)
                top = torch.argsort(a[:, 0], descending=True)[:5].tolist()
                logger.info("Hy4 GK DFly host gap broadcast -> launch (ms, 64 steps): mean over ranks %.2f, slowest "
                            "ranks (mean, max) %s", float(a[:, 0].mean()) * 1e3,
                            {r: (round(float(a[r, 0]) * 1e3, 2), round(float(a[r, 1]) * 1e3, 1)) for r in top})
        if _TIMING and self._dfly_steps % 64 == 0 and self._gk_rank == 0:
            tm = self.__dict__.get("_dfly_tm", {})
            logger.info("Hy4 GK DFly timing (ms a step, 64 steps, %d requests now): %s", n,
                        {k: round(v * 1e3 / 64, 2) for k, v in tm.items()})
            self._dfly_tm = {}
            it = _SCHED_T.get("_iters", 0)
            if it:
                logger.info("Hy4 GK DFly scheduler phases (ms an iteration, %d iterations): %s", it,
                            {k: round(v * 1e3 / it, 2) for k, v in _SCHED_T.items() if not k.startswith("_")})
                t_loop = _SCHED_T.get("_t_loop")
                _SCHED_T.clear()
                _SCHED_T["_t_loop"] = t_loop
        if self._dfly_steps % 64 == 0 and self._gk_rank == 0:
            acc, req, dr = self._dfly_stats
            now = time.perf_counter()
            logger.info("Hy4 GK DFly: %d steps, accept length %.2f over %d request-steps (%d with drafts), last 64 steps "
                        "%.1f ms each", self._dfly_steps, 1 + acc / max(req, 1), req, dr, (now - self._dfly_t) * 1e3 / 64)
            self._dfly_t = now

    def _dfly_assign(self, keys: list, positions: list, md) -> list:
        """The slot of each request (row 0 of its Q rows): a request keeps its slot while each step's position is past
        its last one by 1..Q; new requests are admitted (hy4gk_serve's remap / push), as Hy4GKDecodeRuntime._gk_assign
        does for one row a step."""
        live, admit, pushed = {}, [], []
        held = dict(self._gk_slots)
        for k, p in zip(keys, positions):
            if k in held and held[k][1] < p <= held[k][1] + Q:
                live[k] = (held.pop(k)[0], p)
        used = {s for s, _ in live.values()}
        free = sorted(set(range(gk.SLOTS)) - used)
        for j, (k, p) in enumerate(zip(keys, positions)):
            if k in live:
                continue
            if self._gk_push:
                from hy4gk_serve.p3 import slot_of

                s = slot_of(k)
                if s not in free:
                    raise RuntimeError(f"Hy4 GK DFly: request-pool row {k}'s slot {s} is held by another request")
                free.remove(s)
                live[k] = (s, p)
                pushed.append((s, int(p)))
                continue
            if not free:
                raise RuntimeError(f"Hy4 GK DFly: more than {gk.SLOTS} running requests")
            s = free.pop(0)
            live[k] = (s, p)
            pages = [int(b) for b in md.block_table[j * Q].tolist() if int(b) >= 0]
            admit.append((s, pages[: -(-int(p) // 1024)] if p else [], int(p)))
        self._gk_slots = live
        # a new request in a slot: no drafts from the slot's last outputs
        for a in admit + pushed:
            self._dfly_last.pop(a[0], None)
        if admit:
            t0 = time.time()
            if os.environ.get("HY4_GK_REMAP", "direct") == "direct":
                self._gk_remap.admit_direct(self.sgl_model.kv_store, admit, self._gk_slot,
                                            int(self._gk_resident["kv_cache_all"].shape[1]), self._gk_write_dense)
            else:
                self._gk_remap.admit(self.sgl_model.kv_store, admit, self._gk_slot, self._gk_write_caches)
            if self._gk_rank % gk.CP == 0 and self._gk_slot in [a[0] for a in admit]:
                logger.info("Hy4 GK DFly: admitted %d request(s) (slots %s, lengths %s) in %.2fs", len(admit),
                            [a[0] for a in admit], [a[2] for a in admit], time.time() - t0)
        return [live[k][0] for k in keys]


_PATCHED = {"done": False}
# HY4_DFLY_CHECK=1: every decode step, check that all ranks hold the same batch (rids, committed lengths, last ids)
_CHECK = os.environ.get("HY4_DFLY_CHECK", "0") == "1"


def _check_batch(rt, batch) -> None:
    """Refuse a step whose batch differs between the ranks (a rank-local scheduler divergence), naming what differs."""
    import hashlib

    import torch.distributed as dist

    reqs = batch.reqs
    items = [(str(r.rid), int(r.kv.kv_committed_len), int(r.kv.req_pool_idx),
              int(r.output_ids[-1]) if r.output_ids else int(r.origin_input_ids[-1])) for r in reqs]
    h = int.from_bytes(hashlib.blake2b(repr(items).encode(), digest_size=7).digest(), "little")
    t = torch.tensor([h, -h, len(items), -len(items)], dtype=torch.int64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=rt._gk_cpu_group)
    if int(t[0]) != int(-t[1]) or int(t[2]) != int(-t[3]):  # global max != global min: every rank sees the same
        got = [None] * dist.get_world_size(rt._gk_cpu_group)
        dist.all_gather_object(got, items, group=rt._gk_cpu_group)
        base = got[0]
        diff = {r: g for r, g in enumerate(got) if g != base}
        logger.error("Hy4 GK DFly: the ranks' decode batches differ (rank 0: %s; differing ranks: %s)", base,
                     {r: g for r, g in list(diff.items())[:6]})
        raise RuntimeError(f"Hy4 GK DFly: decode batch differs on ranks {sorted(diff)} (see the log)")


def _lean_decode_factory(dfly_worker, full_decode):
    """The DFly worker's decode without what only the platform graphs read (the
    page-level block table and its live mask, the slot mapping, the platform drafter's lookahead inputs, the platform
    build_model_inputs): positions, candidate ids and sampling parameters go straight to this runtime. A step that
    needs the platform path - a filtered sampled row (the platform sampler), or slot admission without ADMIT=push
    (reads the block table) - takes the full decode."""
    from types import SimpleNamespace

    def _decode(self, batch):
        from sglang.srt.utils.common import DynamicGradMode

        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.managers.utils import GenerationBatchResult
        from sglang.srt.speculative.draft_worker_common import make_draft_input_v2

        from sglang_neuron.backend import device_io
        from sglang_neuron.model_executor.async_execution import refuse_invalid_token_ids

        rt = self.model._runtime_for("decode")
        if not getattr(rt, "_gk_push", False):
            return full_decode(self, batch)
        q = self.q
        n = len(batch.reqs)
        rows = n * q
        sampling = rt._sampling_kwargs(dfly_worker._Sampling(batch.sampling_info))
        f = sampling.get("filters")
        t = sampling.get("temperatures")
        needs_full = False
        if f is not None and t is not None:
            tt = t.to("cpu").reshape(-1)
            ff = f.to("cpu")
            needs_full = bool(((tt > 0) & ((ff[:, 0] < (1 << 30)) | (ff[:, 1] < 1) | (ff[:, 2] > 0))).any())
        if _QUEUE_DEPTH == 2:
            return _decode_q(self, batch, rt, sampling, needs_full)
        if needs_full:
            return full_decode(self, batch)
        sampling = {k: v.repeat_interleave(q, dim=0) if isinstance(v, torch.Tensor) and v.dim() else v
                    for k, v in sampling.items()}
        lens = np.array([int(req.kv.kv_committed_len) for req in batch.reqs], dtype=np.int64)
        cand = np.full((n, q), -1, dtype=np.int64)
        for i, req in enumerate(batch.reqs):
            cand[i, 0] = req.output_ids[-1] if req.output_ids else req.origin_input_ids[-1]
            held = None if dfly_worker._NO_DRAFTS else self.drafts.get(req.rid)
            if held is not None and held[0] == lens[i]:
                cand[i, 1:] = held[1]
        positions = torch.from_numpy((lens[:, None] + np.arange(q, dtype=np.int64)[None, :]).reshape(-1))
        md = SimpleNamespace(lean=True, batch_size=rows, num_tokens=rows, positions=positions, is_prefill=False)
        bucket = rt.buckets.seqs_bucket(rows)
        ids = torch.from_numpy(np.clip(cand, 0, None).reshape(-1).astype(np.int32))
        rt._dfly_keys = [int(req.kv.req_pool_idx) for req in batch.reqs]
        try:
            kwargs = rt.build_model_inputs(md, token_ids=ids, bucket=bucket, **sampling)
            with DynamicGradMode(), torch.compiler.set_stance("fail_on_recompile"):
                device_io.before_launch()
                with device_io.pre_execute_scope():
                    out = rt.compiled(**kwargs)
                event = device_io.after_launch()
            tokens, accepted, drafts = device_io.readback_many(
                [out["token_ids"], out["dfly_accepted"], out["dfly_drafts"]], event)
        finally:
            rt._dfly_keys = None
        tokens = tokens[:rows].to(torch.int64).view(n, q)
        refuse_invalid_token_ids(tokens.reshape(-1), rt.vocab_size)
        accepted = accepted[:n].to(torch.int64)
        drafts = drafts[:n].to(torch.int64).numpy()
        accept_lens = (accepted + 1).to(torch.int32)
        new_lens = torch.from_numpy(lens) + accept_lens.to(torch.int64)
        for i, req in enumerate(batch.reqs):
            self.drafts[req.rid] = (int(new_lens[i]), drafts[i])
        self._log(n, int(accepted.sum()), cand)
        out_tokens = tokens.clone()
        out_tokens[torch.arange(q)[None, :] > accepted[:, None]] = -1
        return GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=out_tokens.reshape(-1), accept_lens=accept_lens,
            next_draft_input=make_draft_input_v2(bonus_tokens=tokens.gather(1, accepted[:, None])[:, 0],
                                                             new_seq_lens=new_lens),
            speculative_num_draft_tokens=q, new_seq_lens=new_lens, can_run_cuda_graph=False)

    def _q_launch(self, rt, st, keys, sampling):
        """Launch one step of the requests ``keys`` from the runtime's own per-request state (device position, last
        committed token), without waiting for it."""
        from sglang.srt.utils.common import DynamicGradMode

        from sglang_neuron.backend import device_io

        q = self.q
        n = len(keys)
        rows = n * q
        pos = np.array([st["req"][k]["pos"] for k in keys], dtype=np.int64)
        cand = np.zeros((n, q), dtype=np.int64)
        cand[:, 0] = [st["req"][k]["bonus"] for k in keys]
        positions = torch.from_numpy((pos[:, None] + np.arange(q, dtype=np.int64)[None, :]).reshape(-1))
        md = SimpleNamespace(lean=True, batch_size=rows, num_tokens=rows, positions=positions, is_prefill=False)
        ids = torch.from_numpy(cand.reshape(-1).astype(np.int32))
        rt._dfly_keys = list(keys)
        try:
            kwargs = rt.build_model_inputs(md, token_ids=ids, bucket=rt.buckets.seqs_bucket(rows), **sampling)
            with DynamicGradMode(), torch.compiler.set_stance("fail_on_recompile"):
                device_io.before_launch()
                with device_io.pre_execute_scope():
                    h = rt.compiled(dfly_launch_only=True, **kwargs)
                device_io.after_launch()
        finally:
            rt._dfly_keys = None
        st["flight"] = (list(keys), [st["req"][k] for k in keys], h, kwargs)
        st["launches"] += 1

    def _q_read(self, rt, st):
        """Wait for the launch in flight and move its committed tokens (accepted drafts + the target's token) into
        the FIFOs of the requests that are still the ones it was launched for."""
        from sglang_neuron.model_executor.async_execution import refuse_invalid_token_ids

        q = self.q
        keys, recs, h, kwargs = st["flight"]
        st["flight"] = None
        out = rt._gk_step.finish(h["dfly_res"], kwargs, *h["dfly_t"])
        n = len(keys)
        tokens = out["token_ids"][:n * q].to(torch.int64).view(n, q)
        refuse_invalid_token_ids(tokens.reshape(-1), rt.vocab_size)
        accepted = out["dfly_accepted"][:n].to(torch.int64).tolist()
        for i, k in enumerate(keys):
            r = recs[i]
            if st["req"].get(k) is not r:  # the request left (or was re-admitted) while the launch ran: discarded
                st["discarded"] += 1
                continue
            got = tokens[i, :accepted[i] + 1].tolist()
            r["fifo"].extend(got)
            r["pos"] += len(got)
            r["bonus"] = got[-1]

    def _decode_q(self, batch, rt, sampling, needs_full):
        """HY4_GK_QUEUE_DEPTH=2 (launch-ahead). The runtime keeps, per request (key = request-pool row): the device
        position of its next step, its last committed token and a FIFO of committed tokens the scheduler has not
        got yet. A call (1) drops the requests that left and admits the new ones (position = the scheduler's
        committed length), (2) reads the launch in flight, and launches / reads again while a request of the batch
        has no token (a request's first call: its first step is not in the launch that was in flight), (3) launches
        the next step of the batch and returns WITHOUT waiting for it, handing every request up to 7 FIFO tokens.
        A request the scheduler committed fewer tokens for than it was handed (a grammar cut) is re-admitted at the
        scheduler's length. A filtered sampled row (platform sampler) drops this state and takes the full decode."""
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.managers.utils import GenerationBatchResult
        from sglang.srt.speculative.draft_worker_common import make_draft_input_v2

        q = self.q
        n = len(batch.reqs)
        st = rt.__dict__.get("_q_state")
        if st is None:
            st = rt._q_state = {"req": {}, "flight": None, "launches": 0, "calls": 0, "double": 0, "discarded": 0,
                                "resync": 0, "fifo_max": 0, "handed": 0, "req_calls": 0}
            if rt._gk_rank == 0:
                logger.info("Hy4 GK DFly: HY4_GK_QUEUE_DEPTH=2: launch-ahead decode (per-request token FIFO)")
        keys = [int(req.kv.req_pool_idx) for req in batch.reqs]
        lens = np.array([int(req.kv.kv_committed_len) for req in batch.reqs], dtype=np.int64)
        live = set(keys)
        for k in [k for k in st["req"] if k not in live]:
            del st["req"][k]
        for i, (k, req) in enumerate(zip(keys, batch.reqs)):
            r = st["req"].get(k)
            if r is not None and (r["rid"] != req.rid or r["delivered"] != int(lens[i])):
                # another request in this pool row, or the scheduler committed fewer tokens than it was handed
                st["resync"] += int(r["rid"] == req.rid)
                r = None
            if r is None:
                st["req"][k] = {"rid": req.rid, "pos": int(lens[i]), "delivered": int(lens[i]), "fifo": [],
                                "bonus": int(req.output_ids[-1] if req.output_ids else req.origin_input_ids[-1])}
        sampling_q = {k: v.repeat_interleave(q, dim=0) if isinstance(v, torch.Tensor) and v.dim() else v
                      for k, v in sampling.items()}
        st["calls"] += 1
        st["req_calls"] += n
        if needs_full:
            # the platform-sampler path works from the scheduler's own state: let the launch in flight finish, drop
            # the runtime's state (tokens not handed yet are recomputed from the scheduler's committed lengths: the
            # same positions, the same draws) and take the full decode; the next lean call re-admits every request
            if st["flight"] is not None:
                _q_read(self, rt, st)
            rt._q_state = None
            return full_decode(self, batch)
        reads = 0
        while any(not st["req"][k]["fifo"] for k in keys):
            if st["flight"] is None:
                _q_launch(self, rt, st, keys, sampling_q)
            _q_read(self, rt, st)
            reads += 1
        st["double"] += int(reads > 1)
        # the launch-ahead: the batch's next step runs while the scheduler works on this call's tokens
        if st["flight"] is None and max(len(st["req"][k]["fifo"]) for k in keys) < _QUEUE_FIFO_MAX:
            _q_launch(self, rt, st, keys, sampling_q)
        tokens = torch.zeros((n, q), dtype=torch.int64)
        accepted = torch.zeros(n, dtype=torch.int64)
        for i, k in enumerate(keys):
            r = st["req"][k]
            st["fifo_max"] = max(st["fifo_max"], len(r["fifo"]))
            got = r["fifo"][:q]
            del r["fifo"][:len(got)]
            tokens[i, :len(got)] = torch.tensor(got, dtype=torch.int64)
            accepted[i] = len(got) - 1
            r["delivered"] = int(lens[i]) + len(got)
            st["handed"] += len(got)
        if rt._gk_rank == 0 and st["calls"] % 1024 == 0:
            logger.info("Hy4 GK DFly queue: %d calls, %d launches, %d calls that read twice (a request's first step), "
                        "%d request-launches discarded, %d re-admissions, %d waits before a push, largest FIFO %d "
                        "tokens, %.2f tokens handed a request-call", st["calls"], st["launches"], st["double"],
                        st["discarded"], st["resync"], st.get("quiesced", 0), st["fifo_max"],
                        st["handed"] / max(st["req_calls"], 1))
        accept_lens = (accepted + 1).to(torch.int32)
        new_lens = torch.from_numpy(lens) + accept_lens.to(torch.int64)
        zeros = np.zeros(q - 1, dtype=np.int64)
        for i, req in enumerate(batch.reqs):
            self.drafts[req.rid] = (int(new_lens[i]), zeros)
        self._log(n, int(accepted.sum()), np.full((n, q), -1, dtype=np.int64))
        out_tokens = tokens.clone()
        out_tokens[torch.arange(q)[None, :] > accepted[:, None]] = -1
        return GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=out_tokens.reshape(-1), accept_lens=accept_lens,
            next_draft_input=make_draft_input_v2(bonus_tokens=tokens.gather(1, accepted[:, None])[:, 0],
                                                 new_seq_lens=new_lens),
            speculative_num_draft_tokens=q, new_seq_lens=new_lens, can_run_cuda_graph=False)

    return _decode


def _install_worker() -> None:
    """Serve DFLASH with the stock Hy4 DFly worker, its ``_decode`` wrapped (in place on the class, so a worker built
    before this runtime is covered too) to hand this runtime each decode batch's request keys (req_pool_idx, the slot
    map's key) before it builds the step."""
    if _PATCHED["done"]:
        return
    from sglang_neuron.models.hy4 import dfly_worker

    cls = dfly_worker.worker_class()
    if getattr(cls, "_hy4gk_dfly", False):
        _PATCHED["done"] = True
        return
    stock = cls._decode

    def _decode(self, batch):
        rt = self.model._runtime_for("decode")
        rt._dfly_keys = [int(req.kv.req_pool_idx) for req in batch.reqs]
        if _CHECK:
            _check_batch(rt, batch)
        try:
            return stock(self, batch)
        finally:
            rt._dfly_keys = None

    cls._decode = _lean_decode_factory(dfly_worker, _decode)  # the lean decode, the full one as its fallback
    cls._hy4gk_dfly = True
    _PATCHED["done"] = True


_install_worker()
