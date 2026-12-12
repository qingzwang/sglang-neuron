"""Queue a final's KV hand-off right after its own engine call instead of after the whole forward (DSV41_PF_EARLY_SEND).

SGLang queues a request's last-chunk KV send in ``process_batch_result_disagg_prefill``, which runs once the forward's
``run_batch`` has returned, i.e. after the LAST engine call of the forward. The dsv41cp prefill serves a forward's
requests one engine call each (prefill_host_cp.extend), so a final followed in its forward by other calls (a 16K chunk
continuation, other finals, a pair) waited for all of them before its transfer worker even saw the room: in an AgentX
hour 12 % of the rooms, hand-off pickup p50 579 / p90 1,527 ms against 12 / 44 ms for the rest (TTFT_FRONT_STUDY.md 9).

With this module, prefill_host_cp._final_done calls ``after_final(req, tok)`` once the room is registered for the
hand-off. For a request on SGLang's ordinary path (final call of the request, not aborted / discarded, no logprobs,
grammar or sampling mask, bootstrap done, not SGLang's fake warm-up request), it runs exactly the per-request steps of
``process_batch_result_disagg_prefill``'s ordinary branch, through the scheduler's own methods: the prefill-finished
stamp, the first token into ``output_ids``, ``checkpoint_disagg_prefill``, the disagg inflight queue, the cleared
hidden states, ``send_kv_chunk(req, last_chunk=True)`` (the same transfer worker sends the same pages) and the
transfer-queue stamp. It marks the request, and the wrapped ``process_batch_result_disagg_prefill`` then runs on a view
of the batch without the marked requests (their entries removed from the result's per-request lists), so nothing is
done twice. Any request that does not meet the conditions stays on SGLang's path unchanged. Every rank calls it for the
same requests in the same order (extend's call order), so the ranks' sends match.

The scheduler is the one running the current forward: ``Scheduler.run_batch`` is wrapped to record it. Both targets are
md5-pinned against SGLang 43881a7: a different SGLang refuses to start with the switch on.
DSV41_PF_EARLY_SEND=0: SGLang's send after the forward (as up to this switch).

The radix-cache checkpoint after the forward (DSV41_PF_LATE_CHECKPOINT, default 1): ``checkpoint_disagg_prefill``
(SGLang's tree insert of the request's whole token sequence, then a match over it) takes host time that grows with the
request's length; ``after_final`` as a whole took 16 / 103 / 640 ms (p50 / p90 / max) in an AgentX hour, up to
~0.8 ms per 1K tokens of the request. Run inside ``after_final`` it delays the rest of the forward: the next call, and the second final of a batched pair whose room
registers only after it. So ``after_final`` queues the send first and leaves the checkpoint to the wrapped
``process_batch_result_disagg_prefill``, which checkpoints the early-sent requests (in batch order, before SGLang's
pass over the others) at the point where SGLang always did. Nothing reads the request's tree state in between: the
inflight queue that later releases the request is polled after process_batch_result, and the send reads only the
request's own req_to_token row (the DSv4.1 hand-off pushes from the block table the plugin registered at the final
call, so its bytes do not depend on the checkpoint either). Requires SGLang's KV checksum off (it digests req_to_token
pages, which a checkpoint may repoint). DSV41_PF_LATE_CHECKPOINT=0: the checkpoint inside after_final, before the
send (SGLang's order)."""
from __future__ import annotations

import copy
import logging
import os

logger = logging.getLogger(__name__)

ON = os.environ.get("DSV41_PF_EARLY_SEND", "1") == "1"
LATE_CKPT = os.environ.get("DSV41_PF_LATE_CHECKPOINT", "1") == "1"
_PBR = ("sglang.srt.disaggregation.prefill", "SchedulerDisaggregationPrefillMixin.process_batch_result_disagg_prefill")
_RUN = ("sglang.srt.managers.scheduler", "Scheduler.run_batch")
_TARGETS_MD5 = {_PBR: "27a83c0ccd496600b2d4eca00577a840", _RUN: "afa792c782bfe5e3914d892209b15982"}
_SCHED = [None]
_INSTALLED = [False]
STATS = {"early": 0, "normal": 0, "late_checkpoints": 0}


def install() -> None:
    """Wrap run_batch (record the scheduler) and process_batch_result_disagg_prefill (skip early-sent requests)."""
    if _INSTALLED[0] or not ON:
        return
    from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin as M
    from sglang.srt.managers.scheduler import Scheduler

    from sglang_neuron.sglang_patches import source_guard

    source_guard.check_targets(_TARGETS_MD5, __name__)
    run0, pbr0 = Scheduler.run_batch, M.process_batch_result_disagg_prefill

    def run_batch(self, batch, *a, **kw):
        _SCHED[0] = self
        try:
            return run0(self, batch, *a, **kw)
        finally:
            _SCHED[0] = None

    def process_batch_result_disagg_prefill(self, batch, result):
        keep = [i for i, r in enumerate(batch.reqs) if not getattr(r, "_dsv41_early_sent", False)]
        if len(keep) == len(batch.reqs):
            return pbr0(self, batch, result)
        for r in batch.reqs:
            r.__dict__.pop("_dsv41_early_sent", None)
            if r.__dict__.pop("_dsv41_checkpoint_due", False):  # DSV41_PF_LATE_CHECKPOINT: SGLang's checkpoint
                self.checkpoint_disagg_prefill(r)
                STATS["late_checkpoints"] += 1
        view_b, view_r = copy.copy(batch), copy.copy(result)
        view_b.reqs = [batch.reqs[i] for i in keep]
        view_r.next_token_ids = result.next_token_ids[keep] if len(keep) else result.next_token_ids[:0]
        for name in ("extend_input_len_per_req", "extend_logprob_start_len_per_req"):
            v = getattr(result, name, None)
            if v is not None:
                setattr(view_r, name, [v[i] for i in keep])
        return pbr0(self, view_b, view_r)

    Scheduler.run_batch = run_batch
    M.process_batch_result_disagg_prefill = process_batch_result_disagg_prefill
    if "process_batch_result_disagg_prefill" in vars(Scheduler):  # a class-level copy would bypass the mixin's
        Scheduler.process_batch_result_disagg_prefill = process_batch_result_disagg_prefill
    _INSTALLED[0] = True
    logger.info("DSv41 prefill: a final's KV send is queued right after its own engine call (DSV41_PF_EARLY_SEND=1); "
                "its radix-cache checkpoint %s", "after the forward (DSV41_PF_LATE_CHECKPOINT=1)" if LATE_CKPT else
                "before its send (DSV41_PF_LATE_CHECKPOINT=0)")


def _ordinary(req) -> bool:
    """The request takes the ordinary branch of process_batch_result_disagg_prefill (and only that one)."""
    from sglang.srt.disaggregation.utils import is_aborted

    return (req.inflight_middle_chunks <= 0 and req.discard_output_reason is None and not is_aborted(req)
            and not req.pending_bootstrap and not req.return_logprob and req.grammar is None
            and not getattr(req, "return_sampling_mask", False)
            and str(getattr(req, "bootstrap_host", "")) != "2.2.2.2")


def after_final(req, tok: int) -> bool:
    """prefill_host_cp: the request's final call is done and its room registered; queue its send now if it is on
    SGLang's ordinary path. Returns True when it did (the later process_batch_result pass then skips it)."""
    sched = _SCHED[0]
    if not ON or sched is None or not _ordinary(req):
        STATS["normal"] += 1
        return False
    from sglang.srt.runtime_context import get_disagg

    if get_disagg().disaggregation_decode_allocation_policy == "prefill_complete":
        STATS["normal"] += 1
        return False
    # process_batch_result_disagg_prefill's ordinary branch, step by step (SGLang 43881a7, md5-pinned above)
    req.time_stats.set_prefill_finished_time()
    req.output_ids.append(int(tok))
    late = LATE_CKPT and getattr(sched, "kv_checksum_computer", None) is None
    if not late:
        sched.checkpoint_disagg_prefill(req)
    sched.disagg_prefill_inflight_queue.append(req)
    req.hidden_states_tensor = None
    req.output_dsa_topk_indices = None
    sched.send_kv_chunk(req, last_chunk=True)
    req.time_stats.set_prefill_transfer_queue_entry_time()
    req._dsv41_early_sent = True
    if late:
        req._dsv41_checkpoint_due = True
    STATS["early"] += 1
    return True
