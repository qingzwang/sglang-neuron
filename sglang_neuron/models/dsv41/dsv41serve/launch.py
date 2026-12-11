"""DeepSeek-V4.1-Flash's launch rules (catalog.ModelSpec.launch_hooks of "DeepseekV41ForCausalLM"). Imports stay inside
the functions: the launching process reads this module first.

The checkpoint is served as-is ($MODEL_DIR): SGLang's DeepseekV41Config normalizes its
architecture to DeepseekV4ForCausalLM (configs/deepseek_v41.py) and would take its DeepSeek-V4 path (DSA attention,
hybrid SWA window pools, the vision tower). On Neuron the model package owns all of it:
- text only: the checkpoint carries a 32-layer vision tower the GK / prefill engines do not serve; a launch that names
  no --enable-multimodal is served text-only, one that asks for it is refused;
- one pool: the package's configure_kv_cache builds the pool (decode role: SGLang's token accounting only, the KV in
  the GK's slot caches; prefill role: the dsv41cp engine's per-CP-index stores as the pool's pages), so SGLang's
  hybrid SWA window pool is off (--disable-hybrid-swa-memory) and no SGLang attention backend runs a step
  (DeepseekV4ForCausalLM.runs_no_sglang_attention);
- speculative decoding is DSPARK (the GK's in-kernel drafter), --speculative-dspark-block-size 5.
"""

import os


def prepare_process() -> None:
    """Nothing to register: the pinned SGLang knows the deepseek_v41 config type."""


def kv_page_size(server_args) -> int:
    from sglang_neuron.platform import PAGE_SIZE

    return PAGE_SIZE


def apply_defaults(server_args) -> None:
    if hasattr(server_args, "enable_multimodal") and getattr(server_args, "enable_multimodal", None) is None:
        server_args.enable_multimodal = False
    if hasattr(server_args, "disable_hybrid_swa_memory"):
        server_args.disable_hybrid_swa_memory = True


def launch_problems(server_args, checkpoint_config, environ=os.environ) -> list:
    problems = []
    if getattr(server_args, "enable_multimodal", None):
        problems.append("--enable-multimodal: the DeepSeek-V4.1 Neuron engines serve the text decoder only (no vision "
                        "tower)")
    algo = getattr(server_args, "speculative_algorithm", None)
    if algo and str(algo).upper() != "DSPARK":
        problems.append(f"--speculative-algorithm {algo}: the GK's drafter is DSPARK")
    if int(getattr(server_args, "tp_size", 64) or 64) != 64:
        problems.append(f"--tp-size {server_args.tp_size}: the engines run on 64 ranks (--tp-size 64)")
    return problems


def launch_settings(server_args) -> tuple:
    return ()


def rank_runtime_env(role) -> dict:
    """The Neuron runtime settings a rank of ``role`` starts with over the platform's role defaults
    (model_executor.runtime_init.runtime_defaults), unless the launch environment sets them.

    Prefill: the platform gives its disaggregated roles four settings that deviate from the Neuron runtime's own
    defaults - no per-execution barrier, no notification on vector DGE transfers, a doubled intra-RDH channel buffer,
    32 instead of 8 in-flight executions a core - which its own graphs were validated with. The dsv41cp engine runs
    its own programs; every one-node gate of it has always run with the runtime's defaults for the four. So the
    prefill ranks take the runtime's defaults: DSV41_PF_PLATFORM_RT=1 keeps the platform's values instead.
    The in-flight limit is enforced by torch-neuronx itself (OperationExecutionEngine: an execution above the limit
    stays in its stream queue and is submitted at the next completion; the launch call returns at once), in 2.14.3.0
    and 2.14.3.1 alike, so a final's burst of 14-26 launches neither blocks nor fails with 8.
    Decode: the platform's settings, unchanged."""
    if role != "prefill" or os.environ.get("DSV41_PF_PLATFORM_RT", "0") == "1":
        return {}
    return {
        "NEURON_RT_DISABLE_EXECUTION_BARRIER": "0",  # runtime default: the per-execution barrier on
        "NEURON_RT_DBG_VECTOR_DGE_SKIP_NOTIF": "0",  # runtime default
        "NEURON_RT_DBG_INTRA_RDH_CHANNEL_BUFFER_SIZE": str(40 * 2**20),  # runtime default (the platform: 80 MiB)
        "NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS": "8",  # runtime / torch-neuronx default (the platform: 32)
    }
