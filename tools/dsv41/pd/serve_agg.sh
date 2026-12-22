#!/bin/bash
# serve_agg.sh (on one node): the AGGREGATED one-node DeepSeek-V4.1-Flash server - prefill and decode on the same 64
# ranks of one trn2.48xlarge, one SGLang server without --disaggregation-mode (tools/dsv41/README.md, "Aggregated
# one-node deployment"; dsv41serve/agg.py). The model package's switch DSV41_AGG=1 builds both engines in each rank's
# model host: the decode GK (dense experts, DSV41_MOE_SPARSE=0) and the dsv41cp prefill engine on the GK's experts /
# Engram shards / FP8 attention projections / router / kv_stage; SGLang's scheduler interleaves EXTEND (prefill engine,
# local hand-off, GK admission) and DECODE (GK) forwards. serve_pd.sh and the PD roles are untouched by this script.
#
# Started alone it serves the measured configuration (README, aggregated results): 1M context, a 3,145,728-token pool,
# DSV41_AGG_SHARE at its code default (moe,engram,cbuf,attn,router,sh8,fr8,eg8), no batched finals, SGLang's
# prefill-decode interval (0), Engram tables on the device, dense decode experts, the PD decode role's runtime settings.
# Site paths: pd.env (node_env.sh prefill: MODEL_DIR, DSV41_STORE, DSV41CP_ENGRAM_TOKEN_MAP, DSV41PF_WCACHE, PF_ROOT =
# this server's run directory). Per-run settings (env, or start_node.sh agg <name> K=V ...):
#   DSV41_SYNTHETIC_AL (0)    golden-AL synthetic acceptance, benchmark only (AgentX: 3.51); 0 = real acceptance
#   AGG_TOKENS (3145728)      SGLang's pool = the prefill stores, 0.355 GiB a core a 1M tokens. It must hold the
#                             prompts of all running requests (their pages stay locked while they decode); above it
#                             SGLang queues new requests (3M held the running prompts ~98 % of an AgentX c16 hour).
#                             Each further 1M tokens takes 0.355 GiB of the ~0.9 GiB margin at 1M context
#   DSV41_CTX (1048576)       positions a GK slot holds = the prefill's single context bucket (DSV41CP_MAXP), a
#                             multiple of 16384; a smaller context frees ~1.2 GiB a core a 256K positions
#   PD_INTERVAL (unset)       SGLang --prefill-decode-interval N (decode rounds after a prefill batch); unset = SGLang's
#                             0, the measured value (4 / 12 moved TTFT +0.11 / +0.36 s at c16, interactivity within
#                             the run-to-run spread)
#   HICACHE (1) / HICACHE_RATIO (8)  the HiCache host tier over the stores (write-through)
#   AGG_RT (decode)           the ranks' Neuron runtime settings: decode = the PD decode role's (barrier off, 63 in
#                             flight, vector DGE notifications skipped; measured), prefill = the runtime defaults the
#                             PD prefill runs with (fallback, not measured in this mode)
#   AGG_CACHE ($PF_ROOT/agg_cache)  this checkout's compile cache (both engines' programs; a first start compiles
#                             every program, ~17 min to READY, later starts ~10 min)
#   SAMPLER (topk_topp), AUTO_TRUNCATE (0), MEM_FRACTION (0.6), PF_POLICY (shortest-prefill-first), PORT (30000), EXTRA
# Fixed here (not switches): DSV41_AGG=1, DSV41_MOE_SPARSE=0 (the prefill shares the dense EP64 experts),
# DSV41CP_BATCH_FINALS=0 (the batched-final programs need ~0.5 GiB a core that 1M does not have).
HERE=$(cd "$(dirname "$0")" && pwd)
if [ "${DSV41_CSTATE_OFF:-1}" = 1 ]; then
  n=0
  for d in /sys/devices/system/cpu/cpu[0-9]*/cpuidle/state[0-9]*; do
    case "$(cat $d/name 2>/dev/null)" in C1E|C6|C6*|C7*|C8*|C10*) echo 1 > $d/disable 2>/dev/null && n=$((n + 1)) ;; esac
  done
  echo "serve_agg: deep C-states (C1E/C6+) disabled on $n cpu states"
fi
source $HERE/node_env.sh prefill && pd_require MODEL_DIR DSV41_STORE DSV41CP_ENGRAM_TOKEN_MAP DSV41PF_WCACHE PF_ROOT || exit 1
export DSV41_SRC=$DSV41_REPO/sglang_neuron/models/dsv41  # dsv41gk.loaders: this checkout first
R=$PF_ROOT
mkdir -p $TMPDIR $R/logs
export DSV41_CTX=${DSV41_CTX:-1048576}
CTX=$DSV41_CTX
[ $((CTX % 16384)) = 0 ] || { echo "serve_agg: DSV41_CTX=$CTX is not a multiple of 16384" >&2; exit 1; }
TOKENS=${AGG_TOKENS:-3145728}
PAGE=512
export DSV41_AGG=1 DSV41_MOE_SPARSE=0 DSV41CP_MAXP=$CTX DSV41CP_DEFER_WARM=0 DSV41CP_BATCH_FINALS=0
export SGLANG_NEURON_SAMPLER=${SAMPLER:-topk_topp} NEURON_RT_VISIBLE_CORES=0-63 NEURON_RT_IO_RING_CACHE_SIZE=4
# one compile cache for both engines (the NKI cache path is baked into every program: reused only under this path)
C=${AGG_CACHE:-$R/agg_cache}
for d in neff hlo nki neff_local; do mkdir -p $C/$d; done
rm -f $C/neff/KERNEL_SOURCES $C/hlo/KERNEL_SOURCES
for d in neff hlo; do python -m sglang_neuron.backend.compile_cache stamp $C/$d > /dev/null || exit 1; done
export TORCH_NEURONX_NEFF_CACHE_DIR=$C/neff TORCH_NEURONX_HLO_CACHE_DIR=$C/hlo NKI_COMPILE_CACHE_URL=$C/nki \
  TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR=$C/neff_local DSV41PF_CACHE=$C DSV41_CACHE=$C
unset NEURON_CC_FLAGS  # the plugin refuses it in the launch environment; each engine holds its own flags
# prefill engine environment (serve_pd.sh prefill)
export NKI_ENABLE_TRACE_CACHE=0 UNSAFE_FP8FNCAST=1 NEURON_RT_EXEC_TIMEOUT=${NEURON_RT_EXEC_TIMEOUT:-120} \
  NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE=1
export DSV41PF_SYNC_PROGRAMS=${DSV41PF_SYNC_PROGRAMS:-0} DSV41PF_TRACE=${DSV41PF_TRACE:-1}
export DSV41CP_ENGRAM_TOKEN_MAP DSV41PF_WCACHE
export DSV41_PF_HANG_CAPTURE=${DSV41_PF_HANG_CAPTURE-$HERE/pd_hang_capture.sh} DSV41_PF_HANG_DIR=${DSV41_PF_HANG_DIR:-$R/logs}
export DSV41_PF_REPLAY_DIR=${DSV41_PF_REPLAY_DIR:-$R/logs/replay}
if [ "${PF_MALLOC:-1}" = 1 ]; then export MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=67108864; fi
# decode GK environment (serve_pd.sh decode)
export DSV41_SYNTHETIC_AL=${DSV41_SYNTHETIC_AL:-0} TORCH_NEURONX_ENABLE_STREAMS=${TORCH_NEURONX_ENABLE_STREAMS:-1}
# runtime settings of the ranks (a launch's own values win over the platform's role defaults)
case ${AGG_RT:-decode} in
  decode) export NEURON_RT_DISABLE_EXECUTION_BARRIER=1 NEURON_RT_DBG_VECTOR_DGE_SKIP_NOTIF=1 \
            NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=63 NEURON_RT_DBG_INTRA_RDH_CHANNEL_BUFFER_SIZE=83886080 \
            NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION=0;;
  prefill) export NEURON_RT_DISABLE_EXECUTION_BARRIER=0 NEURON_RT_DBG_VECTOR_DGE_SKIP_NOTIF=0 \
            NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=8 NEURON_RT_DBG_INTRA_RDH_CHANNEL_BUFFER_SIZE=41943040;;
  *) echo "serve_agg: AGG_RT=$AGG_RT: decode or prefill" >&2; exit 1;;
esac
export PYTHONPATH=$PYTHONPATH:${RECIPE_PKG:-$R/env/recipe_pkg}
CT=${CHAT_TEMPLATE:-$R/hf/chat_template.jinja}
cd $R
echo "serve_agg: ctx $CTX tokens $TOKENS share ${DSV41_AGG_SHARE:-default} runtime ${AGG_RT:-decode} cache $C interval ${PD_INTERVAL:-default} synthetic AL $DSV41_SYNTHETIC_AL"
exec python -m sglang.launch_server --model-path $MODEL_DIR --chat-template $CT \
  --speculative-draft-model-path $MODEL_DIR --tp-size 64 --ep-size 64 --page-size $PAGE --context-length $((CTX - 512)) \
  --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --disable-overlap-schedule \
  --watchdog-timeout 3600 --enable-metrics --enable-cache-report $( [ "${AUTO_TRUNCATE:-0}" = 1 ] && echo --allow-auto-truncate ) \
  --served-model-name ${SERVED_NAME:-deepseek-ai/DeepSeek-V4.1-Flash} \
  --chunked-prefill-size 16384 --max-prefill-tokens 16384 --schedule-policy ${PF_POLICY:-shortest-prefill-first} \
  --max-running-requests 16 --max-total-tokens $TOKENS --mem-fraction-static ${MEM_FRACTION:-0.6} \
  $( [ "${HICACHE:-1}" = 1 ] && echo --enable-hierarchical-cache --hicache-ratio ${HICACHE_RATIO:-8} --hicache-write-policy write_through ) \
  $( [ -n "${PD_INTERVAL:-}" ] && echo --prefill-decode-interval $PD_INTERVAL ) \
  --host 0.0.0.0 --port ${PORT:-30000} ${EXTRA:-}
