#!/bin/bash
# launch_pd_prefill.sh <prefill ip> [decode ip]: the Hy4 TP4 x CP16 prefill as the PD prefill role, pushing each
# request's KV into the GK decode's slots over NIXL LIBFABRIC (EFA) through serve/handoff.py (P3).
#
#   PD prefill node:  bash launch_pd_prefill.sh 172.31.42.175
#   dev precompile:   PD_BACKEND=fake bash launch_pd_prefill.sh 127.0.0.1   (the same programs: fills $C for copying)
#
# Every setting that shapes a compiled program (CTX -> context buckets and the block-table width, TOKENS -> the KV pool
# shape, the chunk sizes, SAMPLER -> the head, the HY4CP_* switches) must be the same on the node that fills the cache
# and the node that reads it. The transfer backend, host and ports do not enter a program.
HOST=${1:?prefill host ip}
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env_pf.sh"; W=$HY4_WORK
export PYTHONPATH=$W/nixl_overlay:$PYTHONPATH; unset NIXL_PLUGIN_DIR
# the EFA transport and the PD timeouts of tools/hy4/pd/pd_hy4.sh
export SGLANG_DISAGGREGATION_NIXL_BACKEND=LIBFABRIC NEURON_RT_VISIBLE_CORES=0-63
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=${PD_WAIT_TIMEOUT:-3600} SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=${PD_WAIT_TIMEOUT:-3600}
export UNSAFE_FP8FNCAST=1
# the runtime: serve.runtime on the TP x CP layout, its own weights and KV pool
export SGLANG_NEURON_EXTERNAL_RUNTIME_PREFILL=serve.runtime:Hy4CPPrefillRuntime SGLANG_NEURON_SKIP_GRAPH_WEIGHTS=prefill
CTX=${CTX:-262144}
# context buckets: one, CTX itself (256K), x chunks 4K and 16K = 2 program sets; the live-piece gathers
# (HY4CP_LIVE_GATHER=1) make the big bucket cost what the live context costs (2026-11-25: 16K chunk at prior 0 in the
# 256K bucket, groups 59-62 ms vs 64-68 without, = the 16K bucket's)
export HY4CP_CTX_BUCKETS=${HY4CP_CTX_BUCKETS:-262144} HY4CP_CHUNKS=${HY4CP_CHUNKS:-4096} \
  HY4CP_LIVE_GATHER=${HY4CP_LIVE_GATHER:-1} HY4CP_MAP=${HY4CP_MAP:-nki_tp} HY4CP_LINEAR=${HY4CP_LINEAR:-xla} \
  HY4CP_TIMING=${HY4CP_TIMING:-0}
# the indexer computes only the query tiles / row blocks that hold a computed row, and each TP rank only the tile of
# its own rows (byte-identical results; =0 restores the full scan)
export HY4CP_IDX_LIVE_TILES=${HY4CP_IDX_LIVE_TILES:-1} HY4CP_IDX_LIVE_ROWS=${HY4CP_IDX_LIVE_ROWS:-1}
export NEURON_RT_EXEC_TIMEOUT=600 NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE=1 NEURON_RT_IO_RING_CACHE_SIZE=4
export NEURON_RT_DBG_ENFORCE_RDH_LOCAL_HANDSHAKE=1 NEURON_RT_DBG_ENFORCE_RDH_GLOBAL_HANDSHAKE=1
# the device sampler (the prefill samples each request's first token): AgentX's top-k / top-p, else greedy
export SGLANG_NEURON_SAMPLER=${SAMPLER:-$([ -n "$AGENTX" ] && echo topk_topp || echo greedy)}
# the compile cache: its entries are keyed by program content (HLO hash), so one directory holds every setting's
# programs (e.g. greedy and AgentX's top-k / top-p heads) and a copy from the dev node is read as is
# HBM at CTX 262144: 1.57M tokens with 4 program sets peaked at 25.13 GB a rank (stable); prefix retention past the
# device pool comes from HiCache's host tier (HICACHE, below)
TOKENS=${TOKENS:-1572864}
C=${PD_CACHE:-$W/hy4pf/cache_pd}
export TORCH_NEURONX_NEFF_CACHE_DIR=$C/neff TORCH_NEURONX_HLO_CACHE_DIR=$C/hlo NKI_COMPILE_CACHE_URL=$C/nki
for d in neff hlo nki; do mkdir -p $C/$d; python -m sglang_neuron.backend.compile_cache stamp $C/$d >/dev/null 2>&1; done
echo "cache $C (ctx $CTX, pool $TOKENS tokens, buckets $HY4CP_CTX_BUCKETS, chunks $HY4CP_CHUNKS, sampler $SGLANG_NEURON_SAMPLER)"
ARGS=(--model-path /mnt/nvme/models/Hy4-FP8-text --tp-size 64 --ep-size 64 --page-size 512 --context-length $CTX
  --chunked-prefill-size 16384 --max-running-requests ${RUNNING:-4} --max-total-tokens $TOKENS --watchdog-timeout 3600
  --disaggregation-mode prefill --disaggregation-transfer-backend ${PD_BACKEND:-nixl} --disaggregation-bootstrap-port 8998)
[ -n "$AGENTX" ] && ARGS+=(--served-model-name tencent/Hy4-FP8 --enable-metrics --enable-cache-report)
# HICACHE=1: HiCache's host tier (models/hy4/kv.py Hy4HostPool over this runtime's pool view): pages evicted from the
# device stay in host DRAM (write-through) and reload on a prefix hit; host size = HICACHE_RATIO x the device pool
HICACHE=${HICACHE:-1}
[ "$HICACHE" = 1 ] && ARGS+=(--enable-hierarchical-cache --hicache-ratio ${HICACHE_RATIO:-4} --hicache-write-policy write_through) \
  && export SGLANG_NEURON_HY4_HICACHE=1
exec python -m sglang.launch_server "${ARGS[@]}" --host $HOST --port ${PORT:-30000}
