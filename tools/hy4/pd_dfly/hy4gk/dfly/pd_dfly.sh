#!/bin/bash
# pd_dfly.sh decode <prefill ip> <decode ip>: the PD decode role of serve/pd_gk.sh with DFly speculative decoding in the
# GK (hy4gk_dfly.runtime.Hy4GKDFlyRuntime under the stock DFLASH worker). Same env / tree / flags as pd_gk.sh decode;
# the prefill role stays serve/pd_gk.sh prefill (no speculative flags there). Defaults: CTX 262144, TOKENS 1500000,
# DECODE_BS "16" (one row bucket, 112 = 16 x 7 rows: the GK step costs the same at any batch), IO_RING 4, ADMIT remap
# (push: PAGE=512, P3 prefill; AgentX uses push). Compile cache: DFLY_CACHE (dfly/cache_pddfly_decode).
# Extra env: DFLY_STORE (drafter store), HY4_DFLY_CHAIN_V2 (0).
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../hy4/env.sh"; W=$HY4_WORK
# NKI leaves a temp directory per compile: keep them off the root disk (217 GB of them once filled /)
export TMPDIR=${TMPDIR:-$W/tmp_nki}; mkdir -p $TMPDIR
T=${GK_TREE:-$W/hy4gk/sgl-neuron-3acb838}
export PYTHONPATH=$T:$W/nixl_overlay:$PYTHONPATH; unset NIXL_PLUGIN_DIR
export SGLANG_DISAGGREGATION_NIXL_BACKEND=LIBFABRIC NEURON_RT_VISIBLE_CORES=0-63
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=${PD_WAIT_TIMEOUT:-3600} SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=${PD_WAIT_TIMEOUT:-3600}
export HY4_NKI_MOE_SUB=1 HY4_HC_CHAIN=1 HY4_NKI_ATTN_IN=1 HY4_MOE_TP=16 HY4_NKI_ATTN_CORE=1 HY4_NKI_LAYER=1 \
  HY4_QKV_SH=1 HY4_NKI_INDEX_DECODE=1 HY4_IDXQ_SH=1 HY4_NKI_SPARSE_DECODE=1 HY4_MERGE_BF16=1 \
  HY4_KV_FP8=1 HY4_TOPK_SELECT=1 ${HY4_EXTRA:-}
# the compile cache (filled by the first start)
C=${DFLY_CACHE:-$W/hy4gk/dfly/cache_pddfly_decode}
export TORCH_NEURONX_NEFF_CACHE_DIR=$C/neff TORCH_NEURONX_HLO_CACHE_DIR=$C/hlo NKI_COMPILE_CACHE_URL=$C/nki
# sglang-neuron refuses a cache stamped by another revision of its own kernel files; the GK's programs are keyed by
# their content (HLO hash, NKI kernel source), so the directory is re-stamped as launch_pd_prefill.sh does
for d in neff hlo nki; do mkdir -p $C/$d; python -m sglang_neuron.backend.compile_cache stamp $C/$d >/dev/null 2>&1; done
# the NKI trace cache keys on the kernel function, not on the modules it imports at trace time (hy4_dfly.py)
export NKI_ENABLE_TRACE_CACHE=0
M=/mnt/nvme/models/Hy4-FP8-text
COMMON=(--model-path $M --tp-size 64 --ep-size 64 --page-size ${PAGE:-1024} --context-length ${CTX:-262144}
  --chunked-prefill-size ${CHUNK:-1024} --max-running-requests ${RUNNING:-16} --max-total-tokens ${TOKENS:-1500000}
  --watchdog-timeout 3600 --disaggregation-transfer-backend ${PD_BACKEND:-nixl} --disaggregation-bootstrap-port 8998)
[ "${PD_BACKEND:-nixl}" = mooncake ] && export LD_LIBRARY_PATH=/opt/aws/neuron/lib:/opt/amazon/efa/lib:${LD_LIBRARY_PATH:-}
[ -n "$AGENTX" ] && COMMON+=(--served-model-name tencent/Hy4-FP8 --enable-metrics --enable-cache-report)
export SGLANG_NEURON_SAMPLER=${SAMPLER:-$([ -n "$AGENTX" ] && echo topk_topp || echo greedy)}
case $1 in
  decode)
    export PYTHONPATH=$W/hy4gk/dfly:$W/hy4gk/serve:$W/hy4gk/src:$HY4_NKILIB:$PYTHONPATH
    export SGLANG_NEURON_EXTERNAL_RUNTIME_DECODE=hy4gk_dfly.runtime:Hy4GKDFlyRuntime SGLANG_NEURON_SKIP_GRAPH_WEIGHTS=decode
    export HY4_GK_STORE=${GK_STORE:-$W/hy4gk/store78row}
    export HY4_DFLY_STORE=${DFLY_STORE:-$W/hy4gk/dfly/store_dfly}
    export NEURON_RT_IO_RING_CACHE_SIZE=${IO_RING:-4}
    EXTRA_DECODE=()
    if [ "${ADMIT:-remap}" = push ]; then
      export HY4_GK_ADMIT=push
      EXTRA_DECODE=(--disaggregation-decode-extra-slots 0)
    fi
    exec python -m sglang.launch_server "${COMMON[@]}" --cuda-graph-bs-decode ${DECODE_BS:-16} \
      --speculative-algorithm DFLASH --speculative-draft-model-path $M --speculative-num-draft-tokens 7 \
      --disable-overlap-schedule "${EXTRA_DECODE[@]}" --disaggregation-mode decode --host $3 --port 30001 ;;
  *) echo "pd_dfly.sh decode <prefill ip> <decode ip> (the prefill / balancer: serve/pd_gk.sh)"; exit 2 ;;
esac
