#!/bin/bash
# pd_gk.sh <prefill|decode|balancer> <prefill ip> <decode ip>: Hy4-FP8 1P1D with the decode giga kernel on the decode
# role. The flags of sglang-neuron's tools/hy4/pd/pd_hy4.sh over the tree T (install_node.sh's sglang-neuron-hy4, first
# on PYTHONPATH), no DFly; the decode runs Hy4GKDecodeRuntime (hy4gk_serve) over the one-node
# store GK_STORE and remaps the prefill's FP8 rows (x8) at admission. Both roles: CTX, TOKENS, page 1024.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../hy4/env.sh"; W=$HY4_WORK
T=${GK_TREE:-$W/hy4gk/sgl-neuron-3acb838}
export PYTHONPATH=$T:$W/nixl_overlay:$PYTHONPATH; unset NIXL_PLUGIN_DIR
export SGLANG_DISAGGREGATION_NIXL_BACKEND=LIBFABRIC NEURON_RT_VISIBLE_CORES=0-63
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=${PD_WAIT_TIMEOUT:-3600} SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=${PD_WAIT_TIMEOUT:-3600}
export HY4_NKI_MOE_SUB=1 HY4_HC_CHAIN=1 HY4_NKI_ATTN_IN=1 HY4_MOE_TP=16 HY4_NKI_ATTN_CORE=1 HY4_NKI_LAYER=1 \
  HY4_QKV_SH=1 HY4_NKI_INDEX_DECODE=1 HY4_IDXQ_SH=1 HY4_NKI_SPARSE_DECODE=1 HY4_MERGE_BF16=1 \
  HY4_KV_FP8=1 HY4_TOPK_SELECT=1 ${HY4_EXTRA:-}
C=$W/hy4gk/cache_pdgk_$1_$(cat $T/sglang_neuron/models/hy4/kernels/*.py | md5sum | cut -c1-8)
export TORCH_NEURONX_NEFF_CACHE_DIR=$C/neff TORCH_NEURONX_HLO_CACHE_DIR=$C/hlo NKI_COMPILE_CACHE_URL=$C/nki
M=/mnt/nvme/models/Hy4-FP8-text
COMMON=(--model-path $M --tp-size 64 --ep-size 64 --page-size ${PAGE:-1024} --context-length ${CTX:-131072}
  --chunked-prefill-size ${CHUNK:-1024} --max-running-requests ${RUNNING:-16} --max-total-tokens ${TOKENS:-2097152}
  --watchdog-timeout 3600 --disaggregation-transfer-backend ${PD_BACKEND:-nixl} --disaggregation-bootstrap-port 8998)
[ "${PD_BACKEND:-nixl}" = mooncake ] && export LD_LIBRARY_PATH=/opt/aws/neuron/lib:/opt/amazon/efa/lib:${LD_LIBRARY_PATH:-}
[ -n "$AGENTX" ] && COMMON+=(--served-model-name tencent/Hy4-FP8 --enable-metrics --enable-cache-report)
export SGLANG_NEURON_SAMPLER=${SAMPLER:-$([ -n "$AGENTX" ] && echo topk_topp || echo greedy)}
case $1 in
  prefill) exec python -m sglang.launch_server "${COMMON[@]}" --disaggregation-mode prefill --host $2 --port 30000 ;;
  decode)
    export PYTHONPATH=$W/hy4gk/serve:$W/hy4gk/src:$HY4_NKILIB:$PYTHONPATH
    export SGLANG_NEURON_EXTERNAL_RUNTIME_DECODE=hy4gk_serve.runtime:Hy4GKDecodeRuntime SGLANG_NEURON_SKIP_GRAPH_WEIGHTS=decode
    export HY4_GK_STORE=${GK_STORE:-$W/hy4gk/store78row}
    # the runtime's cached DMA rings a program's IO sets (6 MB each a set's queue) come out of the HBM the GK weights
    # and caches leave (1.75 GB at CTX 262144): a 256K server died in "Failed to build dynamic ring" at the 32 default
    export NEURON_RT_IO_RING_CACHE_SIZE=${IO_RING:-4}
    # ADMIT=push: the P3 receive side (the Hy4 TP4 x CP16 prefill pushes into the slot caches; launch with PAGE=512)
    EXTRA_DECODE=()
    if [ "${ADMIT:-remap}" = push ]; then
      export HY4_GK_ADMIT=push
      EXTRA_DECODE=(--disaggregation-decode-extra-slots 0)
    fi
    exec python -m sglang.launch_server "${COMMON[@]}" --cuda-graph-bs-decode ${DECODE_BS:-1 4 16} \
      --disable-overlap-schedule "${EXTRA_DECODE[@]}" --disaggregation-mode decode --host $3 --port 30001 ;;
  balancer) exec python -m sglang_neuron.disaggregation.balancer --prefill http://$2:30000 --decode http://$3:30001 \
      --host ${BALANCER_HOST:-127.0.0.1} --port 8000 ${BALANCER_TRACE:+--trace-file $BALANCER_TRACE} ;;
esac
