#!/bin/bash
# run_onecore.sh <tag> <script and args> (one trn2 node, one NeuronCore): run a one-core kernel test of this directory
# (agg_fp8_kernels.py, agg_conv_win.py, moe_sparse_unit.py ...) with node_env.sh's environment and a THROWAWAY compile
# cache ($DEVPF/onecore_cache/<tag>, emptied first: the test compiles its own programs). Output $DEVPF/runs/<tag>.log
# (ends with EXIT=<rc>). CORE: the NeuronCore (default 0); it must be free (no server running on the node).
T=${1:?tag}; SCRIPT=${2:?script and args}
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/../pd/node_env.sh prefill && pd_require DEVPF || exit 1
R=$DEVPF/runs; C=$DEVPF/onecore_cache/$T; mkdir -p $R; rm -rf $C; mkdir -p $C/neff $C/hlo $C/nki $DEVPF/tmp
for d in neff hlo; do python -m sglang_neuron.backend.compile_cache stamp $C/$d > /dev/null || exit 1; done
export NEURON_RT_VISIBLE_CORES=${CORE:-0} TORCH_NEURONX_NEFF_CACHE_DIR=$C/neff TORCH_NEURONX_HLO_CACHE_DIR=$C/hlo \
  NKI_COMPILE_CACHE_URL=$C/nki UNSAFE_FP8FNCAST=1 TMPDIR=$DEVPF/tmp
unset NEURON_CC_FLAGS
cd $HERE/..
timeout ${RUN_TIMEOUT:-3600} python $SCRIPT > $R/$T.log 2>&1; echo "EXIT=$?" >> $R/$T.log
grep -aE "TEST|EXIT=" $R/$T.log | tail -12
