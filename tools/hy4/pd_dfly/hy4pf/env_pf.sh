# the prefill node's env for the TP x CP prefill: sglang_neuron + hy4pf first, then the public NKI library
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../hy4/env.sh"
export PYTHONPATH=$HY4_WORK/sgl-prefill:$HY4_WORK/hy4pf:$HY4_NKILIB:$PYTHONPATH
