# env.sh: the node environment every launch script sources (Neuron DLAMI with SDK 2.34).
# The work root is where install_node.sh laid the code out: this file's parent directory's parent (HY4_WORK overrides).
export HY4_WORK=${HY4_WORK:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)}
# the AMI's Neuron venv (neuronx-cc 2.29, nki 0.8, torch-neuronx 2.14.3.1); $HY4_WORK/venv adds it through a .pth
export NEURON_VENV=${NEURON_VENV:-/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1}
export SGLANG_PLATFORM=neuron
export PYTHONPATH=$HY4_WORK/sglang/python
export PATH=$HY4_WORK/venv/bin:$NEURON_VENV/bin:/opt/aws/neuron/bin:$PATH
# the NKI kernel library: the public aws-neuron/nki-library at the pinned commit + third_party/nkilib_hy4.patch
# (install_node.sh runs third_party/fetch_nkilib.sh); both roles import nkilib from here, ahead of any installed one
export HY4_NKILIB=${HY4_NKILIB:-$HY4_WORK/nki-library/src/nkilib_src}
C=$HY4_WORK/hy4/cache
export TORCH_NEURONX_NEFF_CACHE_DIR=$C/neff TORCH_NEURONX_HLO_CACHE_DIR=$C/hlo NKI_COMPILE_CACHE_URL=$C/nki
