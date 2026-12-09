# node_env.sh (sourced on a node): the environment of one PD role of DeepSeek-V4.1-Flash, from this checkout.
#   source tools/dsv41/pd/node_env.sh <prefill|decode>
# Reads pd.env (DSV41_PD_ENV or this directory) for the site's paths; the defaults are the release nodes' layout.
# DSV41_EXTRA_PYTHONPATH: appended (e.g. an import-only overlay a machine lacks in its venv).
# The model packages (dsv41gk, dsv41cp, dsv41pf, dsv41serve) are top-level packages under sglang_neuron/models/dsv41:
# that directory goes first on PYTHONPATH. The prefill gets the venv's nkilib, the decode the patched kaena tree's.
_role=${1:?prefill or decode}
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "${DSV41_PD_ENV:-$_here/pd.env}" ] && source "${DSV41_PD_ENV:-$_here/pd.env}"
export DSV41_REPO=${DSV41_REPO:-$(cd "$_here/../../.." && pwd)}
DSV41_MODELS=$DSV41_REPO/sglang_neuron/models/dsv41
source ${NEURON_ENV:-/mnt/nvme/work/hy4/env.sh}
export HOME=${HOME:-/root}
SGLANG_SRC=${SGLANG_SRC:-/mnt/nvme/work/sglang/python}
export PF_ROOT=${PF_ROOT:-/mnt/nvme/dsv41/pd} DEC_ROOT=${DEC_ROOT:-/mnt/nvme/dsv41}
if [ "$_role" = prefill ]; then
  export PYTHONPATH=$DSV41_MODELS:$DSV41_REPO:${HY4PF_SRC:-/mnt/nvme/work/hy4pf}:$SGLANG_SRC${DSV41_EXTRA_PYTHONPATH:+:$DSV41_EXTRA_PYTHONPATH}
  export TMPDIR=$PF_ROOT/tmp
else
  _k=${KAENA:-/mnt/nvme/work/hy4gk_clean/kaena}
  export PYTHONPATH=$DSV41_MODELS:${HY4GK_SRC:-/mnt/nvme/dsv41/env/hy4gk_src}:$DSV41_REPO:$_k/src/nkilib_src:$_k:$SGLANG_SRC${DSV41_EXTRA_PYTHONPATH:+:$DSV41_EXTRA_PYTHONPATH}
  # dsv41gk.loaders puts DSV41_SRC first on sys.path: it must be this checkout, not an older deployment's src/
  export DSV41_SRC=$DSV41_MODELS
  export TMPDIR=$DEC_ROOT/tmp
fi
export NKI_ENABLE_TRACE_CACHE=0 NEURON_RT_IO_RING_CACHE_SIZE=4
