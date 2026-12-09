#!/bin/bash
# run_devbox.sh <tag> <script and args> [ENV=VAL ...] (one trn2 node, 64 ranks): run a prefill engine test of this
# directory under torch.distributed.run with the release runtime environment. No switches are needed: the release
# values are the code defaults of sglang_neuron/models/dsv41 (pass ENV=VAL only for a deliberate A/B).
#   run_devbox.sh full16 "tests_cp/dev_full.py --names fr,qa --tail 128 --repeat 1" DEVFULL_WDUMP=fr,qa DEVFULL_WDIR=/tmp/w
# Output: $DEVPF/runs/<tag>.log (ends with EXIT=<rc>), <tag>.env (the environment and the tree hashes at launch).
# Site settings (pd.env or the environment): NEURON_ENV, SGLANG_SRC, HY4PF_SRC as node_env.sh; DEVPF: run directory
# (default /mnt/nvme/dsv41/devpf_clean; its cache/ is this checkout's own compile cache: an empty one compiles every
# program first, ~12 min); DSV41PF_WCACHE: the engine's weight cache (node-local, weight-derived).
# The NeuronCores must be free: the script waits while any process holds /dev/neuron*.
T=${1:?tag}; SCRIPT=${2:?script and args}; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/../pd/node_env.sh prefill || exit 1
P=${DEVPF:-/mnt/nvme/dsv41/devpf_clean}; R=$P/runs; mkdir -p $R $P/tmp $P/cache/{neff,hlo,nki,neff_local}; rm -f $R/$T.done
cd $HERE/..
export BS_TREE=$DSV41_REPO/sglang_neuron/models/dsv41
export DSV41PF_CACHE=$P/cache TORCH_NEURONX_NEFF_CACHE_DIR=$P/cache/neff TORCH_NEURONX_HLO_CACHE_DIR=$P/cache/hlo \
  NKI_COMPILE_CACHE_URL=$P/cache/nki TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR=$P/cache/neff_local NKI_ENABLE_TRACE_CACHE=0 TMPDIR=$P/tmp
export NEURON_RT_IO_RING_CACHE_SIZE=4 NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE=1 DSV41PF_TRACE=1
export NEURON_RT_DBG_ENFORCE_RDH_LOCAL_HANDSHAKE=1 NEURON_RT_DBG_ENFORCE_RDH_GLOBAL_HANDSHAKE=1
# every run gets the runtime exec timeout, so a device stall yields the runtime's report (program / op / ranks)
export NEURON_RT_EXEC_TIMEOUT=120 MASTER_ADDR=127.0.0.1
if [ "${PF_MALLOC:-1}" = 1 ]; then export MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=67108864; fi
for a in "$@"; do export "$a"; done
holders() { for p in $(ls /proc | grep -E "^[0-9]+$"); do ls -l /proc/$p/fd 2>/dev/null | grep -q /dev/neuron && echo $p; done | wc -l; }
while [ "$(holders)" != 0 ]; do sleep 15; done
{ echo "== env at launch ($(date -u +%T))"; env | grep -E "^(DSV41|NEURON_RT|MALLOC|BS_TREE|PYTHONPATH)" | sort
  echo "== tree $BS_TREE dsv41cp $(cd $BS_TREE && find dsv41cp -name '*.py' | sort | xargs cat | md5sum | cut -c1-8) dsv41pf $(cd $BS_TREE && find dsv41pf -name '*.py' | sort | xargs cat | md5sum | cut -c1-8)"; } > $R/$T.env
timeout ${RUN_TIMEOUT:-7200} python -m torch.distributed.run --nproc-per-node 64 --master-port ${MASTER_PORT:-29887} $SCRIPT > $R/$T.log 2>&1; echo "EXIT=$?" >> $R/$T.log
echo DONE > $R/$T.done; tail -1 $R/$T.log
