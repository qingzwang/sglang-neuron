#!/bin/bash
# build_stores.sh [all|gk|dfly|check]: the decode node's per-rank weight stores, built from /mnt/nvme/models/Hy4-FP8-text
# (run as root on the DECODE node after install_node.sh decode; no NeuronCores needed, CPU + disk only).
#   gk   : store78    = the one-node GK store, block FP8 (hy4-1node-cp4-blockfp8, 64 ranks, 78 layers + head, ~1.1 TB)
#          store78row = store78 with the routed / shared experts requantized to row FP8 (hy4-1node-cp4-rowfp8; 725 GB of
#                       new expert files, every other file a symlink into store78 - keep store78 in place)
#   dfly : dfly/store_dfly = the DFly drafter store (5 draft layers, ~52 GB), built by dfly/build_dfly_store.py
#   check: compare the stamps with the ones the measured runs used (docs/store78*_store_config.json)
# W (the work root) defaults to the root this script's install went to, /mnt/nvme/work.
set -euo pipefail
W=${W:-/mnt/nvme/work}; G=$W/hy4gk; REPO=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
M=${MODEL:-/mnt/nvme/models/Hy4-FP8}-text
source $W/hy4/env.sh
export PYTHONPATH=$G/src:$HY4_NKILIB:$W/sglang-neuron-hy4:$PYTHONPATH
check() {
  for s in store78 store78row; do
    python3 - "$G/$s/store_config.json" "$REPO/docs/${s}_store_config.json" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:])
keys = sorted((set(a) | set(b)) - {"checkpoint"})
bad = [k for k in keys if a.get(k) != b.get(k)]
print(sys.argv[1], "matches the measured stamp" if not bad else f"DIFFERS in {bad}")
PY
  done
}
case ${1:-all} in
  gk|all)
    [ -f $G/store78/store_config.json ] || python3 -m hy4store.build_hy4_store --checkpoint $M --out $G/store78 --workers ${WORKERS:-16}
    [ -f $G/store78row/store_config.json ] || python3 $G/gkt/to_rowfp8.py $G/store78 $G/store78row
    check ;;&
  dfly|all)
    [ -f $G/dfly/store_dfly/store_config.json ] || (cd $G/dfly && python3 build_dfly_store.py --checkpoint $M --out $G/dfly/store_dfly) ;;
  check) check ;;
esac
