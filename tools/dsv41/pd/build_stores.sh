#!/bin/bash
# build_stores.sh [store dir] (decode node): build the decode GK's weight stores from the checkpoint, node-local:
# attn (+ the FP8 attention codes and scales the release reads, attn_fp8), moe, dspark, and the TP-sliced routed-expert
# store of the touched-only experts (moe_ts, read with DSV41_MOE_SPARSE=1, the default; 17-19 min, 544 GB). Weights and
# everything derived from them stay on the node. ~30 min; ~1.1 TB. SKIP_TS=1: without moe_ts (then serve with
# DSV41_MOE_SPARSE=0).
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/node_env.sh decode || exit 1
mkdir -p $TMPDIR
[ -n "${1:-}" ] || pd_require DSV41_STORE || exit 1
S=${1:-$DSV41_STORE}
mkdir -p $S
set -o pipefail
echo "START $(date)"
python -m dsv41gk.store_attn $S/attn --workers 10 || { echo "EXIT=1 attn"; exit 1; }
echo "ATTN_DONE $(date)"
python -m dsv41gk.store_attn_fp8 --store $S || { echo "EXIT=1 attn_fp8"; exit 1; }
echo "ATTN_FP8_DONE $(date)"
python -m dsv41gk.store_moe $S/moe $(seq 0 39) --workers 48 || { echo "EXIT=1 moe"; exit 1; }
echo "MOE_DONE $(date)"
python -m dsv41gk.store_dspark $S/dspark --workers 16 || { echo "EXIT=1 dspark"; exit 1; }
echo "DSPARK_DONE $(date)"
if [ "${SKIP_TS:-0}" != 1 ]; then
  python -m dsv41gk.store_moe_ts $S/moe_ts --workers 20 || { echo "EXIT=1 moe_ts"; exit 1; }
  echo "MOE_TS_DONE $(date)"
fi
du -sh $S/*
echo "EXIT=0"
