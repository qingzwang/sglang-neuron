#!/bin/bash
# build_token_map.sh (prefill node, once): the Engram compressed-token map, derived from the tokenizer (not from the
# weights), written to $DSV41CP_ENGRAM_TOKEN_MAP (default as serve_pd.sh: /mnt/nvme/dsv41/prefill/engram/
# engram_token_map.npy). ~1 min. Expected: 129280 entries, compressed vocabulary 99092.
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/node_env.sh prefill
mkdir -p $TMPDIR
export DSV41CP_ENGRAM_TOKEN_MAP=${DSV41CP_ENGRAM_TOKEN_MAP:-/mnt/nvme/dsv41/prefill/engram/engram_token_map.npy}
mkdir -p $(dirname $DSV41CP_ENGRAM_TOKEN_MAP)
python $HERE/../tests_cp/build_token_map.py && md5sum $DSV41CP_ENGRAM_TOKEN_MAP
