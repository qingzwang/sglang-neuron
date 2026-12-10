#!/bin/bash
# fetch_nkilib.sh <target dir>: the public NKI kernel library (github.com/aws-neuron/nki-library, Apache-2.0) at the
# commit this branch is validated against. Nothing of it is copied into this repository: the checkout is put on
# PYTHONPATH (NKILIB_SRC = <target dir>/src/nkilib_src in pd.env). Prints NKILIB_OK <path> <commit>.
# Read-only network access to GitHub; a target that already holds the pinned commit is left as it is.
PIN=7c9c5314a94c4e78c706d62c0237f6bfbcd8df3e   # main, 2026-11-30 (adds models/glm53_trn2/giga_kernel)
T=${1:?target directory}
if [ -d "$T/.git" ]; then
  have=$(git -C "$T" rev-parse HEAD 2>/dev/null)
  [ "$have" = "$PIN" ] || { git -C "$T" fetch -q origin && git -C "$T" checkout -q --detach $PIN; } || { echo "NKILIB_FAILED cannot move $T to $PIN"; exit 1; }
else
  git clone -q https://github.com/aws-neuron/nki-library "$T" && git -C "$T" checkout -q --detach $PIN || { echo "NKILIB_FAILED clone"; exit 1; }
fi
[ "$(git -C "$T" rev-parse HEAD)" = "$PIN" ] && [ -z "$(git -C "$T" status --porcelain -- src/nkilib_src)" ] \
  || { echo "NKILIB_FAILED $T is not a clean checkout of $PIN"; exit 1; }
echo "NKILIB_OK $T/src/nkilib_src $PIN"
