#!/bin/bash
# fetch_nkilib.sh <target dir>: the public NKI kernel library (github.com/aws-neuron/nki-library, Apache-2.0) at the
# commit this repository is validated against, with this repository's patch applied (nkilib_hy4.patch, next to this
# script; 6 files):
#   - Hy4's attention: learned per-head sinks in the CP combine and the sigmoid output gate before o_proj (kernel and
#     its torch reference), the gate split over the two programs of a rank, the gate-input all-gather issued after
#     the latent gather (models/glm53_trn2/giga_kernel: attention_block.py, mla_decode_out_proj.py and their torch
#     references); two switches read at trace time, default off = the released program:
#     HY4_GK_GATE_GATHER=tile (the gate gather's source as a small feature-major tile, so that no weight load of
#     the query chain waits for that gather) and HY4_GK_PAIR_COPY=gpsimd (mla_decode_down_proj.py: the copies
#     into the latent gather tile on GpSimd)
#   - the decode MoE gate/up projection: weight prefetch, W8A8 activations, staged post-processing
#     (experimental/kimi_k3/.../moe_tkg/mlp_tkg_gate_up_projection.py)
# Nothing of the library is copied into this repository: the checkout goes on PYTHONPATH
# (NKILIB_SRC = <target dir>/src/nkilib_src).
#   NKILIB_OK <path> <commit> patched   the checkout is the pinned commit + exactly the patch (checksums verified)
#   NKILIB_FAILED <reason>, exit 1      anything else; the checkout must not be used
# Read-only network access to GitHub (or copy a fetched directory to the node and re-run this script to verify it).
# A target that already is the pinned commit + the patch is left as it is; a pinned checkout is patched in place; a
# checkout with any other local change under src/nkilib_src is refused.
PIN=7c9c5314a94c4e78c706d62c0237f6bfbcd8df3e   # main, 2026-11-30 (has models/glm53_trn2/giga_kernel)
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PATCH=$HERE/nkilib_hy4.patch; SUMS=$HERE/nkilib_hy4.sha256
fail() { echo "NKILIB_FAILED $*"; exit 1; }
T=${1:?target directory}
[ -s "$PATCH" ] && [ -s "$SUMS" ] || fail "no patch / checksum file next to this script"
if [ -d "$T/.git" ]; then
  have=$(git -C "$T" rev-parse HEAD 2>/dev/null)
  [ "$have" = "$PIN" ] || { git -C "$T" fetch -q origin && git -C "$T" checkout -q --detach $PIN; } || fail "cannot move $T to $PIN"
else
  git clone -q ${NKILIB_URL:-https://github.com/aws-neuron/nki-library} "$T" && git -C "$T" checkout -q --detach $PIN || fail "clone"
fi
[ "$(git -C "$T" rev-parse HEAD)" = "$PIN" ] || fail "$T is not at $PIN"
want=$(awk '{print $2}' "$SUMS" | sort)
changed=$(git -C "$T" status --porcelain -- src/nkilib_src | awk '{print $2}' | sort)
if [ -z "$changed" ]; then
  git -C "$T" apply --check "$PATCH" || fail "the patch does not apply to $PIN"
  git -C "$T" apply "$PATCH" || fail "applying the patch"
elif [ "$changed" != "$want" ]; then
  fail "$T has local changes other than the patch: $(echo $changed | head -c 300)"
fi
(cd "$T" && sha256sum --quiet -c "$SUMS") || fail "a patched file does not have the expected checksum"
[ "$(git -C "$T" status --porcelain -- src/nkilib_src | awk '{print $2}' | sort)" = "$want" ] || fail "unexpected changes in $T"
echo "NKILIB_OK $T/src/nkilib_src $PIN patched"
