#!/bin/bash
# install_node.sh <prefill|decode|driver>: lay this repo and its pinned dependencies out under one work root.
#   prefill / decode (run as root on the trn2.48xlarge; Neuron DLAMI with SDK 2.34 =
#   /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1; needs GitHub and PyPI access):
#     $W/{hy4, hy4pf, hy4gk}     this repo's code
#     $W/sglang                  sgl-project/sglang, pinned
#     $W/sglang-neuron-hy4       -> the sglang-neuron checkout this directory is part of (tools/hy4/pd_dfly/../../..)
#     $W/nki-library             aws-neuron/nki-library (public), pinned + third_party/nkilib_hy4.patch
#     $W/venv                    the serving venv (install/requirements-sdk234.txt + a .pth onto the AMI's Neuron venv)
#     $W/nixl_overlay            NIXL 1.5.0 built without etcd by sglang-neuron's tools/build_nixl.sh
#   W defaults to /mnt/nvme/work (W=... installs anywhere: the launch scripts find their root from their own path).
#   An existing $W/venv or $W/nixl_overlay (a directory or a symlink) is used as it is.
#   driver: /mnt/nvme/agentx-bench-capped (AgentX harness, hy4 on the 256K-capped corpus).
# Weights are NOT installed: download tencent/Hy4-FP8 from Hugging Face to /mnt/nvme/models/Hy4-FP8, then
# install/build_stores.sh (decode node). No part of this install reads an internal repository.
set -euo pipefail
ROLE=${1:?prefill|decode|driver}
REPO=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
W=${W:-/mnt/nvme/work}
MODEL=${MODEL:-/mnt/nvme/models/Hy4-FP8}
NEURON_VENV=${NEURON_VENV:-/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1}
SGLANG_REF=43881a719e                             # sgl-project/sglang, clean checkout
if [ "$ROLE" = driver ]; then
  A=/mnt/nvme/agentx-bench-capped
  if [ ! -d $A ]; then
    # AGENTX_TGZ: the AgentX harness tarball (agentx-bench-main.tgz; a local path or an s3:// URL), not in this repository
    : "${AGENTX_TGZ:?set AGENTX_TGZ to the AgentX harness tarball (agentx-bench-main.tgz)}"
    mkdir -p /tmp/agx.$$
    case $AGENTX_TGZ in s3://*) aws s3 cp --quiet $AGENTX_TGZ - | tar xz -C /tmp/agx.$$ ;; *) tar xzf $AGENTX_TGZ -C /tmp/agx.$$ ;; esac
    mv /tmp/agx.$$/agentx-bench-main $A && rmdir /tmp/agx.$$
    # the only change from the harness: replay hy4 on the 256K-capped corpus (Hy4 serves 262144 tokens), the
    # submission's "non-official pin"
    sed -i 's/^EXTRA_CAPPED_FAMILIES="hy3"$/EXTRA_CAPPED_FAMILIES="hy3 hy4"/' $A/pins.env
  fi
  grep -q 'EXTRA_CAPPED_FAMILIES="hy3 hy4"' $A/pins.env || { echo "unexpected $A/pins.env"; exit 1; }
  echo "driver ready: $A"; exit 0
fi
[ -d $NEURON_VENV/lib/python3.12/site-packages ] || { echo "no $NEURON_VENV: this install is for the SDK 2.34 Neuron DLAMI"; exit 1; }
mkdir -p $W
# 1. this repo's code
cp -r $REPO/hy4 $REPO/hy4pf $W/
mkdir -p $W/hy4gk && cp -r $REPO/hy4gk/. $W/hy4gk/
# 2. upstream SGLang, pinned
if [ ! -d $W/sglang/.git ]; then git clone -q https://github.com/sgl-project/sglang.git $W/sglang; fi
git -C $W/sglang -c safe.directory='*' checkout -q $SGLANG_REF
# 3. sglang-neuron = the checkout this directory is part of (branch hy4-trn2-pd-dfly-public: hy4-trn2 + the external
#    runtime hooks, the CP prefill model, the SDK 2.34 pins and /metrics off the event loop). One tree serves all three
#    roles, at the paths the launch scripts name
SGLN=$(cd "$REPO/../../.." && pwd)
[ -d $SGLN/sglang_neuron/models/hy4/prefill_cp ] || { echo "$SGLN is not the sglang-neuron checkout of this branch"; exit 1; }
[ -e $W/sglang-neuron-hy4 ] || ln -sfn $SGLN $W/sglang-neuron-hy4
ln -sfn $W/sglang-neuron-hy4 $W/sgl-prefill
ln -sfn $W/sglang-neuron-hy4 $W/hy4gk/sgl-neuron-3acb838
# 4. the public NKI kernel library at the pinned commit + our patch (checksums verified)
bash $REPO/third_party/fetch_nkilib.sh $W/nki-library
# 5. the serving venv: its own packages from PyPI, the Neuron packages from the AMI's venv through a .pth
if [ ! -x $W/venv/bin/python ]; then
  /usr/bin/python3.12 -m venv $W/venv
  $W/venv/bin/pip install -q --no-deps -r $REPO/install/requirements-sdk234.txt
  $W/venv/bin/pip install -q --no-deps --index-url https://download.pytorch.org/whl/cpu torchvision==0.29.0+cpu
  echo "import site; site.addsitedir('$NEURON_VENV/lib/python3.12/site-packages')" > $W/venv/lib/python3.12/site-packages/zz_neuronx.pth
fi
# SGLang finds the neuron platform through sglang-neuron's entry point: an editable install of the tree above
$W/venv/bin/pip show -q sglang-neuron > /dev/null 2>&1 || $W/venv/bin/pip install -q --no-deps --no-build-isolation -e $W/sglang-neuron-hy4 \
  || $W/venv/bin/pip install -q --no-deps -e $W/sglang-neuron-hy4
# 6. the NIXL overlay (the PyPI wheels link etcd/gRPC, whose protobuf collides with torch-neuronx's: see build_nixl.sh)
if [ ! -e $W/nixl_overlay ]; then
  mkdir -p $W/nixl_wheels
  $W/venv/bin/pip download -q --no-deps -d $W/nixl_wheels meson==1.6.1 pybind11==3.1.0 pkgconf==3.0.7.post0 \
    meson-python==0.18.0 pyproject-metadata==0.9.1 packaging==25.0 ninja==1.13.2 nixl==1.5.0
  (cd $W/sglang-neuron-hy4 && PATH=$W/venv/bin:$PATH NIXL_WHEELS=$W/nixl_wheels bash tools/build_nixl.sh $W/nixl_overlay)
fi
# 7. the text-only model directory (symlinks into the downloaded checkpoint + the text config)
if [ -f $MODEL/config.json ]; then python3 -I $REPO/install/make_text_model_dir.py $MODEL $MODEL-text
else echo "NOTE: $MODEL is not there yet; after the download run: python3 -I $REPO/install/make_text_model_dir.py $MODEL $MODEL-text"; fi
mkdir -p $W/hy4gk/logs
# 8. what the servers will import
( source $W/hy4/env.sh; PYTHONPATH=$W/hy4gk/src:$HY4_NKILIB:$W/sglang-neuron-hy4:$W/nixl_overlay:$PYTHONPATH python - <<'PY'
import neuronxcc, nki, nkilib, torch, sglang, sglang_neuron, hy4kern.nk, importlib.metadata as md
print("neuronx-cc", neuronxcc.__version__, "| nki", nki.__version__, "| torch", torch.__version__, "| torch-neuronx", md.version("torch-neuronx"))
print("nkilib", nkilib.__file__); print("sglang_neuron", sglang_neuron.__file__)
PY
)
echo "$ROLE code installed under $W"
