#!/bin/bash
# pd_hang_capture.sh <outdir> (prefill node): the evidence of a hung prefill, taken while the ranks are still hung:
# hang_capture.sh's sysfs core counters before / after, HBM, /dev/shm launch traces and neuron-ls, plus a py-spy dump
# of every SGLang scheduler rank (sglang::scheduler_TP<r>_*; these carry no RANK env, so hang_capture.sh's own py-spy
# loop finds none). Run by the prefill watchdog before it exits (DSV41_PF_HANG_CAPTURE) and by pd_stall_watch.sh.
# PYSPY: the py-spy binary (default /mnt/nvme/dsv41/pyspy/bin/py-spy, else on PATH); needs passwordless sudo.
O=${1:?outdir}; mkdir -p $O
HERE=$(cd "$(dirname "$0")" && pwd)
PS=${PYSPY:-$( [ -x /mnt/nvme/dsv41/pyspy/bin/py-spy ] && echo /mnt/nvme/dsv41/pyspy/bin/py-spy || command -v py-spy )}
if [ -n "$PS" ]; then
  for p in $(pgrep -f "^sglang::scheduler_TP"); do
    r=$(tr '\0' ' ' < /proc/$p/cmdline | sed -n 's/^sglang::scheduler_TP\([0-9]*\).*/\1/p')
    timeout 40 sudo -n env PYTHONPATH=$(dirname $(dirname $PS)) $PS dump --pid $p > $O/pyspy_r$r.txt 2>&1 &
  done; wait
fi
bash $HERE/hang_capture.sh $O NO_SUCH_PROCESS_PATTERN
