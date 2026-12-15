#!/bin/bash
# rbg.sh <name> '<cmd>': (on the decode node) run cmd as root in the background with private compile caches, log to
# <work>/hy4gk/logs/<name>.log; chowns the log dir back to ssm-user at the end
W=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)
mkdir -p $W/hy4gk/logs
L=$W/hy4gk/logs/$1.log
C=$W/hy4gk/cache
nohup env HOME=/root bash -lc "source $W/hy4/env.sh; export TORCH_NEURONX_NEFF_CACHE_DIR=$C/neff TORCH_NEURONX_HLO_CACHE_DIR=$C/hlo NKI_COMPILE_CACHE_URL=$C/nki; cd $W/hy4gk; $2; e=\$?; chown -R ssm-user:ssm-user $W/hy4gk/logs 2>/dev/null; echo EXIT=\$e" > $L 2>&1 < /dev/null &
echo started $1 pid $!
