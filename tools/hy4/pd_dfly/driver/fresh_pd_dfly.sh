#!/bin/bash
# fresh_pd_dfly.sh [tag]: a FRESH 1P1D pair (AgentX rule: every point on newly started servers, no KV / HiCache left over):
#   1. stop the prefill unit, the balancer and every sglang process on both nodes (SIGKILL after 60 s) and verify none is left
#   2. wait 80 s (restarting the NIXL/EFA pair sooner has crashed the decode with a bus error)
#   3. start the Hy4 TP4 x CP16 prefill (systemd unit pdh-p3-prefill, HiCache host tier) and the balancer on the prefill
#      node, the GK + in-kernel DFly decode on the decode node (log: $W/hy4gk/logs/gkdec_<tag>.log on the decode node)
#   4. wait until prefill :30000, decode :30001 and balancer :8000 answer /health, then warm up until 3 requests in a row
#      succeed (chat17, 4 tokens).
# Env: PF_ENV (extra prefill env, "K=V K=V"), BAL_ENV (balancer env, e.g. BALANCER_TRACE=<file>), DEC_ENV (decode env), DEC_CMD (decode command, run from $W/hy4gk), PF_BUCKETS (prefill HY4CP_CTX_BUCKETS, 16384).
set -u
H=$(dirname "$(readlink -f "$0")"); source $H/../cluster.env
TAG=${1:-fresh$(date +%H%M)}
PF=$PREFILL_IP DEC=$DECODE_IP PD=$H/pd.sh
PF_SETENV=""; for kv in ${PF_ENV:-}; do PF_SETENV="$PF_SETENV --setenv=$kv"; done
DEC_ENV=${DEC_ENV:-"AGENTX=1 ADMIT=push PAGE=512 CTX=262144 TOKENS=4194304"}
DEC_CMD=${DEC_CMD:-"cd dfly && ./pd_dfly.sh decode"}
echo "[$(date +%T)] stopping"
STOP=$(base64 -w0 $H/../hy4gk/gkt/stop_pd_node.sh)
$PD both "echo $STOP | base64 -d | bash" 300 | grep -E "^===|left|force"
$PD both "pgrep -fc '[s]glang::|[s]glang.launch_server|[d]isaggregation.balancer'" 60 | grep -qxE "[1-9][0-9]*" && { echo "servers still running after the stop"; exit 1; }
sleep 80
$PD prefill "systemctl reset-failed pdh-p3-prefill 2>/dev/null; systemd-run --unit pdh-p3-prefill --setenv=AGENTX=1 --setenv=HY4CP_CTX_BUCKETS=${PF_BUCKETS:-16384} $PF_SETENV -p StandardOutput=file:/mnt/nvme/pdh_p3_prefill.log -p StandardError=file:/mnt/nvme/pdh_p3_prefill.log /bin/bash $W/hy4pf/serve/launch_pd_prefill.sh $PF; mkdir -p $W/hy4gk/logs; nohup env HOME=/root BALANCER_HOST=$PF ${BAL_ENV:-} bash -lc '$W/hy4gk/serve/pd_gk.sh balancer $PF $DEC' > $W/hy4gk/logs/gkbal_$TAG.log 2>&1 < /dev/null & echo started" 60 | tail -2
$PD decode "$W/hy4gk/gkt/rbg.sh gkdec_$TAG \"export $DEC_ENV; $DEC_CMD $PF $DEC\"" 60 | tail -2
echo "[$(date +%T)] waiting for the servers"
for i in $(seq 180); do
  p=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://$PF:30000/health)
  d=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://$DEC:30001/health)
  b=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://$PF:8000/health)
  [ "$p$d$b" = 200200200 ] && break
  if $PD decode "grep -aq 'EXIT=' $W/hy4gk/logs/gkdec_$TAG.log && echo X" 60 | grep -q '^X'; then echo "decode exited"; exit 1; fi
  sleep 20
done
[ "$p$d$b" = 200200200 ] || { echo "servers not up (prefill $p decode $d balancer $b)"; exit 1; }
echo "[$(date +%T)] up; warming up"
ok=0
for i in $(seq 12); do
  if QHOST=http://$PF timeout 120 python3 $H/../hy4gk/serve/query.py 8000 $H/chat17.json 4 | grep -q "^ids:"; then
    ok=$((ok + 1)); [ $ok -ge 3 ] && break
  else
    ok=0; echo "  warm-up request $i failed"
  fi
done
[ $ok -ge 3 ] || { echo "warm-up did not settle"; exit 1; }
echo "[$(date +%T)] ready"
