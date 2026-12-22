#!/bin/bash
# fresh_agg.sh <tag> (driver): a FRESH aggregated one-node DeepSeek-V4.1-Flash server (pd/serve_agg.sh: prefill and
# decode on the same 64 ranks) on the node AGG_NODE of pd.env, in the measured configuration (serve_agg.sh's
# defaults; AgentX rule: every point on a newly started server, no KV / prefix cache left over):
#   1. stop any server on the node (stop_pd_node.sh) and verify none is left
#   2. DROP_CACHES (1): drop the node's clean page cache and compact memory (needs root on the node; a Neuron start
#      right after a large copy once failed with "Failed to allocate HOST memory")
#   3. start_node.sh agg agg_<tag> (log $PF_ROOT/logs/agg_<tag>.log on the node)
#   4. ready = :30000 answers /health 200, then 3 requests in a row succeed
# Ends with FRESH_AGG_READY <tag> or FRESH_AGG_FAILED <what>.
# env: AL (golden-AL synthetic acceptance: AgentX 3.51; default 0 = real acceptance, evals / probes), SEED (0),
#      AGG_ENV="K=V ..." (serve_agg.sh settings for this server, e.g. AGG_TOKENS=..., PD_INTERVAL=...),
#      START_MIN (60: minutes to wait; a first start from an empty compile cache compiles every program, ~17 min).
T=${1:?tag}; AL=${AL:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/load_env.sh && pd_require AGG_NODE DSV41_REPO PF_ROOT || exit 1
case $AGG_NODE in prefill) pd_require PREFILL_IP || exit 1; IP=$PREFILL_IP;; decode) pd_require DECODE_IP || exit 1; IP=$DECODE_IP;;
  *) echo "FRESH_AGG_FAILED AGG_NODE=$AGG_NODE: prefill | decode"; exit 1;; esac
N=$DSV41_REPO/tools/dsv41/pd  # this directory on the node
LOG=$PF_ROOT/logs/agg_$T.log
echo "[$(date +%T)] stopping on $AGG_NODE ($IP)"
o=$(TMO=180 $HERE/pd_remote.sh $AGG_NODE "bash $N/stop_pd_node.sh all" | grep -E "left|force"); echo "  $o"
echo "$o" | grep -q "left: 0" || { echo "FRESH_AGG_FAILED stop (processes left)"; exit 1; }
if [ "${DROP_CACHES:-1}" = 1 ]; then
  echo "  memory: $(TMO=180 $HERE/pd_remote.sh $AGG_NODE 'sync; echo 1 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory; free -g | sed -n 2p' 2>&1 | grep -a 'Mem\|denied' | head -1)"
fi
echo "[$(date +%T)] starting agg_$T"
TMO=300 $HERE/pd_remote.sh $AGG_NODE "bash $N/start_node.sh agg agg_$T HICACHE_RATIO=${HICACHE_RATIO:-8} DSV41_SYNTHETIC_AL=$AL DSV41_SYNTHETIC_SEED=${SEED:-0} ${AGG_ENV:-}" | grep -E 'started|BUSY' | grep -q started || { echo "FRESH_AGG_FAILED start"; exit 1; }
h() { curl -s -m 5 -o /dev/null -w "%{http_code}" $1/health; }
dead() {  # a Traceback in the log, or no server process left on the node: serve_agg.sh (its set-up, before it execs
  # the SGLang server: the first check comes while it still runs) or sglang.launch_server
  local r; r=$(TMO=60 $HERE/pd_remote.sh $AGG_NODE "echo TB=\$(grep -a -c 'Traceback (most recent call last)' $LOG) UP=\$(pgrep -fc '[s]erve_agg.sh|[s]glang.launch_server')" 2>/dev/null | grep -a -o 'TB=[0-9]* UP=[0-9]*')
  [ -n "$r" ] && { echo "$r" | grep -q 'TB=0 ' || return 0; echo "$r" | grep -q 'UP=0$' && return 0; }
  return 1; }
echo "[$(date +%T)] waiting for :30000"
for i in $(seq $(( ${START_MIN:-60} * 3 ))); do
  [ "$(h http://$IP:30000)" = 200 ] && break
  dead && { echo "FRESH_AGG_FAILED server exited: $(TMO=60 $HERE/pd_remote.sh $AGG_NODE "grep -aE 'Error|error:' $LOG | grep -v Warning | tail -2 | cut -c1-250")"; exit 1; }
  sleep 20
done
[ "$(h http://$IP:30000)" = 200 ] || { echo "FRESH_AGG_FAILED server not up after ${START_MIN:-60} min"; exit 1; }
TMO=60 $HERE/pd_remote.sh $AGG_NODE "grep -a 'DSV41_AGG prefill engine built\|DSv41 agg: prefill engine\|hand-off program\|synthetic AL\|decode launches queued' $LOG | head -6 | cut -c1-250" | grep .
echo "[$(date +%T)] up; warming up"
ok=0
for i in $(seq 12); do
  r=$(curl -s -m 180 http://$IP:30000/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":4}')
  if echo "$r" | grep -q '"completion_tokens":[1-9]'; then ok=$((ok + 1)); [ $ok -ge 3 ] && break
  else ok=0; echo "  warm-up request $i failed: ${r:0:200}"; fi
done
[ $ok -ge 3 ] || { echo "FRESH_AGG_FAILED warm-up did not settle"; exit 1; }
echo "[$(date +%T)] FRESH_AGG_READY $T http://$IP:30000"
