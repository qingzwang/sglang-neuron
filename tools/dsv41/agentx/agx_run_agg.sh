#!/bin/bash
# agx_run_agg.sh <name> [duration s=3600] [conc=16] (driver, background): one AgentX point of the AGGREGATED one-node
# server on a FRESH server, the measured point configuration: golden AL 3.51, seed 0, serve_agg.sh's defaults (1M
# context, pool 3,145,728 tokens, HiCache ratio 8: declared dram / hicache from them), SGLANG_NEURON_HICACHE_STATS=1
# (store / load logging only).
#   pd/fresh_agg.sh -> the InferenceX client of the AgentX harness (point_agg.env.template: DISAGG=false, TP=16, EP=16)
#   with agx_watch_agg.sh -> agx_ix.py (InferenceX-format line) -> agg_point_stats.py on the node (decode period,
#   prefill busy share, hand-off costs over the client's profiling window) -> the server stopped (STOP=1).
# AGENTX_BENCH: the AgentX harness checkout (its client/point_env.sh, pinned InferenceX). RUNS: output root (default
# ./runs/agentx). AGX_AGG_EXTRA: extra serve_agg.sh env for this point (e.g. PD_INTERVAL=4; recorded in the IMAGE
# label when it is PD_INTERVAL). Logs: $RUNS/<name>.{fresh,client,watch}.log, results $RUNS/results_<name>/.
# Ends AGX_RUN_DONE <name> (the watcher's last line says VALID or VOID) or AGX_RUN_FAILED. Measured at c8 and c16.
N=${1:?name}; DUR=${2:-3600}; C=${3:-16}
HERE=$(cd "$(dirname "$0")" && pwd); PD=$HERE/../pd
source $PD/load_env.sh && pd_require AGG_NODE MODEL_DIR AGENTX_BENCH DSV41_REPO PF_ROOT || exit 1
case $AGG_NODE in prefill) IP=$PREFILL_IP;; decode) IP=$DECODE_IP;; *) echo "AGX_RUN_FAILED AGG_NODE=$AGG_NODE"; exit 1;; esac
AGX=$AGENTX_BENCH
RUNS=${RUNS:-$PWD/runs/agentx}; OUT=$RUNS/results_$N; mkdir -p $RUNS; rm -rf $OUT; mkdir -p $OUT
TOK=3145728; HR=${HICACHE_RATIO:-8}  # serve_agg.sh's pool; AGG_TOKENS=... in AGX_AGG_EXTRA overrides both
t=$(echo " ${AGX_AGG_EXTRA:-} " | grep -o ' AGG_TOKENS=[0-9]*' | cut -d= -f2); TOK=${t:-$TOK}
PDI=$(echo " ${AGX_AGG_EXTRA:-} " | grep -o ' PD_INTERVAL=[0-9]*' | cut -d= -f2); PDI=${PDI:-0}
echo "$(date -u +%T) START $N duration $DUR conc $C on $AGG_NODE ($IP)"
AL=${AL:-3.51} HICACHE_RATIO=$HR AGG_ENV="SGLANG_NEURON_HICACHE_STATS=1 ${AGX_AGG_EXTRA:-}" \
  timeout 5400 $PD/fresh_agg.sh $N > $RUNS/$N.fresh.log 2>&1
grep -q "FRESH_AGG_READY $N" $RUNS/$N.fresh.log || { echo "AGX_RUN_FAILED fresh server: $(tail -1 $RUNS/$N.fresh.log)"; exit 1; }
echo "$(date -u +%T) READY $N"
curl -s -m 20 http://$IP:30000/metrics > $OUT/metrics_start.txt
RUNS=$RUNS $HERE/agx_watch_agg.sh $N > $RUNS/$N.watch.log 2>&1 &
ENV=$OUT/point_c$C.env
# HiCache host tier declared as ratio x pool x 0.355 GiB a 1M tokens x 64 ranks (GB) + 40
DRAM=$(python3 -c "print(int($HR * $TOK / 2**20 * 0.355 * 64 * 1.0737 + 40))")
sed -e "s|@CONC@|$C|; s|@OUT@|$OUT|; s|@AGG@|$IP|g; s|@MODEL_DIR@|$MODEL_DIR|; s|@HR@|$HR|g; s|@TOK@|$TOK|; s|@DRAM@|$DRAM|; s|@PDI@|$PDI|" \
  $HERE/point_agg.env.template > $ENV
(
  source $AGX/client/point_env.sh
  load_point $ENV run
  [ "$DUR" -lt 3600 ] && env_vars=("${env_vars[@]/#DURATION=3600/DURATION=$DUR}")
  echo "agx_run_agg $point CONC=$C DURATION=$DUR"
  cd "$ifx/inferencex-e2e"
  env "${env_vars[@]}" PYTHONSAFEPATH=1 PYTHONPATH="$ifx/inferencex-e2e" python3 -m infx.bench agentic
) > $RUNS/$N.client.log 2>&1
echo "EXIT=$?" >> $RUNS/$N.client.log
wait
curl -s -m 20 http://$IP:30000/metrics > $OUT/metrics_end.txt
echo "$(date -u +%T) END $N: $(grep -a EXIT= $RUNS/$N.client.log | tail -1); $(grep -a "POINT V" $RUNS/$N.watch.log | tail -1)"
python3 $HERE/agx_ix.py $OUT
# server-side numbers over the client's profiling window (the server log and replay calls log stay on the node)
E=$(ls $OUT/*/results/aiperf_artifacts/profile_export.jsonl $OUT/*/results/*/aiperf_artifacts/profile_export.jsonl 2>/dev/null | head -1)
if [ -n "$E" ]; then
  W=$(python3 -I $HERE/agg_point_stats.py --window $E)
  TMO=600 $PD/pd_remote.sh $AGG_NODE "python3 $DSV41_REPO/tools/dsv41/agentx/agg_point_stats.py $PF_ROOT/logs/agg_$N.log $PF_ROOT/logs/replay/calls.jsonl $W" \
    | grep -a AGGPOINT | tee $OUT/agg_point_stats.txt
fi
if [ "${STOP:-1}" = 1 ]; then
  TMO=180 $PD/pd_remote.sh $AGG_NODE "bash $DSV41_REPO/tools/dsv41/pd/stop_pd_node.sh all" | grep -E "left"
fi
echo "AGX_RUN_DONE $N"
