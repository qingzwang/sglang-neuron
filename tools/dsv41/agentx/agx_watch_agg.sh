#!/bin/bash
# agx_watch_agg.sh <run> (driver): watch one AgentX point of the aggregated server started by pd/fresh_agg.sh <run>
# (log $PF_ROOT/logs/agg_<run>.log on AGG_NODE). One line per new event: client ERROR / Traceback / failed requests,
# server fault lines (Traceback, BAD_EVENT, runtime execution timeout, NRT status, suspected hang, stuck collectives),
# the server process gone, and a stall (client log silent for STALL_MIN, 20 min). A server fault or exit VOIDS the
# point: the watcher writes $RUNS/results_<run>/VOID with the reason (the run is not a result even if the client
# finishes). Exits when the client log has EXIT= (prints VALID / VOID), or after WATCH_MAX_S seconds (21600, VOID).
R=${1:?run}
HERE=$(cd "$(dirname "$0")" && pwd); PD=$HERE/../pd
source $PD/load_env.sh && pd_require AGG_NODE PF_ROOT || exit 1
RUNS=${RUNS:-$PWD/runs/agentx}; L=$RUNS/$R.client.log; OUT=$RUNS/results_$R
SL=$PF_ROOT/logs/agg_$R.log
RX='Traceback \(most recent call last\)|BAD_EVENT|execution timeout|NRT status|Suspected hang|Stuck in collectives'
STALL=$(( ${STALL_MIN:-20} * 60 )); WMAX=${WATCH_MAX_S:-21600}
pe=0; pf=0; gone=; t0=$(date +%s); last=$(date +%s); size=0
void() { mkdir -p $OUT; echo "$(date -u +%FT%TZ) $*" >> $OUT/VOID; echo "VOID: $*"; }
while :; do
  e=$(grep -a -c -E "ERROR|Traceback|failed request|aborting|Aborting" $L 2>/dev/null)
  if [ "${e:-0}" -gt "$pe" ]; then grep -a -E "ERROR|Traceback|failed request|aborting|Aborting" $L | tail -n $((e - pe)) | cut -c1-200 | tail -3; pe=$e; fi
  r=$(TMO=60 $PD/pd_remote.sh $AGG_NODE "echo FAULTS=\$(grep -a -c -E '$RX' $SL) UP=\$(pgrep -fc '[s]glang.launch_server')" 2>/dev/null | grep -a -o 'FAULTS=[0-9]* UP=[0-9]*')
  f=$(echo "$r" | sed -n 's/FAULTS=\([0-9]*\).*/\1/p'); up=$(echo "$r" | sed -n 's/.*UP=\([0-9]*\)/\1/p')
  if [ "${f:-0}" -gt "$pf" ]; then
    m=$(TMO=60 $PD/pd_remote.sh $AGG_NODE "grep -a -E '$RX' $SL | tail -3 | cut -c1-200")
    echo "SERVER fault lines $f ($(( ($(date +%s) - t0) / 60 )) min in): $m"; void "server fault lines ($f): $m"; pf=$f
  fi
  [ "$up" = 0 ] && [ -z "$gone" ] && ! grep -q "EXIT=" $L 2>/dev/null && { void "server process gone"; gone=1; }
  s=$(stat -c %s $L 2>/dev/null || echo 0)
  if [ "$s" != "$size" ]; then size=$s; last=$(date +%s)
  elif [ $(( $(date +%s) - last )) -gt $STALL ]; then echo "STALL: client log silent for $(( ($(date +%s) - last) / 60 )) min"; last=$(date +%s); fi
  if grep -q "EXIT=" $L 2>/dev/null; then
    echo "CLIENT $(grep -a 'EXIT=\|Point complete\|ERROR: the InferenceX' $L | tail -3 | tr '\n' ' ')"
    [ -e $OUT/VOID ] && echo "POINT VOID: $(cat $OUT/VOID | tr '\n' ' ')" || echo "POINT VALID (no server fault / exit seen)"
    break
  fi
  if [ $(( $(date +%s) - t0 )) -ge $WMAX ]; then void "watcher timeout: no client EXIT= after $WMAX s"; echo "WATCH_TIMEOUT POINT VOID"; exit 3; fi
  sleep 60
done
