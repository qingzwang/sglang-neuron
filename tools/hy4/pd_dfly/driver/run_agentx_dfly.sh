#!/bin/bash
# run_agentx_dfly.sh [concs...]: the AgentX points (default 16 1 4) of the 1P1D GK + DFly pair, ONE FRESH PAIR PER POINT
# (fresh_pd_dfly.sh), 256K-capped corpus (agentx/ harness with hy4 in EXTRA_CAPPED_FAMILIES). Results under
# $AGX/results_<RUN>/; one line a point in logs/points.log (driver host).
H=$(dirname "$(readlink -f "$0")"); source $H/../cluster.env
AGX=${AGX:-/mnt/nvme/agentx-bench-capped}; RUN=${RUN:-$(date -u +%Y%m%d_%H%M)}; LOG=$H/../logs; mkdir -p $LOG
L=$LOG/points.log
for c in ${@:-16 1 4}; do
  echo "$(date -u +%F_%T) RUN $RUN POINT conc$c START" >> $L
  if ! $H/fresh_pd_dfly.sh ${RUN}_c$c > $LOG/fresh_${RUN}_c$c.log 2>&1; then
    echo "$(date -u +%F_%T) RUN $RUN POINT conc$c FAILED fresh servers ($(tail -1 $LOG/fresh_${RUN}_c$c.log))" >> $L; continue
  fi
  echo "$(date -u +%F_%T) RUN $RUN POINT conc$c SERVERS READY" >> $L
  sed -e "s|@CONC@|$c|; s|@OUT@|$AGX/results_$RUN|; s|@PF@|$PREFILL_IP|g; s|@DEC@|$DECODE_IP|g" $H/../agentx/point.env.template > $AGX/point_${RUN}_c$c.env
  (cd $AGX && ./client/run_point.sh point_${RUN}_c$c.env > $LOG/client_${RUN}_c$c.log 2>&1); rc=$?
  v=$(grep -a "Validated aiperf request error rate" $LOG/client_${RUN}_c$c.log | tail -1)
  echo "$(date -u +%F_%T) RUN $RUN POINT conc$c DONE rc=$rc | $v" >> $L
done
echo "$(date -u +%F_%T) RUN $RUN ALL DONE" >> $L
