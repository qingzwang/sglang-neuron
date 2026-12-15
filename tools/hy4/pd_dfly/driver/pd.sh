#!/bin/bash
# pd.sh <prefill|decode|both> '<commands>' [timeout_s]: run a shell snippet on the PD nodes over SSM (as root, in /mnt/nvme)
# and print each node's output. NOTE: the snippet goes through `bash -lc "..."`, so $(...) / $var in it are expanded by the
# node's outer shell first: pass multi-line or $-heavy scripts base64-encoded (see fresh_pd_dfly.sh's stop step).
source "$(dirname "$(readlink -f "$0")")/../cluster.env"
declare -A ID=([prefill]=$PREFILL_ID [decode]=$DECODE_ID)
nodes=$1; [ "$1" = both ] && nodes="prefill decode"
cmd=$(python3 -c 'import json,sys; print(json.dumps({"commands":["bash -lc "+json.dumps(sys.argv[1])],"executionTimeout":[sys.argv[2]]}))' "cd /mnt/nvme 2>/dev/null; $2" "${3:-3600}")
declare -A CID
for n in $nodes; do CID[$n]=$(aws ssm send-command --region $REGION --instance-ids ${ID[$n]} --document-name AWS-RunShellScript --parameters "$cmd" --query Command.CommandId --output text); done
for n in $nodes; do
  while true; do st=$(aws ssm get-command-invocation --region $REGION --instance-id ${ID[$n]} --command-id ${CID[$n]} --query Status --output text 2>/dev/null); case $st in Success|Failed|Cancelled|TimedOut) break;; esac; sleep 3; done
  echo "=== $n [$st]"; aws ssm get-command-invocation --region $REGION --instance-id ${ID[$n]} --command-id ${CID[$n]} --query '[StandardOutputContent,StandardErrorContent]' --output text
done
