#!/bin/bash
# pd_remote.sh <prefill|decode> '<shell command>' (driver): run a command on a PD node and print its output.
# PD_REMOTE (pd.env): ssh (PD_SSH_PREFILL / PD_SSH_DECODE), ssm (AWS_REGION, PD_SSM_PREFILL / PD_SSM_DECODE instance
# ids; AWS-RunShellScript, runs as root) or local (both roles on this machine, tests). TMO: timeout in seconds (1800).
# Guard: an rm with an absolute path outside /mnt/nvme/dsv41* and /tmp/ is refused unless PD_ALLOW_RM=<that path> (a
# stray "rm -f /dev/null" in a remote command once took a node's /dev/null with it).
HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "${DSV41_PD_ENV:-$HERE/pd.env}" ] && source "${DSV41_PD_ENV:-$HERE/pd.env}"
NODE=${1:?prefill or decode}; shift; CMD="$*"
python3 - "$CMD" <<'PYEOF' || { echo "pd_remote.sh: REFUSED (rm outside the allowlist; PD_ALLOW_RM=<path> overrides)" >&2; exit 2; }
import os, re, sys
cmd = sys.argv[1]; allow = [a for a in os.environ.get("PD_ALLOW_RM", "").split(":") if a]
bad = []
for m in re.finditer(r"(?:^|[;&|(`\s])(?:sudo\s+)?rm\s+([^;&|)`\n]*)", cmd):
    for arg in m.group(1).split():
        if arg.startswith("-") or arg.startswith("2>") or arg.startswith(">"):
            continue
        a = arg.strip("'\"")
        if not a.startswith("/"):
            continue
        ok = (re.match(r"^/mnt/nvme/dsv41[^/]*(/|$)", a) or (a.startswith("/tmp/") and len(a) > 5)) and ".." not in a
        if not ok and a not in allow:
            bad.append(a)
if bad:
    print("pd_remote.sh: refusing rm of " + " ".join(bad), file=sys.stderr); sys.exit(1)
PYEOF
case $NODE in prefill) H=${PD_SSH_PREFILL:-}; I=${PD_SSM_PREFILL:-} ;; decode) H=${PD_SSH_DECODE:-}; I=${PD_SSM_DECODE:-} ;; *) echo "node: prefill | decode" >&2; exit 2 ;; esac
case ${PD_REMOTE:-ssh} in
  local) timeout ${TMO:-1800} bash -lc "$CMD" ;;
  ssh) timeout ${TMO:-1800} ssh -o BatchMode=yes ${H:?set PD_SSH_PREFILL / PD_SSH_DECODE (pd.env)} "bash -lc $(printf '%q' "$CMD")" ;;
  ssm)
    J=$(mktemp); python3 -c "import json,shlex,sys;json.dump({'commands':['bash -lc '+shlex.quote(sys.argv[1])],'executionTimeout':[sys.argv[3]]},open(sys.argv[2],'w'))" "$CMD" $J ${TMO:-1800}
    R=${AWS_REGION:?set AWS_REGION (pd.env)}; I=${I:?set PD_SSM_PREFILL / PD_SSM_DECODE (pd.env)}
    ID=$(aws ssm send-command --region $R --instance-ids $I --document-name AWS-RunShellScript --parameters file://$J --query Command.CommandId --output text)
    while :; do sleep 3; S=$(aws ssm get-command-invocation --region $R --instance-id $I --command-id $ID --query Status --output text 2>/dev/null || echo Pending); case $S in Success|Failed|TimedOut|Cancelled) break;; esac; done
    aws ssm get-command-invocation --region $R --instance-id $I --command-id $ID --query '[StandardOutputContent,StandardErrorContent]' --output text
    rm -f $J; [ "$S" = Success ] ;;
  *) echo "PD_REMOTE: ssh | ssm | local" >&2; exit 2 ;;
esac
