#!/bin/bash
# evals_agg.sh <outdir> [url] (any machine that reaches the server): the accuracy suite of the aggregated one-node
# server, in the measured order and arguments: MMLU-Pro (standard 1,000, seed 0), GSM8K (1,319) greedy no-think at 16
# concurrent, then AIME 2025 x8 sampled (T 0.9, top_p 1.0) in three runs a / b / c, pooled (720 samples).
# url default: http://<AGG_NODE's address>:30000/v1. Start the server with real acceptance (pd/fresh_agg.sh, AL=0).
# EVALDATA: the directory with gsm8k.json, mmlupro1000.json, aime2025.json (not in the repo). PY: a python with
# aiohttp. Summary: <outdir>/summary.txt (one line a run: accuracy, errors, truncated, no answer). ~70 min.
O=${1:?outdir}
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/../pd/load_env.sh || exit 1
pd_require EVALDATA || exit 1
if [ -n "${2:-}" ]; then U=$2; else
  pd_require AGG_NODE || exit 1
  case $AGG_NODE in prefill) U=http://$PREFILL_IP:30000/v1;; decode) U=http://$DECODE_IP:30000/v1;; *) echo "AGG_NODE: prefill | decode"; exit 1;; esac
fi
PY=${PY:-python3}; MODEL=${MODEL:-deepseek-ai/DeepSeek-V4.1-Flash}
mkdir -p $O; : > $O/summary.txt
one() {  # <name> <eval_acc args>
  local b=$1; shift
  echo "=== $b $(date -u +%T)"
  $PY $HERE/eval_acc.py --url $U --model $MODEL "$@" --out $O/$b.jsonl --conc 16 > $O/$b.log 2>&1 || { echo "EVALS_FAILED $b"; exit 1; }
  $PY - $O/$b.jsonl $b <<'PY' | tee -a $O/summary.txt
import json, sys
r = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
ok = sum(x["ok"] for x in r)
print(f"{sys.argv[2]}: {100 * ok / len(r):.2f} ({ok} / {len(r)}), request errors {sum(1 for x in r if x.get('error'))}, "
      f"truncated {sum(1 for x in r if x.get('finish') == 'length')}, no answer {sum(1 for x in r if x.get('pred') in (None, ''))}")
PY
}
one mmlupro --task mmlupro --data $EVALDATA/mmlupro1000.json
one gsm8k --task gsm8k --data $EVALDATA/gsm8k.json
for x in a b c; do one aime_x8_$x --task aime --data $EVALDATA/aime2025.json --temperature 0.9 --top-p 1.0 --repeat 8; done
cat $O/aime_x8_a.jsonl $O/aime_x8_b.jsonl $O/aime_x8_c.jsonl > $O/aime_x8_pooled.jsonl
$PY - $O/aime_x8_pooled.jsonl <<'PY' | tee -a $O/summary.txt
import json, sys
r = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
ok = sum(x["ok"] for x in r)
print(f"aime_x8 pooled: {100 * ok / len(r):.2f} ({ok} / {len(r)}), request errors {sum(1 for x in r if x.get('error'))}")
PY
echo EXIT=0
