#!/bin/bash
# pkg_agg.sh <stage dir> <gsm8k> <mmlu-pro> <aime x8> <run:conc> ... (driver): ONE AgentX-bench submission of
# aggregated points (agx_run_agg.sh results under $RUNS): each point hard-linked into <stage dir>/stage (the run's own
# files are not changed), results/conc_<C>/* moved up into results/ and the point json renamed where the layout has
# them, server_metrics_export.json replaced by a reduced NEW file (slim_sm.py; the run's own copy keeps its link
# count), metadata.toml by make_meta_agg.py (the accuracy numbers go into its notes), then the harness's
# client/package_submission.py (validates; tarball under <stage dir>/out). Nothing is uploaded.
# env: AGENTX_BENCH (pd.env), AGX_PY (the harness runtime venv python; default python3), RUNS (./runs/agentx),
#      SUBMITTER / TEAM (metadata), REV (the code revision named in the metadata; default this checkout's HEAD).
set -e
S=${1:?stage dir}; G=${2:?gsm8k}; M=${3:?mmlu-pro}; A=${4:?aime x8}; shift 4
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/../pd/load_env.sh && pd_require AGENTX_BENCH || exit 1
RUNS=${RUNS:-$PWD/runs/agentx}; PY=${AGX_PY:-python3}
[ -e $S ] && { echo "PKG_FAILED $S exists"; exit 1; }
mkdir -p $S/stage; : > $S/slim.log; PTS=""
for rc in "$@"; do N=${rc%%:*}; C=${rc##*:}
  PT=dsv41flash_trn2_sglang_fp8_tp16-pp1-dcp1-pcp1-ep16-dpafalse_spec-dspark_kvdram-hicache_conc$C
  [ -e $RUNS/results_$N/VOID ] && { echo "PKG_FAILED $N is VOID"; exit 1; }
  cp -al $RUNS/results_$N/$PT $S/stage/
  P=$S/stage/$PT; [ -d $P/results/conc_$C ] && { mv $P/results/conc_$C/* $P/results/; rmdir $P/results/conc_$C; }
  [ -f $P/${PT}_conc$C.json ] && mv $P/${PT}_conc$C.json $P/$PT.json
  SM=$P/results/aiperf_artifacts/server_metrics_export.json
  python3 $HERE/slim_sm.py $SM $SM.slim >> $S/slim.log; rm $SM; mv $SM.slim $SM
  PTS="$PTS $P"
done
REV=${REV:-$(git -C $HERE rev-parse --short HEAD 2>/dev/null || echo unknown)}
python3 $HERE/make_meta_agg.py $S/metadata.toml $G $M $A --rev $REV --submitter "${SUBMITTER:-<submitter>}" --team "${TEAM:-<team>}"
cd $AGENTX_BENCH
$PY client/package_submission.py --metadata $S/metadata.toml --out $S/out $PTS > $S/package.log 2>&1
tail -6 $S/package.log; md5sum $S/out/*.tar.gz
