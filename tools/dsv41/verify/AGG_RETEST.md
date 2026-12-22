# Re-testing the aggregated one-node server from a clean clone

Deploys this branch (`dsv41-trn2-agg-clean`) on ONE trn2.48xlarge next to whatever is installed there (nothing of it
is modified), starts the aggregated server from it with no setting and runs the acceptance tests. Code only moves
between machines; weights, stores, the token map, the prefill weight cache, compile caches and logs stay on the node.
What it must show: the measured numbers of `tools/dsv41/README.md` "Aggregated one-node deployment" carry over
(the device programs are the measured build's: `verify/results/sdk234_agg/programs_ir.txt`).

Names used below: `REPO` = a clone of this branch on the driver; `T` = the install directory on the node, a new
directory on the instance store whose name starts with `dsv41` (e.g. `/mnt/nvme/dsv41_aggclean`, inside
`pd_remote.sh`'s rm allowlist). The checkout becomes `$T/sglang-neuron`; compile-cache keys include source paths.

## 1. Clone, bundle, move (driver)

    git clone -b dsv41-trn2-agg-clean https://github.com/qingzwang/sglang-neuron $REPO
    cd $REPO && md5sum -c --quiet tools/dsv41/verify/MANIFEST.md5 && echo MANIFEST_OK
    bash tools/dsv41/verify/make_bundle.sh /tmp/sglang-neuron-dsv41-agg.tgz      # prints rev and md5

Move the bundle to the node by the site's code channel (`scp`, or the code relay used for earlier bundles; code
only) and check its md5 there.

## 2. Install (node)

    tar xzf /tmp/sglang-neuron-dsv41-agg.tgz -C /tmp sglang-neuron/tools/dsv41/verify/install_clean.sh
    bash /tmp/sglang-neuron/tools/dsv41/verify/install_clean.sh /tmp/sglang-neuron-dsv41-agg.tgz $T
    bash $T/sglang-neuron/tools/dsv41/third_party/fetch_nkilib.sh $T/nki-library

Expect `INSTALL_OK ... manifest files verified`, the package hashes
`dsv41cp d602b412 dsv41pf ba06bbec dsv41gk 7d0065fa dsv41serve be59a82c` (measured build `c2bebfc`: 16ac6975 /
a3f81c8b / a95bdf04 / c395c7fe; `dsv41cp`, `dsv41pf`, `dsv41gk` differ from it only in comments, `dsv41serve` in
agg.py's docstring and default), and `NKILIB_OK $T/nki-library/src/nkilib_src
<pinned commit> patched`. Install the same way on the driver, or use `$REPO` there.

## 3. pd.env (driver and node: the same file)

Edit `$T/sglang-neuron/tools/dsv41/pd/pd.env` (written from the example) and copy it to the driver:

| setting | value |
|---|---|
| `AGG_NODE` | `prefill` (the node is reached as `PREFILL_IP` / `PD_SSH_PREFILL` or `PD_SSM_PREFILL`); `decode` if it is the pair's decode node |
| `PREFILL_IP` (or `DECODE_IP`), `PD_REMOTE` + its host / instance id / region | the node's private address and runner |
| `DSV41_REPO` | `$T/sglang-neuron` (already set) |
| `NKILIB_SRC` | `$T/nki-library/src/nkilib_src` |
| `NEURON_ENV`, `SGLANG_SRC`, `MODEL_DIR`, `DSV41_HF_INFERENCE` | the node's SDK 2.34 environment, SGLang, checkpoint (as for the pair) |
| `DSV41_REF` | `$T/sglang-neuron/tools/dsv41/ref` |
| `DSV41_STORE` | the decode stores ON THIS NODE: `attn`, `attn_fp8`, `moe` (dense experts), `dspark` (`moe_ts` is not read) |
| `DSV41CP_ENGRAM_TOKEN_MAP` | the token map on this node (`md5sum` 51370884...) |
| `DSV41PF_WCACHE` | the prefill weight cache on this node (an existing one, or an empty directory: built at the first start) |
| `PF_ROOT` | the server's run directory: `hf/chat_template.jinja`, `env/recipe_pkg` (an existing prefill run directory can be reused; the compile cache goes to `$PF_ROOT/agg_cache`, logs to `$PF_ROOT/logs/agg_<tag>.log`). Set `AGG_CACHE=$PF_ROOT/agg_cache_clean` in `AGG_ENV` if that directory already holds another checkout's cache |
| `DEC_ROOT` | any existing directory (unused by this mode, required by the scripts) |
| `DEVPF`, `DSV41_TESTDATA` | node: the one-node tests' run directory (step 5) |
| `AGENTX_BENCH`, `EVALDATA` | driver: the AgentX harness checkout, the eval data |

Checks on the node: `bash -c "source $T/sglang-neuron/tools/dsv41/pd/node_env.sh prefill && echo ENV_OK"` and
`python3 $T/sglang-neuron/tools/dsv41/verify/host_check.py` (inside `node_env.sh`). Missing stores:
`SKIP_TS=1 $T/sglang-neuron/tools/dsv41/pd/build_stores.sh` (dense stores, ~15 min) and
`pd/build_token_map.sh`, on this node. If the node just received a large copy, `sync; echo 1 >
/proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory` (fresh_agg.sh does it before each start).

## 4. First start (driver)

    cd $REPO/tools/dsv41
    START_MIN=90 AL=0 AGG_ENV="DSV41_AGG_HO_CHECK=8" pd/fresh_agg.sh ev1 | tee ev1.fresh.log

- First start from the empty cache compiles every program: ~17 min to READY (later starts ~10 min). Ends
  `FRESH_AGG_READY ev1 http://<node>:30000`.
- Proof of the build (`$PF_ROOT/logs/agg_ev1.log` on the node): `serve_agg: ctx 1048576 tokens 3145728 share default
  runtime decode`; `DSv41 agg: prefill engine on the GK's tensors (engram,kv_stage,layers,prep)`, own weights as FP8
  (`eg8,fr8,sh8`) with ~1.035 G values, exact ~99.989 %; `HBM allocated` ~18.96 GiB after both engines; the hand-off
  program compiled; the warm-up without batched finals; no `Traceback`.
- Device memory at READY (`pd/hbm_snap.sh` on the node: the even core of each pair carries the logical core):
  max ~22.42 GiB.
- The first 8 hand-offs log `DSV41_AGG_HO_CHECK ... item mismatches (max over ranks) 0 ... identical on all ranks: True`.

## 5. One-node tests (node, server stopped; optional but recommended before the long runs)

    cd $T/sglang-neuron/tools/dsv41
    tests_cp/run_devbox.sh agg_ho "tests/agg_handoff.py"            # 64 ranks: ends HOTEST done, every case verified
    tests/run_onecore.sh agg_fp8 "tests/agg_fp8_kernels.py"         # 0 differing outputs except o_path8 (~101 of 2.62M, one ulp)
    tests/run_onecore.sh agg_conv "tests/agg_conv_win.py"           # differing elements [0, 0, 0, 0] in every case

## 6. Accuracy (driver; the `ev1` server, real acceptance)

    EVALDATA=... evals/evals_agg.sh runs/evals_agg_ev1          # ~70 min; summary.txt
    python3 tests/agg_longprobe.py --url http://<node>:30000 --tokens 830000 --out runs/longprobe_ev1.json

Expected within run noise of GSM8K 96.89, MMLU-Pro 84.80, AIME 2025 x8 pooled 74.86 (single AIME runs spread ~5
points); 0 request errors; the server log without fault lines. Long probe: the first and the last record right.

## 7. AgentX (driver; each point on its own fresh server, AL 3.51)

    AGENTX_BENCH=... agentx/agx_run_agg.sh rt16 3600 16
    AGENTX_BENCH=... agentx/agx_run_agg.sh rt8 3600 8
    AGENTX_BENCH=... agentx/agx_run_agg.sh rt4 3600 4
    AGENTX_BENCH=... agentx/agx_run_agg.sh rt24 3600 24

Each ends `AGX_RUN_DONE <name>` with `POINT VALID` from the watcher, the InferenceX-format line (`agx_ix.py`) and the
server-side lines (`results_<name>/agg_point_stats.txt`: decode period, prefill busy share, hand-off costs). Expected
(measured build): c16 TTFT mean 0.813 s, interactivity p50 / p90 61.59 / 44.41, output 471.5 tok/s, 3,891 per
accelerator, decode period 37.6 ms, prefill busy 21.6 %; c8 0.639 s, 71.20 / 53.54, 265.0 tok/s, 2,052, 37.9 ms,
11.2 %. c4 and c24 have no reference. Device memory peak ~22.47 GiB (`pd/hbm_snap.sh` during the run).

## 8. Report and package

Report the rev, the package hashes, the start proof and the results; they go into the placeholders of
`tools/dsv41/README.md` ("Re-test from a clean clone of this branch" under the aggregated section) and a summary file
`verify/results/sdk234_agg/retest_clean.txt`. Optional submission package (not uploaded):
`SUBMITTER=... TEAM=... AGX_PY=<harness venv python> agentx/pkg_agg.sh <stage dir> <gsm8k> <mmlu> <aime> rt8:8 rt16:16`.
Stop the server with `pd/pd_remote.sh prefill "bash $T/sglang-neuron/tools/dsv41/pd/stop_pd_node.sh all"`.
Nothing outside `$T`, the compile cache directory and new log files was changed.
