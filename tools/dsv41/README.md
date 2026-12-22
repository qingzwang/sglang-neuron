# DeepSeek-V4.1-Flash on Trn2: 1 prefill + 1 decode node (SGLang-neuron PD)

DeepSeek-V4.1-Flash served by SGLang-neuron on two trn2.48xlarge, prefill / decode disaggregated: one prefill node and
one decode node, 64 ranks each (16 chips x 4 logical cores, LNC2), 1M-token context, KV hand-off over NIXL LIBFABRIC /
EFA. This directory holds the tools; the model code is under `sglang_neuron/models/dsv41`:

| package | what | release |
|---|---|---|
| `dsv41gk` | decode giga kernel (GK): 16 slots, 8 verify rows a slot, DSPARK drafter in the engine, device Engram, FP8 attention weights, on-device conversion of pushed FP8 KV records | `cand_1208` |
| `dsv41cp` | prefill engine on the TP4 x CP16 layout (its stores are SGLang's pool pages): ENC2 encoder, split decoder tail, batched finals, FP8 KV records | `cp_split11` |
| `dsv41pf` | the prefill's layer code, NKI kernels, weights and program runner (`dsv41cp` builds on it) | `cp_split11` |
| `dsv41serve` | SGLang-neuron model package: decode worker, prefill host, P3 device push (`xfer_p3`), slot quarantine, scheduling | as served with the above |

The four are top-level Python packages (they import each other as `dsv41cp`, `dsv41gk`, ...): the launch scripts put
`sglang_neuron/models/dsv41` on `PYTHONPATH`, and the catalog entry `DeepseekV41ForCausalLM`
(`sglang_neuron/models/catalog.py`) names `dsv41serve`.

What was kept, dropped and measured: [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md).

The same model also runs on ONE node, prefill and decode on the same 64 ranks: "Aggregated one-node deployment"
below (higher throughput per accelerator, lower interactivity).

## Layout of this directory

| path | content |
|---|---|
| `pd/` | start / stop the pair: `fresh_pd.sh` (driver), the aggregated one-node server `fresh_agg.sh` / `serve_agg.sh` / `start_node.sh agg`, `serve_pd.sh` / `start_node.sh` / `stop_pd_node.sh` (on a node), `pd_remote.sh` (ssh or SSM runner), stall watcher and hang capture, `build_stores.sh`, `build_token_map.sh`, `pd.env.example` |
| `tests_cp/` | prefill engine gates on one node (64 ranks): `gate_devbox.sh`, `run_devbox.sh`, the tests |
| `tests/` | CPU unit tests of the hand-off plans and host glue; PD request generators and checks (`pd_requests.py`, `check_probes.py`, `pd_soak.py`, `push_oracle.py`), the FP8 record codec reference (`kvfp8_ref.py`); the aggregated server's hand-off, FP8-kernel and windowed-conversion checks (`agg_*.py`, `run_onecore.sh`) |
| `evals/` | GSM8K / MMLU-Pro / AIME through the PD front end (`evals_pd.sh`), of the aggregated server (`evals_agg.sh`) and the comparison tools |
| `agentx/` | AgentX point at c16 (`agx_run.sh`), the aggregated point (`agx_run_agg.sh`, `agx_watch_agg.sh`, `agg_point_stats.py`, `point_agg.env.template`) and its submission package (`pkg_agg.sh`, `make_meta_agg.py`, `slim_sm.py`), the InferenceX-format report (`agx_ix.py`), TTFT split (`req_split.py`) |
| `verify/` | install a clean checkout into a fresh directory, file manifest, host checks, the release-defaults check, `PD_RETEST.md` (deploying and re-testing a clean checkout on the pair), `AGG_RETEST.md` (the same for the aggregated one-node server) |
| `ref/` | `kernel.py`: pure-torch drop-in for the checkpoint's `inference/kernel.py` (the engines' host reference code imports it); `ref_pf.py`: the CPU reference of the prefill hand-off that makes the gate prompts' reference outputs |

## Prerequisites (not in this repository)

Nothing weight-derived is in the repository or may be copied off a node: stores, Engram tables, the token map,
reference activations and compile caches are built on each node.

- Two trn2.48xlarge in one placement with EFA between them (16 EFA interfaces each; `tools/hy4/pd/MANUAL.md` describes
  the instance and EFA setup, which is the same), instance store mounted at the same path on both nodes. Host `vm.max_map_count` well above
  65530 on the prefill node (glibc mmap thresholds), root for the C-state switch in `serve_pd.sh`.
- A Neuron SDK venv and an environment script that puts it on `PATH` and sets `SGLANG_PLATFORM=neuron`
  (`NEURON_ENV`). Two SDKs are supported by the same checkout:
  - SDK 2.33: torch-neuronx 2.14.0, NKI 0.7 (the release was built and measured on it);
  - SDK 2.34: torch-neuronx 2.14.3.1, neuronx-cc 2.29, NKI 0.8, runtime 2.36. The platform's executor-cache /
    direct-submit / output-buffer patches pin the torch-neuronx functions they wrap; the first commit of this branch
    lists the hashes of both builds (`sglang_neuron/backend/*`, `release/neuron_sdk.toml`).
  On either SDK the venv needs, beyond the SDK's own packages: `torch==2.14.0` in the CUDA 13 build (`2.14.0+cu130`)
  with its `nvidia-*` / `cuda-*` wheels - the NIXL hand-off hook is selected from `torch.version.cuda`, which is
  `None` on the SDK image's `+cpu` torch, and the prefill server then fails at start; `triton==3.8.0` (SGLang imports
  it at module level); `py-spy` (optional: the hang-capture scripts). No second nkilib is needed on SDK 2.34: both
  roles take the kernel library from `NKILIB_SRC` (next item), not from the SDK's bundled copy.
- SGLang at the revision the platform patches are pinned to (`sglang_neuron/sglang_patches/upstream_pins.json`; the
  release ran `43881a719e`), as `SGLANG_SRC`; the NIXL python overlay (`tools/build_nixl.sh`), as `NIXL_OVERLAY`;
  `deepseek-recipe` installed into `<role root>/env/recipe_pkg` (`pip install --no-deps --target ... deepseek-recipe`).
- The one kernel library the engines import and this repository does not carry: the public NKI kernel library
  (github.com/aws-neuron/nki-library, Apache-2.0) at a pinned commit, with this branch's patch to one of its files.
  `third_party/fetch_nkilib.sh <dir>` clones it, applies `third_party/nkilib_dsv41.patch`, verifies the patched
  file's checksum and prints `NKILIB_OK <dir>/src/nkilib_src ...`; that directory is `NKILIB_SRC` in `pd.env`, for
  both roles (it goes on `PYTHONPATH` ahead of the nkilib an SDK bundles, so both roles and every SDK use the same
  library). It is installed, not copied into this repository. What is used from it: `dsv41gk/nk.py` lists every
  decode name; the prefill uses `nkilib.core.moe.moe_cte` (shard-on-I blockwise helpers) and three utilities.
  See "Port onto the public nki-library".
- Node-local data, each named by a variable of `pd.env` (the engines have no built-in paths: every location is read
  from the environment through each package's `paths.py`, and an unset variable raises an error that names it):
  - `MODEL_DIR`: the checkpoint (the engines also accept `DSV41_MODEL`; the scripts export both);
  - `DSV41_HF_INFERENCE`: the checkpoint repository's `inference/` directory (its `config.json`, `model.py`,
    `engram.py`); the chat template `hf/chat_template.jinja` of the same repository under each role's run directory
    (`$PF_ROOT/hf/`, `$DEC_ROOT/hf/`);
  - `DSV41_REF`: a directory holding `kernel.py` (`tools/dsv41/ref` itself, or a copy);
  - `DSV41_STORE`: the decode's weight stores (`attn`, `attn_fp8`, `moe`, `dspark`, and `moe_ts`, the TP-sliced
    routed-expert store of the touched-only experts: "Decode v2"): `pd/build_stores.sh`, ~30 min, ~1.1 TB (`moe_ts`
    alone 17-19 min, 544 GB). Both roles read the variable (the prefill needs it set, not the stores);
  - prefill: `DSV41CP_ENGRAM_TOKEN_MAP`, the Engram token map (`pd/build_token_map.sh`, ~1 min, tokenizer-derived:
    129280 entries, compressed vocabulary 99092; when the variable is unset the engine reads
    `$DSV41_STORE/engram_token_map.npy`), and `DSV41PF_WCACHE`, the engine's weight cache directory (built from the
    checkpoint at the first start).
- Importing the engines needs these variables (the values are read at import; the paths need not exist then). Without
  `MODEL_DIR` / `DSV41_MODEL`, `DSV41_STORE`, `DSV41_HF_INFERENCE` these modules raise at import, and everything that
  imports them: `dsv41gk.{host, engram_dev, loaders, store_attn, store_moe}`, `dsv41cp._gk.{host, engram_dev}`,
  `dsv41cp.mlp`, `dsv41pf.{weights, host}`, `dsv41serve.shim`. `source tools/dsv41/pd/node_env.sh <role>` sets them
  from `pd.env`; the CPU unit tests under `tests/` need none. Read when used, not at import: `DSV41_REF`,
  `DSV41PF_CACHE`, `DSV41PF_WCACHE`, `DSV41_PF_HANG_DIR`, `DSV41_PF_REPLAY_DIR` (`serve_pd.sh` sets the last three
  and the caches), `DSV41PF_TAIL_DUMP` (a debug dump, only with `DSV41PF_TAIL_CHECK`).
- For the tests: the eval data (`EVALDATA`), the AgentX harness with its pinned InferenceX client (`AGENTX_BENCH`),
  and the test data directory `DSV41_TESTDATA` (node-local, not in the repository), holding:
  - `long.txt`: the long test text the one-node tests cut their prompts from (boundary suite, finals, colds, stress).
    The release gates used a 408 KB file assembled from the checkpoint repository's own documentation and source text
    (its model card first); the tests repeat the text to reach the prompt length they need, so any text of some
    hundred KB serves. A different file gives self-consistent gates; a bitwise comparison against existing
    dumps (`REF_WDIR`) needs the very file those dumps were made with, copied from the machine that made them;
  - `refout/full/<name>_t0.pt`, `<name>_t128.pt`: the CPU reference outputs of the 16 gate prompts that
    `tests_cp/dev_full.py` reports against (`--ref-dir`). Weight-derived: never in the repository or off the node.
    They are generated on the node by `ref/ref_pf.py` (the checkpoint's `inference/model.py` on the CPU with
    `ref/kernel.py`; `python -I ref/ref_pf.py --model $MODEL_DIR --inference $DSV41_HF_INFERENCE --prompts <prompts.json>
    --out-dir $DSV41_TESTDATA/refout/full --tails 0,128`; hours for the long prompts). The prompt list (names and
    ids / messages of fr, qa, code, r301, r1501, p7 ... agx20k, aime24 / 28 / 29, long20k) is a node-local JSON in
    the format the script's header describes. The reference is not bit-reproducible across reruns (thread count
    changes near-ties), so cosines against it are tripwires; the bitwise gate is dump against dump;
  - `agx_corpus.txt`: the text corpus of the PD request generators (`tests/pd_requests.py`, `fp8_dump_reqs.py`,
    `pd_soak.py`), made by `tests/agx_corpus.py` in the AgentX client's environment.

## Deploy and start the pair

1. Put this checkout at the SAME path on both nodes (`verify/install_clean.sh` does it from a checkout or a bundle and
   verifies the files). The compiled-program cache keys include source paths: a cache compiled from another path
   misses every program.
2. Copy `pd/pd.env.example` to `pd/pd.env` on the driver and on both nodes; set `PREFILL_IP`, `DECODE_IP`, the remote
   runner (`PD_REMOTE=ssh` with its hosts, or `ssm` with `PD_SSM_REGION` and the instance ids), `DSV41_REPO`, and check every path. The scripts
   have no built-in paths: each reads `pd.env` through `pd/load_env.sh` (every assignment exported, so the engines see
   them; `pd.env` wins over the calling environment for what it assigns, except a caller's `PD_REMOTE` and the `K=V`
   arguments of `start_node.sh`: `pd/load_env.sh`'s header) and stops with `PD_ENV_FAILED` when the file does not source
   cleanly or a setting it needs is missing or still a `<placeholder>`.
3. Once per node: the prerequisites above (`pd/build_stores.sh` on the decode node, `pd/build_token_map.sh` on the
   prefill node).
4. From the driver: `pd/fresh_pd.sh <tag>` (stop, 80 s, start prefill + decode, balancer on the decode node `:8000`,
   three warm-up requests, the stall watcher). It ends with `FRESH_PD_READY <tag>`. `AL=3.51` gives the AgentX
   golden-AL synthetic acceptance on the decode; the default is real acceptance.
   - First start from an empty compile cache: every program compiles (prefill: cp_split10 took ~14 min for 52 NEFFs,
     cp_split11 compiles without module reuse and is expected to take 15-30 min; the decode's GK kernels likewise
     once). Later starts: prefill warm-up 490-520 s, decode ~240 s.
   - Expected at READY: prefill HBM about 21.2-21.4 GiB of 24 a logical core with HiCache attached.
5. `pd/stop_pd.sh all` stops the pair (SIGTERM, 60 s, SIGKILL, verified). Wait 80 s before the next start.

Requests go to the balancer: `http://$DECODE_IP:8000/v1/chat/completions`, model `deepseek-ai/DeepSeek-V4.1-Flash`.

On a node by hand: `pd/start_node.sh prefill|decode|balancer <name> [K=V ...]` (detached, logs under the role root),
`pd/stop_pd_node.sh`.

## Release switches

The release configuration is the default of this checkout: no switch has to be passed. The values the release ran
with are the code defaults (`verify/release_defaults.py` lists each one with the default the release source had, and
checks that this is the only difference from the release sources). Each stays an environment switch; setting it to
the old value gives the old path.

| switch (code default = release value) | meaning |
|---|---|
| `DSV41CP_ENC2=1` | ENC2 encoder: 3 NEFFs / 4 executions a sub-chunk, embedding + Engram on device; implies the small-row finals |
| `DSV41CP_TAIL_SPLIT=0` | 4-layer decoder-tail programs for L24-39 (this branch; the releases ran `1`, one program a layer: "Fewer prefill programs a call") |
| `DSV41CP_BATCH_FINALS=1` | two waiting requests' finals in one engine call |
| `DSV41CP_KV8=ci`, `DSV41CP_KV8_READ8=1`, `DSV41CP_KV8_CHECK_EVERY=256` | FP8 records for the compressed KV and index keys, record readers, writer self-check every 256th call |
| `DSV41CP_WINHEAD=1`, `DSV41CP_WINHEAD_EARLY=1` | rank 0 produces the 136-row window head; no bf16 window pages in the push |
| `DSV41CP_FENCE=0` | no program-switch fence (branch `dsv41-trn2-pd-clean`; the releases ran `enc`: "Workarounds removed") |
| `DSV41CP_CMASK_ONCE=1` | candidate mask built once (cp_split11) |
| `DSV41PF_BL_SPLIT=1` | split MoE block-list scatter (cp_split11) |
| `DSV41PF_BL_ORDER=all` | the MoE block list is ordered after the dispatch all-gather (not a release switch: added on this branch, see "SDK 2.34: collectives stall and the ordering fix"; `tail`, `0` = other values) |
| `DSV41PF_NO_MODULE_REUSE=1` | neuronx-cc `--layer-unroll-factor=0`, the encoder stall fix (cp_split11) |
| `DSV41PF_{HC,FRONT,SHARED,QB,OPATH,ROUTE,FFN_ACTQ,IFRONT}_NKI=1`, `DSV41PF_MOE_NOPAD=1` | the NKI kernel set of the prefill layers |
| `DSV41PF_MOE_W8MIX=1` | fp8 routed-expert weights to the PE (lossless) |
| `DSV41CP_STUB=0` | the real engine (every test and the server set it) |
| `DSV41_PF_ENGINE=cp`, `DSV41_XFER_DEVICE=1`, `DSV41_XFER_FP8=1` | prefill role on `dsv41cp`; device-to-device push; FP8 records into the decode's `kv_stage` (converted on device at admit) |
| `DSV41_PF_AGE_PASSES=250`, `DSV41CP_DEFER_WARM=1` | prefill scheduler aging under shortest-prefill-first; warm-up after the stores are built |
| `DSV41_ATTN_FP8=1`, `DSV41_EMIT_LOGITS=1`, `DSV41_ENGRAM=device` | decode: FP8 attention weights (W8A16), the logit shard for top-k / top-p requests, device Engram |
| `DSV41_MHC_ROWSPLIT=1`, `DSV41_IDX_LG_STRIDED=1`, `DSV41_IDX_QWIDE=1` | decode (this branch, "Decode step"): mHC streams row-split across the LNC2 pair, strided lane-gather copies, index query quant on 128 partitions; bit-identical |
| `DSV41_LATE_DRAFTS=1` | decode (this branch): the drafter's drafts are read at the next step (before any admit / release), not inside the step; token-identical |
| `DSV41_IDX_CAND_COMPACT=1`, `DSV41_IDX_CAND_FP32=1` | decode (this branch): index layers 24-36 score only layer 20's candidate keys, on every slot, top-512 cut on FP32 scores; not bitwise (`0` restores the full-length scan) |
| `DSV41_IDX_ROW8=1` (`DSV41_IDX_ROW8_UT=2`) | decode (this branch, "Decode step"): the full-length scan of the index source layers (2 / 8 / 14 / 20) with the 8 rows on 8 partitions, one score write a lane tile, 8 sub-chunks a loop iteration; bitwise (`0` restores the per-group scan loop) |
| `DSV41_MOE_SPARSE=1`, `DSV41_MOE_SIZES=agx`, `DSV41_ATTN_NOAQ=1`, `DSV41_ATTN_ROWLANE=1`, `DSV41_QUEUE_DEPTH=2` | decode (branch `dsv41-trn2-pd-decode-v2`, "Decode v2"): touched-only routed experts with the overflow region (needs the TP-sliced store), W8A16 attention activations, rows over lanes, queued launches under synthetic acceptance (with `TORCH_NEURONX_ENABLE_STREAMS=1`, set by `pd/serve_pd.sh`); not bitwise (accepted on the evals) |

Already the release value in the release sources (unchanged): `DSV41CP_BOUNDED_REPLAY=1`, `DSV41CP_BOUNDED_TAIL=1`,
`DSV41CP_EG_PREFETCH=1`, `DSV41CP_TAIL_RT=1`, `DSV41CP_SINGLE=1`, `DSV41CP_MAXP=1048576`, `DSV41CP_KV8_REC=1`,
`DSV41PF_SYNC_PROGRAMS=0`, `DSV41PF_MOE_RS=fp32`, `DSV41_PF_HINT=1` (a no-op under ENC2), `DSV41_FUSED=0`,
`DSV41_FENCE=0`, `DSV41_XFER_WINHEAD` (follows `DSV41_XFER_FP8`).

Deployment settings, set by `pd/serve_pd.sh` (its header lists them; override in the environment): context 1048576,
page 512, sampler `topk_topp`, no auto-truncate, HiCache ratio 8 write-through, prefill policy
shortest-prefill-first, `NEURON_RT_EXEC_TIMEOUT=120`, `DSV41PF_TRACE=1`, `DSV41PF_MAXP=1114112`, the prefill warm-up
lengths, glibc `MALLOC_MMAP_THRESHOLD_` / `MALLOC_TRIM_THRESHOLD_` on the prefill, deep CPU idle states off.
`DSV41_SYNTHETIC_AL` (decode) is the benchmark-only golden acceptance length (AgentX 3.51).

Profiling only, not the serving default: `DSV41CP_ENC2=0` runs the older 11-program encoder with the host Engram rows
(and the prefetch hint path of the serving glue). It is kept because the Neuron device profiler does not fit in HBM
beside ENC2's resident Engram shards; every device profile of the prefill was taken in that configuration
(`tests_cp/prof_final.py` with `INSPECT_RANK0=1` or `PROF_NRT_DIR`).

Debug and experiment switches of the release sources are left as they are (off by default); the optimisation log
names the parked ones.

## Tests

Host (no NeuronCore, a few minutes):

    source tools/dsv41/pd/node_env.sh prefill && python tools/dsv41/verify/host_check.py

One node, 64 ranks (`tests_cp/`, the prefill engine; ~1 h warm): `tests_cp/gate_devbox.sh` runs the release gates:
16-prompt bitwise against a reference build's dumps (`REF_WDIR`), the boundary suite, cached finals at 2K / 105K / 1M,
a 105K cold, 300 dense colds. `tests_cp/run_devbox.sh <tag> "<script args>"` runs one test. Settings (`pd.env`):
`DEVPF` (run directory and this checkout's compile cache), `DSV41PF_WCACHE`, `MODEL_DIR` and the prefill paths of
`node_env.sh`. A run waits for the NeuronCores to be free, at most `HOLDERS_WAIT_S` seconds (3600), then fails naming
the holding pids; `HOLDERS_IGNORE="pid pid ..."` lists unrelated idle processes that keep `/dev/neuron*` open and are
not to be waited for.

PD pair (from the driver, after `fresh_pd.sh`):
- probes: `tests/pd_soak.py` records identity probes during a soak; `tests/check_probes.py <probe log> --url ...`
  re-sends them on cold servers (cp_split10: first word 16/16, exact text 8/16);
- `tests/fp8_dump_reqs.py` (smoke: short, odd ~5K, ~100K cold and its next turn, 300K);
  `tests/pd_requests.py --mode dense --n 150` (150 back-to-back ~100K colds, one 1M cold and its cached next turn);
  `--mode dump` with `DSV41CP_DUMP_PUSH` / `DSV41_DUMP_SLOT` on, then `tests/push_oracle.py` (pushed rows bitwise);
  both need a text corpus, `tests/agx_corpus.py` builds one in the AgentX client's venv;
- accuracy: `evals/evals_pd.sh <outdir>` on a pair with real acceptance (`AL=0`);
- AgentX: `agentx/agx_run.sh <name> 3600 16` (fresh pair with `AL=3.51`, the point file from
  `agentx/point_pd.env.template`, the watcher that voids a point on a prefill restart or decode traceback), then the
  InferenceX-format line of `agentx/agx_ix.py`. The release was measured at c16 only.

## Expected numbers

### One node: the gate of this checkout (2026-12-09)

Rev `bdf4fe1` (the model code of this branch), installed with `verify/install_clean.sh` into a fresh directory, fresh
compile cache, no engine switch in the environment (`tests_cp/gate_devbox.sh`):

| stage | result |
|---|---|
| 16 gate prompts, window dumps | bitwise 16/16 against the cp_split11 release build's dumps |
| boundary suite | 24/24 PASS |
| cached finals 2K / 105K / 1M | 0.270 / 0.291 / 0.506 s |
| 105K cold | 3.610 s |
| 300 dense ~100K colds | 300/300, no runtime hang report |
| build proofs | 56/56 engine compile commands carry `--layer-unroll-factor=0`; ENC2 and the `enc` fence in the log; the cand_mask, tail_cand_m_rt, block_list_split and idx_fp8_into kernels in the fresh NKI cache; every module loaded from the install |

### One node: this branch (public nki-library only), 2026-12-10, SDK 2.33

Rev `ff50ee0` (the model code of this branch), installed with `verify/install_clean.sh` into a fresh directory;
`NKILIB_SRC` = the checkout made by `third_party/fetch_nkilib.sh`; no `hy4gk` / `hy4pf` / patched-library tree and
no second nkilib on any path (a start-up hook in every test process recorded `sys.path` and the loaded modules:
1,093 prefill and 144 decode processes, none with a `hy4gk` / `hy4pf` / `kaena` / second-nkilib path or module,
every nkilib module from `NKILIB_SRC`); fresh compile caches; no engine switch in the environment. The same
checkout was fetched once more straight from GitHub by the script: identical tree.

Prefill (`tests_cp/gate_devbox.sh`):

| stage | result |
|---|---|
| 16 gate prompts, window dumps | bitwise 16/16 against the cp_split11 release build's dumps (logits, win_head, win_tail, dspark_win); first token = reference 16/16 |
| boundary suite | 24/24 PASS |
| cached finals 2K / 105K / 1M | 0.273 / 0.287 / 0.503 s (the release checkout on this machine, 12-09: 0.270-0.272 / 0.291 / 0.506) |
| 105K cold | 3.614 s (release: 3.610) |
| 300 dense ~100K colds | 300/300, no runtime hang report; per-cold median / p90 3.36 / 3.55 s (release: 3.35 / 3.55) |

Decode (64 local ranks, the GK core: 16 chat prompts greedy with real acceptance at context 1M; then synthetic
acceptance length 3.51 hand-offs of 16K and 1M positions, 24 steps), this branch against the release branch
`dsv41-trn2-pd` (rev 530912e with its non-public trees) on the same machine:

| | release 530912e | this branch |
|---|---|---|
| 16 prompts: committed tokens, acceptance per slot | - | identical to the release 16/16 (mean acceptance length 3.111, 37 steps, both; lane-gather detector 0) |
| target program / step, 16K | 47.4 / 55.6 ms | 46.6 / 55.9 ms (a second run from a git worktree: 47.8 / 57.2) |
| target program / step, 1M | 57.9 / 64.3 ms | 57.9 / 65.2 ms (second run: 58.5 / 65.4) |
| compiled programs (10 NEFFs) | - | every engine binary and descriptor (378 `.bin`, 304 `.json`) byte-identical to the release's; only the debug-info members differ (buffer names, source paths) |

The target-program times of the two branches differ by run-to-run noise only (three runs of the same bytes span
46.6-47.8 ms and 57.9-58.5 ms).

### One node: the ordering edge and the fp32 sort on SDK 2.33 (2026-12-10)

Clean installs, fresh compile caches, public dependency only, no engine switch (so `DSV41PF_BL_ORDER=all`). Rev
`af09332` = this branch with the ordering edge; rev `16a72b2` adds the fp32 sort. "before" = rev `ff50ee0`, the table
above.

| | before (ff50ee0) | ordering edge (af09332) | + fp32 sort (16a72b2) |
|---|---|---|---|
| 16 gate prompts against the cp_split11 dumps | bitwise 16/16 | bitwise 16/16 | bitwise 16/16 |
| boundary suite | 24/24 | 24/24 | not re-run (same programs as af09332) |
| cached finals 2K / 105K / 1M | 0.273 / 0.287 / 0.503 s | 0.274 / 0.290 / 0.505 s | 0.275 / 0.288 / 0.502 s |
| 105K cold | 3.614 s | 3.623 s | 3.622 s |
| 16K encoder group programs (`cp_e2grp16384` / `cp_e2g1416384`) | 160.1 / 161.5 ms | 161.9 / 161.3 ms | 159.7 / 160.7 ms |
| 300 dense ~100K colds, median / p90 | 300/300, 3.36 / 3.55 s | 300/300, 3.37 / 3.57 s, no hang report | not re-run |

The edge changes 46 of the 443 compiled programs of the gate on SDK 2.33 (those with the MoE dispatch); outputs stay
bitwise. The fp32 sort changes none: all 76 programs of its run (16 prompts, finals, cold) are byte-identical, debug
info aside, to rev af09332's - torch-neuronx 2.14.3.0 already lowered the int32 sort the same way. Its column is
therefore a second measurement of the same programs, and the two columns show the run-to-run spread (the release
checkout measured 161.3 / 162.5 ms and 3.610 s on this machine).

### One node: the cp_split11 release build

Prefill engine cp_split11, release configuration, 1M context (cp_split10 in parentheses):

| | cp_split11 |
|---|---|
| 16 gate prompts (`dev_full.py --tail 128`, window dumps) | bitwise 16/16 to cp_split10 (logits, win_head, win_tail, dspark_win) |
| cached final, 1,800 new tokens, async median: 2K / 105K / 1M | 0.271 / 0.290 / 0.505 s (0.303 / 0.322 / 0.534) |
| 105K cold | 3.616 s (3.653) |
| 300 dense ~100K colds (`stress_cold.py`) | 300/300, no runtime hang report |
| HBM | ~21.5 GiB a physical core (total; tensors peak ~21.9-22.0), cp_split10's level |
| first start into an empty compile cache (the 16-prompt run's 32 programs) | ~862 s compile + first run, against ~610 s loading from a warm cache |

### PD pair: this checkout (2026-12-09)

Checkout rev `81349cf` (accuracy runs on the install of `91ab9b4`; the model code is identical in both, the
difference is scripts). One prefill node and one decode node, 64 ranks each (16 chips x 4 cores); prefill TP4 x CP16,
decode giga kernel with 16 slots, 1M context. Scripts as committed, no switch passed.

Install and start:

| | |
|---|---|
| install | `verify/install_clean.sh` on both nodes, 178 manifest files verified; package hashes dsv41cp `eb3fae31`, dsv41pf `a209ffb3`, dsv41gk `f0364b81`, dsv41serve `b7597125` |
| first start, empty compile caches | 22.5 min: the prefill compiles 87 programs (warm-up 1188 s), the decode kernels take 196 s; 6 more prefill programs compile at the first use of new shapes |
| warm start | 12 min (prefill warm-up 495 s), 0 new programs |
| HBM | ~21.5 GiB a core |
| runtime timeout | `NEURON_RT_EXEC_TIMEOUT=120`, set by `pd/serve_pd.sh` |

Equality with the release working tree: 16 fixed probe prompts answered with identical output texts (16/16) by this
pair and by a pair started from the release working tree; on one node the 16 gate prompts are bitwise and the
boundary suite is 24/24 (above).

Stability: 150/150 back-to-back ~100K-token cold requests (p50 4.09 s); one ~1M-token cold request and its cached next
turn (prefill final call 1.027 s / 0.515 s); no runtime hang report and no prefill restart during the evals and the
AgentX hour.

Accuracy (real acceptance; the method and datasets of the earlier releases):

| | this checkout | previous release (cp_split10 + cand_1208) |
|---|---|---|
| GSM8K | 97.04 | 96.89 |
| MMLU-Pro | 85.40 | 85.70 |
| AIME 2025 greedy | 56.67 and 66.67 (two runs on the same pair) | 66.67 |
| AIME x8 at T 0.9 | 70.00 / 72.50 / 75.00, pooled 72.50 | pooled 72.64 |

The two greedy AIME runs differ because a greedy output is a function of the decode slot a request lands in, so long
generations vary from run to run at concurrency 16: 3 of the 30 items changed outcome, while short generations were
text-identical. The difference on AIME x8 against the previous release is -0.14 (problem-bootstrap 95% CI
[-2.92, +2.78]).

AgentX, concurrency 16, 1 h, golden acceptance length 3.51, 0 errors in 1668 requests (InferenceX aggregated result):

| | this checkout |
|---|---|
| TTFT mean / p50 / p90 / p95 | 1.252 / 1.113 / 2.192 / 2.899 s |
| full-response interactivity p50 / p90 | 56.29 / 48.78 tok/s/user |
| TPOT p50 / p90 | 17.8 / 20.5 ms |
| output throughput | 455.5 tok/s |
| total throughput per accelerator | 1855 tok/s (32 accelerators counted) |
| prefill final call, cached turns of <= 2048 new tokens, p50 / p90 | 0.276 / 0.325 s |
| decode step | 56.9 ms |

### PD pair on SDK 2.34: results of this branch (2026-12-10 / 12-11)

Configuration: clean checkout of rev `a057628` on both nodes (`verify/install_clean.sh`, 183 manifest files; package
hashes dsv41cp `336ee2f5`, dsv41pf `47662b09`, dsv41gk `0e633896`, dsv41serve `b7597125`); DLAMI Neuron SDK 2.34.0
(neuronx-cc 2.29.16866, nki 0.8.0, torch-neuronx 2.14.3.1, runtime 2.36.8); the public nki-library at its pin with
this branch's patch (`NKILIB_OK ... patched`), no other kernel library; release defaults (no switch passed), FP8
KV; fresh compile caches. The summary lines the numbers below are copied from are in `verify/results/sdk234/`.

Accuracy, pair `a57r1` (real acceptance; `results/sdk234/evals_a57r1.txt`):

| | SDK 2.34, this branch (a057628) | SDK 2.33, rev 81349cf (the table above) |
|---|---|---|
| GSM8K | 96.82 | 97.04 |
| MMLU-Pro | 85.70 | 85.40 |
| AIME 2025 greedy | 66.67 | 56.67 and 66.67 |
| AIME x8 at T 0.9 | 77.50 / 74.58 / 71.25, pooled 74.44 | 70.00 / 72.50 / 75.00, pooled 72.50 |

All four are within run noise of the SDK 2.33 results (the note under the SDK 2.33 table on greedy AIME and the x8
confidence interval applies here too).

AgentX, concurrency 16, 1 h, golden acceptance length 3.51 (InferenceX aggregated results):

| | run `a57agx` (a057628, clean checkout) | run `p234agx3` (the hour before, same programs) | SDK 2.33 (above) |
|---|---|---|---|
| requests profiled / total, errors | 1,717 / 1,894, 0 errors | 1,712 / 1,889, 0 errors | 1,668, 0 errors |
| TTFT mean / p50 / p90 / p95 | 1.132 / 0.892 / 2.070 / 2.531 s | 1.210 / 1.036 / 2.129 / 2.726 s | 1.252 / 1.113 / 2.192 / 2.899 s |
| full-response interactivity p50 / p90 | 56.22 / 49.12 tok/s/user | 56.26 / 48.76 | 56.29 / 48.78 |
| TPOT p50 / p90 | 17.8 / 20.4 ms | 17.8 / 20.5 ms | 17.8 / 20.5 ms |
| end-to-end latency p50 / p90 | 6.78 / 41.09 s | 6.82 / 40.84 s | - |
| output throughput | 459.8 tok/s | 460.7 tok/s | 455.5 tok/s |
| per accelerator, total / output | 1890 / 14.37 tok/s | 1893 / 14.40 tok/s | 1855 tok/s total |

`p234agx3` ran the day before on the tree that became this branch's last two code commits (the port at 3838270 with
the ordering edge and the fp32 sort applied as patches); the compiled programs of the clean checkout are
byte-identical to that run's apart from debug information, so the two hours are two runs of the same code. TTFT p50
is sensitive on this workload: the TTFT distribution is flat between p40 and p60 (0.74-1.24 s), and runs of one
configuration differ by about 0.15 s there (the same workload, cache hit rate and prefill engine time in both hours:
final-call p50 0.281 s in each). Mean and p90 are the numbers to compare.

Stability: 0 stalls in 14,720 prefill engine calls with the ordering edge (four AgentX hours, two eval sets, the
probes; 5,012 of them on the clean checkout: 2,367 in `a57agx`, 2,645 in the probes and evals of `a57r1`), against 3
stalls in about 4,886 calls without it ("SDK 2.34: the three changes"). 16 probe prompts: output texts identical
16/16 to the earlier SDK 2.34 pairs.

Prefill on one node of the pair, SDK 2.34, with all three changes (the 12-10 confirming run on the prefill node):
cached finals 2K / 105K / 1M 0.278 / 0.295 / 0.506 s; 105K cold 3.658 s; `cp_e2grp16384` 158.0 ms (`cp_e2g1416384`
162.6 ms); GATE2 on the 16 gate prompts identical to the SDK 2.34 run without the changes; boundary suite 24/24.

### PD pair on SDK 2.34: the cleanup branch (2026-12-11)

Configuration: clean install of rev `fa77af0` (branch `dsv41-trn2-pd-clean`) on both nodes, 188 manifest files,
package hashes dsv41cp `9f683e0e`, dsv41pf `121597c9`, dsv41gk `0e633896`, dsv41serve `748a606c`; SDK 2.34 as in the
section above; no switch set. Effective environment of a prefill rank (read from a rank process of pair `c2r1`): no
RDH handshake overrides, the execution barrier on, vector-DGE notifications not skipped, the 40 MiB intra-RDH buffer,
8 in-flight executions, i.e. the runtime's defaults; no fence line in the prefill log; 14 launches a cached final.
Summary lines: `verify/results/sdk234_clean/`.

One node (the prefill node, before the pair): GATE2 on the 16 gate prompts identical to the earlier SDK 2.34 runs;
boundary suite 24/24; cached finals 2K / 105K / 1M 0.270 / 0.290 / 0.503 s (the pushed branch on this node: 0.278 /
0.295 / 0.506); 105K cold 3.648 s (3.658); no block-list DMA inside any dispatch all-gather window in the 31 compiled
programs checked; no hang line.

Pair `c2r1`: warm-up clean; 16 probe prompts text-identical 16/16 to the earlier SDK 2.34 pairs.

Accuracy (pairs `c2r1`, and `c2e2` for the last three AIME x8 runs; `results/sdk234_clean/evals_c2r1_c2e2.txt`):

| | cleanup branch (fa77af0) | pushed branch (a057628, above) |
|---|---|---|
| GSM8K | 97.04 | 96.82 |
| MMLU-Pro | 85.60 | 85.70 |
| AIME 2025 greedy | 66.67 | 66.67 |
| AIME x8 at T 0.9 | 71.67 / 69.17 / 71.67 / 71.67 / 74.58 / 69.17, pooled 71.32 (six runs, 1,440 samples) | 77.50 / 74.58 / 71.25, pooled 74.44 (720) |

AIME x8 is about 2 points below the earlier SDK 2.34 builds. Problem-bootstrap differences with 95 % intervals:
-3.12 [-6.04, -0.49] against a057628, -2.01 [-5.42, +1.25] and -1.32 [-4.65, +1.60] against the two builds before
it, -2.15 [-4.35, -0.21] against all nine earlier SDK 2.34 runs pooled: two of the three single-build intervals
include 0, the pooled one does not. No problem that passes in at least half of a057628's samples fails in every run
of this branch. A mechanism was looked for and not found: on one node the prefill hand-off of this branch with
`DSV41CP_TAIL_SPLIT=1` and with `0` is bitwise identical in 20 cases (the 16 gate prompts, a 105K and a 1M cached
final, two multi-turn read-backs; 35 tensors each, including the rank-0 rows of all 28 stores), and the other
removals change no computed value. It is read as sampling variation of a 30-problem set; GSM8K, MMLU-Pro and greedy
AIME do not move.

AgentX, concurrency 16, 1 h each, golden acceptance length 3.51 (InferenceX aggregated results):

| | `c2agx3` | `c2agx4` | pushed branch: `a57agx` / `p234agx3` (above) |
|---|---|---|---|
| requests profiled / total, errors | 1,670 / 1,847, 0 | 1,709 / 1,886, 0 | 1,717 / 1,894 and 1,712 / 1,889, 0 |
| TTFT mean / p50 / p90 / p95 | 1.202 / 1.068 / 2.052 / 2.791 s | 1.242 / 1.123 / 2.183 / 2.651 s | 1.132 / 0.892 / 2.070 / 2.531 and 1.210 / 1.036 / 2.129 / 2.726 s |
| full-response interactivity p50 / p90 | 56.51 / 49.63 tok/s/user | 56.39 / 49.44 | 56.22 / 49.12 and 56.26 / 48.76 |
| TPOT p50 / p90 | 17.7 / 20.1 ms | 17.7 / 20.2 ms | 17.8 / 20.4 and 17.8 / 20.5 ms |
| end-to-end latency p50 / p90 | 6.78 / 41.90 s | 6.88 / 41.19 s | 6.78 / 41.09 and 6.82 / 40.84 s |
| output throughput | 456.6 tok/s | 459.0 tok/s | 459.8 and 460.7 tok/s |
| per accelerator, total / output | 1854 / 14.27 tok/s | 1881 / 14.35 tok/s | 1890 / 14.37 and 1893 / 14.40 tok/s |
| prefill final call p50 / p90 | 0.280 / 0.459 s | 0.280 / 0.461 s | 0.281 / 0.470 s in both hours |
| KV hand-off p50 / p90 | 33.0 / 386.0 ms | 32.9 / 399.3 ms | not recorded for these hours |

The four hours are within the run-to-run spread of this workload (TTFT p50 moves by ~0.15 s between runs of one
configuration: the note above). The prefill final call is not slower (p90 about 10 ms lower).

Stability: 0 stalls in 4,694 prefill engine calls of the two AgentX hours (2,334 + 2,360) and in the two eval
cycles. Two AgentX starts before `c2agx3` did not produce a point, for reasons outside the branch: one start found
the eval pair still exiting, and one pair was killed in warm-up by a stop command of the test driver that the remote
command service delivered late.

### PD pair: TTFT changes (branch `dsv41-trn2-pd-ttft`, SDK 2.34)

Five server-side changes on top of the cleanup branch, each behind a switch that restores the previous behaviour:

| change | where | switch (default) |
|---|---|---|
| a forward's final calls (cached finals, batched pairs) run before its chunk continuation | `dsv41serve/prefill_host_cp.py` `extend` / `_call_order` | `DSV41_PF_FINALS_FIRST` (`1`; `0` = SGLang's batch order) |
| the HTTP server's `/metrics` exposition is built in a worker thread, not on its event loop | `sglang_neuron/sglang_patches/metrics_off_loop.py` | `SGLANG_NEURON_METRICS_ON_LOOP` (unset; `1` = upstream's route), `SGLANG_NEURON_METRICS_CACHE_S` (`1.0`) |
| a final's KV send is queued right after its own engine call, not after the whole forward | `dsv41serve/early_send.py`, called from `prefill_host_cp._final_done` | `DSV41_PF_EARLY_SEND` (`1`; `0` = SGLang's send in `process_batch_result_disagg_prefill`) |
| an early-sent final's radix-cache checkpoint runs after the forward (where SGLang runs it), not before its send | `dsv41serve/early_send.py` | `DSV41_PF_LATE_CHECKPOINT` (`1`; `0` = checkpoint before the send) |
| prefill rank 0's host record (carry, meta) to decode rank 0 is posted and waited for with the room's cache writes | `dsv41serve/xfer_p3.py` `push_room`, `handoff._send_device` | `DSV41_XFER_RECORD_POSTED` (`1`; `0` = each record write waited for in turn) |

The first is a pure reorder of one forward's calls, the same on every rank, so no output can change. Upstream's `/metrics`
builds the whole multi-process exposition (about 3.5 MB, 20K series, 0.35-1 s) synchronously inside its coroutine,
and nothing else runs on that server's loop meanwhile. The harness scrapes both servers continuously, so in an
AgentX hour the prefill server's loop stood still for 606 s and the decode server's for 482 s. Each request that
arrived then waited before its route started, and so did the first token the decode streamed back. The replacement
serves the same registry with byte-identical output.

AgentX, concurrency 16, 1 h, acceptance length 3.51 (InferenceX aggregated results):

| | `t2agx` (both changes) | `t1agx` (finals first) | cleanup branch: `c2agx3` / `c2agx4` / `c2ttft` |
|---|---|---|---|
| TTFT mean / p50 / p90 / p95 | 0.851 / 0.607 / 1.472 / 2.196 s | 1.232 / 1.078 / 2.124 / 2.707 s | 1.202 / 1.068 / 2.052 / 2.791, 1.242 / 1.123 / 2.183 / 2.651, 1.244 / 1.128 / 2.122 / 2.766 s |
| full-response interactivity p50 / p90 | 56.09 / 53.05 tok/s/user | 56.45 / 49.75 | 56.51 / 49.63, 56.39 / 49.44, 56.52 / 50.18 |
| TPOT p50 / p90 | 17.8 / 18.8 ms | 17.7 / 20.1 ms | 17.7 / 20.1, 17.7 / 20.2, 17.7 / 19.9 ms |
| output throughput | 462.5 tok/s | 457.0 tok/s | 456.6, 459.0, 457.6 tok/s |
| prefill final call p50 / p90 | 0.279 / 0.439 s | 0.281 / 0.463 s | 0.280 / 0.459, 0.280 / 0.461, 0.281 / 0.496 s |
| HTTP event-loop stalls > 100 ms, prefill / decode | 11 / 3 | 2,014 / 1,356 | (not measured) |

Both hours had 0 stalls and 0 errors, and the 16 probe texts are identical to the earlier SDK 2.34 runs. Finals first
removed the in-batch wait of cached finals (p90 290 -> 66 ms), but that wait was too rare to move the headline. The
`/metrics` change took route entry from p90 698 to 25 ms and decode first output from p90 659 to 22.5 ms.

**Scrape rate caveat:** these numbers are at the harness's continuous scraping. With a 15-60 s production scrape
interval, upstream's route stops the loop 0.35-1 s per scrape (0.6-7 % of the time): a p99-class delay of up to ~1 s
for requests and streamed tokens, which the change removes. The gain is smaller at p50 / p90 than shown above.

Segment summaries (logging-only stamps): `verify/results/sdk234_ttft/`.

**Early KV send.** SGLang queues a request's last KV send only in `process_batch_result_disagg_prefill`, after
`run_batch` has returned for the whole forward, so a final followed in its forward by a chunk continuation or other
finals waited for them (12 % of rooms, hand-off p90 about 2 s). `early_send.after_final` does the same steps
SGLang does later, in the same order (prefill-finished time, output id, checkpoint, in-flight queue,
`send_kv_chunk(req, last_chunk=True)`, transfer-queue time), and a wrapper drops those requests from that forward's
result. Aborted, discarded, still-bootstrapping, logprob / grammar / sampling-mask requests, the warm-up room and
requests with chunks in flight keep SGLang's path. The decision uses request state only, the same on every rank. The
two SGLang functions it relies on are md5-pinned. What is sent does not change: in t5agx every one of 1,873 rooms was
sent once, and rank 0's bytes per room equal t4agx's for all 257 shared request shapes.

| | `t5agx` (+ early send) | `t4agx` (both changes, stamps) | `t2agx` (both changes) |
|---|---|---|---|
| TTFT mean / p50 / p90 / p95 | 0.827 / 0.604 / 1.381 / 2.164 s | 0.855 / 0.611 / 1.500 / 2.260 s | 0.851 / 0.607 / 1.472 / 2.196 s |
| full-response interactivity p50 / p90 | 56.31 / 52.84 tok/s/user | 56.36 / 52.97 | 56.09 / 53.05 |
| TPOT p50 / p90 | 17.8 / 18.9 ms | 17.7 / 18.9 ms | 17.8 / 18.8 ms |
| e2el p50 / p90 | 6.49 / 41.25 s | 6.43 / 41.38 s | 6.42 / 40.46 s |
| output throughput | 461.7 tok/s | 461.0 tok/s | 462.5 tok/s |

All three hours: 0 stalls, 0 errors. KV hand-off per room, final call end -> the decode has it (ms, p50 / p90):

| piece | `t4agx` | `t5agx` |
|---|---|---|
| room registered -> transfer worker pickup | 12.6 / 380 | 11.2 / 66 |
| pickup -> first NIXL post | 3.4 / 7.1 | 3.5 / 5.9 |
| first -> last post | 6.3 / 17.9 | 6.4 / 18.8 |
| last post -> all writes done | 0.5 / 2.0 | 0.5 / 4.0 |
| writes done -> the decode sees it | 38.5 / 67 | 38.4 / 67 |
| total | 74 / 615 | 69 / 238 |
| total, rooms with other calls after their final in the forward | 1,213 / 2,088 (129 rooms) | 140 / 694 (133 rooms) |

What got slower: the rest of a forward now waits for the final's send. That is the same SGLang work as before (it used to
run after the forward), so total scheduler time does not change. The gap from a final's call end to the next call of its
forward went from p50 2.2 / p90 3.9 ms to 12.7 / 171 ms (max 540 ms, 41 times an hour). The second final of a batched
pair now registers after the first one's send (p50 16 / p90 103 / max 640 ms). Short chunk calls (under 16K tokens)
went from p50 22 to 34 ms, and 16K chunk calls from p50 316 to 321 ms. Long chunked requests are not slower: engine
p50 / p90 527 / 1,182 ms (was 528 / 1,185) and TTFT at the balancer 816 / 4,720 ms (was 839 / 5,156).

Not exercised on the pair, covered by reading only: an abort that lands in the middle of a transfer, and a
decode-side failure on an early-sent room. Both are handled by SGLang's in-flight queue, which the request has already
joined. A failed final (no token) returns before the early send. The plugin never requeues a request after its final
(optimistic prefill is off).

Accuracy from this install through the pair: GSM8K 96.89, MMLU-Pro 85.10. The cleanup branch scored 97.04 / 85.60, and
earlier pair runs range 96.66-97.04 / 84.5-85.7. The 16 probe texts are identical to the earlier SDK 2.34 runs.

**Checkpoint after the forward, host record posted (`t6agx2`).** The after-final cost listed above is SGLang's
`checkpoint_disagg_prefill`, the radix-tree insert and match over the request's whole token sequence: p50 7.7 / p90 47 /
max 691 ms (P 690K), measured; the send itself takes 0.3 ms. It cannot move to another thread (it changes the tree that
every new request is matched against), so the early-sent final now sends first and is checkpointed after the forward,
where SGLang always did it. The host-record change only moves waits: the same writes of the same bytes. It brought no
measurable gain (first -> last post p50 / p90 6.4 / 18.1 ms against 6.4 / 18.8), because the record was never what the
posting cost.

| | `t6agx2` (+ late checkpoint, record posted) | `t5agx` (early send) |
|---|---|---|
| TTFT mean / p50 / p90 / p95 | 0.821 / 0.592 / 1.345 / 2.051 s | 0.827 / 0.604 / 1.381 / 2.164 s |
| full-response interactivity p50 / p90 | 56.32 / 53.03 tok/s/user | 56.31 / 52.84 |
| TPOT p50 / p90 | 17.8 / 18.8 ms | 17.8 / 18.9 ms |
| output throughput | 462.0 tok/s | 461.7 tok/s |
| decode step (GK) mean | 56.65 ms | 56.65 ms |
| hand-off total p50 / p90 | 67 / 180 ms | 69 / 238 ms |
| gap from a final's call end to the next call of its forward p50 / p90 / max | 3.8 / 5.4 / 8 ms | 12.7 / 171 / 540 ms |
| second final of a pair: call end -> registered p50 / p90 / max | 8.7 / 9.2 / 10 ms | 16 / 103 / 640 ms |

Both hours: 0 stalls, 0 errors, every room sent once, and rank 0's bytes per room identical to t4agx and t5agx for every
request shape they share. GSM8K 96.89, MMLU-Pro 85.40 from this install; the 16 probe texts are identical.

What got slower in `t6agx2`: short chunk calls (under 16K tokens) went to p50 40 ms (34 in t5agx, 22 before the early
send). Each of them now runs while a room's transfer is in progress on rank 0, and in t4agx the few that overlapped a
transfer took 34 ms, against 21 ms for the rest. Rooms over 40 MiB take p50 206 ms to transfer when their transfer
overlaps a checkpoint, against 63 ms when it does not (62 of 123 rooms). Both checkpoint and transfer worker are host
Python in the same process. Long cached requests: engine time p50 / p90 531 / 1,196 ms (+1 %), and client TTFT p50
789 ms (771 in t5agx), though p90 fell from 1,946 to 1,789 ms.

What is left of the hand-off: the decode sees a landed transfer at the start of its next step, 39 / 68 ms after the
writes are done. Polling more often cannot shorten that. A request can only start at a step boundary, because the GK
step is one device call over all slots, and that boundary is where the poll already runs. The delay is spread evenly
over one step (56.6 ms). Streaming the first token before admission would put output out before the KV is admitted. So
this branch leaves it as it is.

### PD pair on SDK 2.34: decode v2 (2026-12-18)

Expected of a clean install of branch `dsv41-trn2-pd-decode-v2` with no switch set, the TP-sliced store built
(measured on the pair with the device programs of this checkout; "Decode v2"):

| check | expected |
|---|---|
| decode start | `variant e4 / e8 / e16 ... first queued launch` ~42 / 48 / 56 s; `decode launches queued at depth 2` with AL 3.51, `at depth 1 (FALLBACK: ...)` with real acceptance |
| GSM8K / MMLU-Pro (standard 1,000) / AIME x8 pooled | 96.89 / 85.60 / 74.17 |
| AgentX c16, 3600 s, AL 3.51: TTFT mean / p50 / p90 / p95 | 0.885 / 0.634 / 1.628 / 2.308 s |
| interactivity p50 / p90; TPOT p50 / p90 | 99.31 / 88.93 tok/s/user; 10.1 / 11.2 ms |
| output throughput; decode period a call | 565.4 tok/s; 33.9 ms |
| decode log | 0 experts dropped; non-canonical, BAD_EVENT, lane-gather, out-of-vocabulary 0 |

### PD pair on SDK 2.34: this branch (decode step, 2026-12-12 / 12-13)

Expected of a clean install of this branch with no switch set (measured on the pair with the same code; "Decode step").
The 8-row source scan (12-13) is bitwise, so the accuracy rows are the 12-12 ones; the AgentX rows are the `c8agx` hour:

| check | expected |
|---|---|
| decode start | warm-up passes; lane-gather detector and BAD_EVENT 0 |
| 16 probes | agreement with the scan builds (12/16 text-identical, first word 16/16); text-identical to the R2 hour's install and to the 8-row scan's hour |
| GSM8K / MMLU-Pro (standard 1,000) / AIME x8 pooled | 97.27 / 85.10 / 72.92 (MMLU-Pro spread across releases 84.5-85.8) |
| AgentX c16, 3600 s, AL 3.51: TTFT mean / p50 / p90 / p95 | 0.829 / 0.592 / 1.377 / 2.198 s (p90 1.35-1.50 between hours of one build) |
| interactivity p50 / p90; TPOT p50 / p90 | 65.86 / 62.28 tok/s/user; 15.2 / 16.0 ms |
| output throughput; decode step mean | 483.2 tok/s; 48.98 ms |

### PD pair: the releases

The previous release as measured on the pair, and what was expected of cp_split11 before the run above (it is
bitwise to cp_split10 on the 16 gate prompts):

| | cp_split10 + cand_1208 (measured) | cp_split11 + cand_1208 |
|---|---|---|
| GSM8K / MMLU-Pro / AIME greedy | 96.89 / 85.70 / 66.67 | expected equal within run noise |
| AIME x8 (T 0.9), 3 runs pooled | 72.64 (74.17, 70.00, 73.75) | expected equal within run noise |
| AgentX c16, 3600 s, AL 3.51: TTFT mean / p50 / p90 / p95 | 1.237 / 1.079 / 2.116 / 2.770 s | expected below these |
| interactivity p50 / p90 | 56.26 / 48.45 tok/s/user | |
| TPOT p50 / p90 | 17.8 / 20.6 ms | |
| output throughput | 455.6 tok/s (per GPU total 1855 / output 14.24 tok/s) | |
| prefill final floor p50 | 0.309 s | expected ~0.28 s |
| decode step | 56.9 ms (7.9 slots busy, realized AL 3.50) | same decode |
| cached final at 100K / 1M | 0.364 s / 0.537 s | expected ~0.33 s / ~0.51 s |

## Decode step

Four decode changes on top of the TTFT branch, each behind a switch whose default is the new path (setting the old
value gives the old path):

| change | where | switch (default) | bitwise |
|---|---|---|---|
| R5: the mHC residual streams row-split across the LNC2 pair; the HBM lane gather's copies as one strided DMA per (rank, half); the index query's FP4 fake-quant on 128 partitions | `dsv41gk/dsv41_gk.py`, `indexer.py`, `fq.py` | `DSV41_MHC_ROWSPLIT`, `DSV41_IDX_LG_STRIDED`, `DSV41_IDX_QWIDE` (`1`) | yes (16 probes text-identical) |
| late drafts: the step returns right after the drafter launch; its drafts are read (rank-0 broadcast) at the start of the next step or before any admit / release, so SGLang's work between steps runs under the drafter's device time | `dsv41gk/runtime_core.py` `finish_drafts` | `DSV41_LATE_DRAFTS` (`1`) | yes (the same values reach the same slots; broadcast order unchanged; 16 probes text-identical with the switch on and off) |
| R2: index layers 24 / 28 / 32 / 36 score only layer 20's 2,048 candidate blocks (16,384 keys a row) instead of the masked full-length scan, on every chip and slot (one target program), with the top-512 cut taken on the FP32 scores | `dsv41gk/indexer.py` `idx_select_cand`, `idx_exact.py` | `DSV41_IDX_CAND_COMPACT` (`1`; `0` = the scan), `DSV41_IDX_CAND_FP32` (`1`; `0` = bf16 cut) | no (below) |
| the 8-row source scan: the full-length scan of the index source layers (2 / 8 / 14 ratio 2, 20 the candidate source) with the 8 rows on 8 partitions instead of two 4-row token groups; one score write a lane tile instead of one per (sub-chunk, group); 8 sub-chunks a loop iteration | `dsv41gk/indexer.py` `score_tile8` | `DSV41_IDX_ROW8` (`1`; `0` = the per-group loop), `DSV41_IDX_ROW8_UT` (`2`) | yes (same scores, same selection; 16 probes text-identical; one-node gate token-identical at 16K-1M, mixed and churn states) |

Decode step (GK step, decode log, AgentX c16): 56.65 ms (before) -> 53.76 ms (R5 + late drafts) -> 50.24 ms (+ R2)
-> 48.98 ms (+ the 8-row source scan).

AgentX, concurrency 16, 1 h, acceptance length 3.51 (InferenceX aggregated results; all VALID, 0 stalls):

| | `r2agx2` (R2 + R5 + late drafts) | `g2agx2` / `g2agx` (R5 + late drafts) | `t6agx2` (before) |
|---|---|---|---|
| TTFT mean / p50 / p90 / p95 | 0.836 / 0.596 / 1.490 / 2.277 s | 0.811 / 0.590 / 1.385 / 2.016, 0.831 / 0.596 / 1.497 / 2.158 s | 0.821 / 0.592 / 1.345 / 2.051 s |
| full-response interactivity p50 / p90 | 64.28 / 60.71 tok/s/user | 59.26 / 55.76, 59.24 / 55.90 | 56.32 / 53.03 |
| TPOT p50 / p90 | 15.5 / 16.5 ms | 16.9 / 17.9 ms | 17.8 / 18.8 ms |
| output throughput | 478.6 tok/s | 469.1, 469.9 tok/s | 462.0 tok/s |
| decode step mean / p50 / p90 | 50.24 / 50.4 / 51.2 ms | 53.76 / 54.1 / 56.2, 53.76 / 54.0 / 56.1 ms | 56.65 / 57.1 / 59.2 ms |

Decode step by the longest active context of the step (logging-only stamps, includes ~1.8 ms of residual drafts read):

| longest context | < 128K | 128-256K | 256-512K | 512K-1M |
|---|---|---|---|---|
| R5 + late drafts (`g2agx`) | 48.9 ms | 50.1 | 53.4 | 55.6 |
| + R2 (`r2agx2`) | 48.4 ms | 48.9 | 50.1 | 50.9 |

Where the late drafts save time: the drafter call is asynchronous, the target call is not (it returns after the
program ran). Before, the step waited 3.57 ms for the drafts before SGLang's result processing, streaming, queue polls
and next batch; now 1.2-1.8 ms of that wait is left. About 3 ms a step is spent outside the GK step.

Accuracy through the pair with R2 on: GSM8K 97.27; AIME x8 pooled 72.92 (three runs 72.50 / 70.83 / 75.42); MMLU-Pro
on the standard 1,000 questions **85.10 with R2 against 85.80 without in the same runs** (the acceptance set; its
spread across releases is 84.5-85.8). On a 4,000-question diagnostic set (the 1,000 plus 3,000 further MMLU-Pro test
questions, seed 1; a diagnostic, not an acceptance number), paired on the same install and day: 85.62 with R2 against
85.40 without, +0.22 points [-0.38, +0.83], 72 right->wrong / 81 wrong->right, McNemar p 0.52; two runs without R2
differ in 13-23 answers. R2 changes about 4 % of the answers in both directions and nothing on balance. R5 and the
late drafts are token-identical (16 probes; GSM8K 96.97, MMLU-Pro 85.80). Summaries: `verify/results/sdk234_decode/`.

Why R2 is not bitwise: its candidates are exactly the keys the scan's mask leaves alive, so it selects the scan's set
up to the cut, but (a) past 512 keys a row the cut can take other keys of the tie class (the FP32 cut is the exact
top-512 of the device's FP32 scores and changes 1-5 keys at the cut against the scan's bf16 ranking), and (b) the 512
slots come out in another order, which changes the attention's fp32 summation order; the model's FP8 / FP4
fake-quant stages amplify a one-ulp difference to percent level within two to three stages. Control: the scan's own
selection attended in a permuted slot order diverges at least as much (greedy, 16 chat prompts: 2/16 continuations
kept with all layers permuted, 7/16 with layers 24-39 permuted, 7/16 with R2).

Tried and parked: the fused single-call step (`DSV41_FUSED=1`: out-of-vocab tokens from its device-built verify rows
on the current build; not gated since 12-04); touched-only routed experts on a TP-sliced store (R4: no gain at c16 in that form; the selected-slot form is in "Decode v2");
a two-variant R2 (the candidate program only for slots past 16K keys): chips that run different target programs in
one call do not meet in the world collectives - the decode returned out-of-vocab tokens or stalled (execution
timeout) on its first short request.

### The 8-row source scan (`DSV41_IDX_ROW8`, 2026-12-13)

What is left of the scan after R2 is the full-length scoring in the four index source layers (2 / 8 / 14 / 20); it
is the context slope of the target program. The old loop scored the 8 rows as two 4-row token groups and wrote each
group's scores of each 512-key sub-chunk with its own runtime-offset DMA. Now the two groups' head sums accumulate
into one [8, 512] tile (each group's stationary is zero in the other group's columns: the same products in the same
order plus exact zeros), the length mask / block maximum / cast run once a sub-chunk, a lane tile's scores leave in
one DMA (8 -> 1 a ratio-1 tile, 4 -> 1 a ratio-2 tile), and an iteration carries twice the tiles. Same scores, same
lane buffers, same top-k: bitwise. Through the pair with the switch set (pair `c8r1`): warm-up passes, lane-gather
detector and BAD_EVENT 0, 16 probes 16/16 text-identical to the build without it, GSM8K 97.27 (97.27 without).

AgentX, concurrency 16, 1 h, acceptance length 3.51 (both VALID, 0 stalls, 0 errors):

| | `c8agx` (+ the 8-row source scan) | `r2agx2` (R2 + R5 + late drafts) |
|---|---|---|
| TTFT mean / p50 / p90 / p95 | 0.829 / 0.592 / 1.377 / 2.198 s | 0.836 / 0.596 / 1.490 / 2.277 s |
| full-response interactivity p50 / p90 | 65.86 / 62.28 tok/s/user | 64.28 / 60.71 |
| TPOT p50 / p90 | 15.2 / 16.0 ms | 15.5 / 16.5 ms |
| e2e latency p50 / p90 | 5.71 / 35.72 s | 5.83 / 37.18 s |
| output throughput (per GPU total) | 483.2 tok/s (2042) | 478.6 tok/s (2008) |
| decode step mean / p50 / p90 | 48.98 / 49.1 / 49.5 ms | 50.24 / 50.4 / 51.2 ms |
| loop period / GK step / outside the step (stamps) | 52.04 / 48.96 / 3.08 ms | 53.21 / 50.22 / 2.99 ms |
| target call inside the step (stamps) | 46.88 ms | 48.18 ms |

Decode step by the longest active context of the step (logging-only stamps, rank 0):

| longest context | < 128K | 128-256K | 256-512K | 512K-1M |
|---|---|---|---|---|
| before (`r2agx2`) | 48.4 ms | 48.9 | 50.1 | 50.9 |
| the 8-row source scan (`c8agx`) | 48.0 ms | 48.3 | 48.9 | 49.3 |

Target program on the decode node (SDK 2.34, one-node 64-rank harness, 16 slots at one context length, serving
compile flags and runtime settings, same install, switch by environment, two runs each):

| context of the 16 slots | 16K | 100K | 300K | 1M | 16K -> 1M |
|---|---|---|---|---|---|
| before (`DSV41_IDX_ROW8=0`) | 42.8 / 42.8 ms | 43.2 / 43.3 | 43.9 / 44.1 | 47.0 / 47.1 | +4.2 / +4.3 |
| the 8-row source scan | 42.3 / 42.6 ms | 42.7 / 42.7 | 43.2 / 43.3 | 45.0 / 45.1 | +2.7 / +2.5 |

Interactivity +2.5 % / +2.6 %, output +1.0 %, the step -1.26 ms over the hour's context mix. Nothing in the
InferenceX line got slower; outside the step 2.99 -> 3.08 ms (not attributed).

What is left: +2.5 to +2.7 ms of target time from 16K to 1M. The matmuls and stationary loads of the scan itself
(about 2.7 us a 512-key sub-chunk) are an exact floor of about 1.6 ms at 1M, so at most ~1 ms more is reachable
without changing what is computed (larger iterations with a guarded tail, one key read a tile); removing the rest
means not scanning the whole context, which would be an approximation and is not done here.

Rejected or without effect: re-ordering the PE instructions of a sub-chunk (`DSV41_IDX_ROW8_ORD`, default 1 = the
served program; 0 measured the same on both SDKs); the 8 rows with one tile-pair an iteration only (-1.4 to -1.5 ms
at 1M instead of -2.0); `DSV41_IDX_ROW8_UT=4` was not run (it scores more padding tiles at short context for an
estimated -0.25 ms at 1M). With FP8 index keys or the re-rank the switch falls back to the per-group loop by
construction. Summary: `verify/results/sdk234_decode/row8_pair.txt`.

## Decode v2 (branch `dsv41-trn2-pd-decode-v2`, 2026-12-18)

Five decode changes on top of `dsv41-trn2-pd-decode`, all on by default. The prefill engine and the hand-off are
unchanged (no file of `dsv41cp` / `dsv41pf` is touched). Decode GK target program at 4 / 8 / 16 decoding requests
(one node, 64 ranks, SDK 2.34, serving settings, synthetic AL 3.51): 42.7 / 42.7 / 42.8 ms before -> 29.0 / 31.3 /
34.4 ms; with queued launches the period a call is 30.4 / 32.8 / 35.6 ms (host pause 3 ms a step) against a depth-1
step of 34.0 / 36.5 / 40.2 ms.

| change | where | effect (measured) |
|---|---|---|
| touched-only routed experts: every rank holds its 1/64 column slice of all 384 experts of a layer (TP-sliced store) and evaluates, per layer, a compiled number of expert slots chosen on the device from the live rows' routing (the experts with the largest summed live-row weight), whole 6-slot groups alternating between the two LNC2 cores, the shared expert ahead of the slots; one target program a size variant (`e4` / `e8` / `e16` for <= 4 / 8 / 16 decoding requests, picked by the worker from the live rows, the same on all 64 ranks); the touched experts beyond the compiled size run in one runtime region a layer (6 slots a trip, the same fp32 sums), so **no routed expert is ever dropped** | `dsv41gk/moe_sparse.py`, `moe_sizes.py`, `sizes/exact.json`, `moe.py`, `store_moe_ts.py`, `loaders.py`, `runtime_core.py` | the bulk of the gain: target -8 to -10 ms at 4-8 requests. Whole groups a core: -1.2 / -1.6 / -1.7 ms at 4 / 8 / 16 requests (bitwise to the split form). The region costs ~24 us a layer whether entered or not, ~46 us a trip; AgentX c16 enters it in 2.8 % of the layer-calls, GSM8K 0.02 % |
| one gather destination tensor a layer (experts' weight tiles, the row loop's key tiles), idle slots' step metadata at position 4088 | `moe_sparse.py`, `attn_core.py`, `runtime_core.py` | past entry ~136 of the DGE address table an indirect gather is issued 4-7 us late (the slot loop ran 12 instead of 8 us a group from layer 9 on); a never-used slot read its one null key row 4,096 times a layer and the decoding chips waited for it at the dispatch all-gather (-1.1 ms at 8 of 16 requests, -1.7 ms before the other changes). Same values |
| W8A16 attention activations: no FP8 activation fake-quant on the inputs of wq_a / wkv, wq_b, wo_a, wo_b (the record quantizations of the window / compressed / index keys stay); the attention runs the 6 rows a step can hold (rows 6-7 are pads) | `dsv41gk/attn_front.py`, `attn_core.py`, `dsv41_gk.py` | -1.4 to -1.5 ms target (SDK 2.34, dense experts). Changes outputs (16 chat prompts: 4 / 16 continuations identical against the reference's arithmetic): accepted on the evals below |
| rows over lanes: after a chip all-gather of q, lane t attends row t with the chip's 64 heads on 64 partitions (one key gather, one softmax a lane instead of a loop over the rows), a second chip all-gather returns o to the head-group owners; the attention mixer's pieces in the collectives' waits | `attn_core.py` (`_rl_*`), `dsv41_gk.py` | -1.6 / -1.5 / -1.3 ms target at 4 / 8 / 16 requests; token-identical (same arithmetic per row and head) |
| queued launches: under synthetic acceptance the next step (target + drafter) is launched before this step is read; its verify rows, carry and the drafter's block token are built on the device from the previous programs' buffers; the drafter's global arg-max gathers its (max, id) pairs through shared HBM | `dsv41gk/queue_core.py`, `queue_kernels.py`, `rows_device.py`, `dspark.py`, `runtime_core.py`, `dsv41serve/model.py` | -3.6 to -4.6 ms a call. The HBM arg-max: on SDK 2.34 the engine reads after the drafter's 64-rank SBUF all-gather could run before the gather had written its tile (wrong drafts on a fixed set of ranks, real AL 3.113 instead of 3.194); target tokens unchanged |

### Switches of this branch

The new paths are the defaults; no switch has to be set. `TORCH_NEURONX_ENABLE_STREAMS=1` (a platform setting: the
queued launches' uploads go on a side stream) is exported by `pd/serve_pd.sh` for the decode role.

| switch (default) | effect | off |
|---|---|---|
| `DSV41_MOE_SPARSE` (`1`) | touched-only routed experts (needs `$DSV41_STORE/moe_ts`, below); three target programs, ~1 min each at the first start (`DSv41 GK MOE_SPARSE: variant e16 (...) first queued launch 56.3 s`), +0.6 GB device memory a rank | `0`: the dense experts of `dsv41-trn2-pd-decode` (no TS store needed; the fallback) |
| `DSV41_MOE_SIZES` (`agx`) | the size tables: a JSON file or a name under `dsv41gk/sizes/`; `agx` = e4 / e8 / e16, mean 72.3 / 109.0 / 147.2 slots a layer, fitted on served AgentX traffic; `exact` = the earlier 79.8 / 124.0 / 182.6 (same outputs, slower) | - |
| `DSV41_ATTN_NOAQ` (`1`) | W8A16 attention activations | `0` (with `DSV41_ATTN_ROWLANE=0`): the reference's FP8 activation fake-quant |
| `DSV41_ATTN_ROWLANE` (`1`) | rows over lanes | `0`: each lane loops over the rows (as before) |
| `DSV41_QUEUE_DEPTH` (`2`) | queued launches; synthetic acceptance only (`DSV41_SYNTHETIC_AL`); anything else runs at depth 1 and logs why | `1`: the depth-1 step |
| `DSV41_QUEUE_CHECK` (`0`) | debug build: every launch's device-built rows, carry, embedding rows and block token are read back and compared with the host's (`QUEUE_CHECK` lines; must log none) | |
| `DSV41_MOE_OVF_READ` (`1`), `DSV41_MOE_OVF_LOG_EVERY` (`512`) | rank 0 reads the per-layer (touched, region trips) of every launch and logs `DSv41 GK MOE_SPARSE: call ...` every N calls: variant, overflow-region layer-calls / trips / wrong trip counts, experts dropped (0 by construction) by variant | `0`: not read |
| `DSV41_MOE_TOUCHED_LOG` (unset) | `<file>`: rank 0 writes one line a launch, `<launch> <variant> <40 touched counts>` (sizing data for a table refit) | |
| `DSV41_MOE_EXACT_LOG` (unset) | `<dir>` (check runs): every rank appends its own per-layer (touched, trips) of both programs to `<dir>/r<rank>.txt`, `MOE_EXACT_DIFF` when the programs disagree (every rank then reads its counts: slower) | |

Log lines a user sees: `DSv41 GK: DSV41_QUEUE_DEPTH=2 ignored, decode runs at depth 1: <reason>` at core
construction and `decode launches queued at depth 2` (or `at depth 1 (FALLBACK: <reason>)`) after the warm-up; with
queued launches, every 64 calls `DSv41 GK queue (depth 2): {launches, reads, discarded, release_waits, ...},
non-canonical N, gather bad N`.

Removed with this branch (tried, not adopted): `DSV41_DSPARK_ARGMAX_HBM` (the HBM gather is the only form), the
experiment switches of the attention (`DSV41_ATTN_FRONT_HBM`, `_WIN_LATE`, `_RL_EARLY`, `_RL_SRC`, `_RL_MIX`,
`_ROW6`, `_KG_ONE`) and of the experts (`DSV41_MOE_SP_WHOLE`,
`_SP_EXACT`, `_SP_SHARED_FIRST`, `_SP_PREFETCH`, `_SP_HOOKS`, `_SP_TILES`, `_SP_PSUM2`, `_SP_XRING`, `_SP_DBG`,
`DSV41_MOE_PICK` and its parameters, `DSV41_MOE_VARIANTS`, `DSV41_MOE_LIVE_LOG`, the drop-on-overflow size tables),
`DSV41_QUEUE_REAL` / `DSV41_QUEUE_MODE` (queued launches under real acceptance), `DSV41_IDLE_POS`,
`DSV41_SYNTHETIC_KEY`, `DSV41_STUDY_LAYERS`. The adopted forms are what these switches had in the measured build.

### Deployment: the TP-sliced expert store

`pd/build_stores.sh` builds it on the decode node after the dense stores (`python -m dsv41gk.store_moe_ts
$DSV41_STORE/moe_ts --workers 20`: 17-19 min, 544 GB, ends `STORE_TS_DONE`; it converts the checkpoint's FP4 experts
to E4M3 at one power-of-two scale a layer and projection exactly, and raises otherwise). The dense stores stay
needed (drafter, attention, shared experts, head). An existing deployment adds it with that one command;
`SKIP_TS=1 pd/build_stores.sh` skips it (then serve with `DSV41_MOE_SPARSE=0`). After the build the page cache holds
~1 TB; if the decode then fails at start with `Failed to allocate HOST memory (4194304 bytes)`, run
`sync; echo 1 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory` once. The prefill node is unchanged.
One-core check of the expert kernel against the checkpoint: `tests/moe_sparse_unit.py`.

### Results on the PD pair (SDK 2.34; summaries in `verify/results/sdk234_v2/`)

AgentX, 1M corpus, 1 h, AL 3.51 (InferenceX aggregated results; VALID, 0 stalls, 0 errors):

| | c16 `v2fagx` | c8 `v2fc8` | c24 `v2fc24` | release c16 `c8agx` |
|---|---|---|---|---|
| TTFT mean / p50 / p90 / p95 | 0.885 / 0.634 / 1.628 / 2.308 s | 0.699 / 0.542 / 1.101 / 1.344 s | 1.189 / 0.816 / 2.267 / 2.933 s | 0.829 / 0.592 / 1.377 / 2.198 s |
| interactivity (full response) p50 / p90 | **99.31 / 88.93** tok/s/user | 107.32 / 98.54 | 92.97 / 84.59 | 65.86 / 62.28 |
| TPOT p50 / p90 | 10.1 / 11.2 ms | 9.3 / 10.1 ms | 10.8 / 11.8 ms | 15.2 / 16.0 ms |
| e2e latency p50 / p90 | 4.10 / 23.67 s | 4.38 / 24.78 s | 5.14 / 27.20 s | 5.71 / 35.72 s |
| output throughput | 565.4 tok/s | 309.4 tok/s | 863.0 tok/s | 483.2 tok/s |
| per accelerator total / output | 2454 / 17.67 tok/s | 1214 / 9.67 tok/s | 4048 / 26.97 tok/s | 2042 / 15.10 |
| decode period a call (decode log) | 33.9 ms (5.4 decoding requests on average) | 34.4 ms (2.9 decoding requests on average) | 36.5 ms | 48.98 ms (step) |

c16 decode log: 0 experts dropped in 108,800 launches (variants e4 / e8 / e16 34 / 59 / 7 %), queue 108,867 launches,
2,145 results discarded at a release, non-canonical / BAD_EVENT / out-of-vocabulary / lane-gather / timeouts 0.

Accuracy through the pair's front end (real acceptance, depth 1; run `v2fev`): **GSM8K 96.89**, **MMLU-Pro standard
1,000 85.60**, **AIME 2025 x8 pooled 74.17** (runs 74.17 / 74.58 / 73.75); release: 97.27 / 85.10 / 72.92.

### With the size tables fitted on served AgentX traffic (`DSV41_MOE_SIZES=agx`, the default)

The `agx` tables were fitted on the touched counts of the AgentX hours above (487,256 launches) with the same expected-cost
rule; they give bitwise the same outputs as `exact` (logits after the prompt and tokens on the 16-prompt gate at 16 / 8
/ 4 slots). Measured from the clean install of this branch with only the table changed, 1 h a point, 1M corpus, AL 3.51,
fresh deployment a point, VALID, 0 errors, 0 experts dropped:

| | c8 `v2sc8` | c16 `v2sc16` | c24 `v2sc24` | c32 `v2sc32` |
|---|---|---|---|---|
| TTFT mean / p50 / p90 / p95 | 0.668 / 0.520 / 1.021 / 1.289 s | 0.859 / 0.635 / 1.523 / 2.047 s | 1.121 / 0.782 / 2.088 / 2.758 s | 2.687 / 1.150 / 7.593 / 11.819 s |
| interactivity (full response) p50 / p90 | 108.12 / 98.90 tok/s/user | **100.91 / 91.28** | 96.16 / 85.50 | 92.74 / 81.73 |
| TPOT p50 / p90 | 9.2 / 10.1 ms | 9.9 / 10.9 ms | 10.4 / 11.7 ms | 10.8 / 12.2 ms |
| e2e latency p50 / p90 | 4.31 / 24.47 s | 4.01 / 22.63 s | 5.01 / 26.61 s | 7.50 / 29.55 s |
| output throughput | 312.0 tok/s | 567.5 tok/s | 874.6 tok/s | 1054.9 tok/s |
| per accelerator total / output | 1221 / 9.75 tok/s | 2469 / 17.73 tok/s | 4098 / 27.33 tok/s | 5217 / 32.96 tok/s |
| decode period a call (`exact` tables) | 34.07 ms (34.40) | 33.35 ms (33.90 / 33.94) | 35.61 ms (36.52) | 37.58 ms (not run) |

At c32 requests wait for a decode slot (16 slots; the prefill's stamps give a mean wait of 1.52 s, p90 6.15 s): that,
not the expert sizes, sets its TTFT. Accuracy with `agx` (run `v2sev`): GSM8K 97.12, MMLU-Pro standard 1,000 85.40,
AIME 2025 x8 pooled 74.03; the outputs equal `exact`'s, so these differ from the runs above only by run-to-run batching.

### Re-test from a clean clone of this branch

A fresh clone of this branch, installed on both nodes by the steps above (TP-sliced expert store rebuilt, no switch set):

| | re-test `v2cagx` (c16, 1 h) | measured `v2fagx` (c16, 1 h) |
|---|---|---|
| TTFT mean / p50 / p90 / p95 | 0.824 / 0.604 / 1.435 / 1.967 s | 0.885 / 0.634 / 1.628 / 2.308 s |
| interactivity (full response) p50 / p90 | 98.91 / 88.76 tok/s/user | 99.31 / 88.93 |
| TPOT p50 / p90 | 10.1 / 11.3 ms | 10.1 / 11.2 ms |
| output throughput / per accelerator total | 566.7 / 2460 tok/s | 565.4 / 2454 |
| decode period a call | 33.94 ms | 33.9 ms |

Accuracy on two fresh pairs of the clean install: GSM8K 96.97 / 97.04, MMLU-Pro standard 1,000 84.60 / 84.80, AIME 2025
x8 pooled 71.25 / 72.36 (measured build 96.89 / 85.60 / 74.17). No difference against the measured build is significant
(MMLU-Pro paired McNemar p 0.13 / 0.24, AIME per-question t -1.58 / -1.45); two repeats of the same install already
differ on 36 of the 1,000 MMLU-Pro items. With touched-only experts a request's output depends on the other requests of
its batch, so greedy evals vary run to run at the item level. 0 request errors and 0 experts dropped in every run.

### The device programs are the measured build's

Host only, the way the port onto the public nki-library was proven: rank 0's target programs of the three variants
and the drafter program, as the serving core builds them, at depth 2 (AgentX) and depth 1 (evals), context 1M,
traced from this branch with no switch set and from the measured v2 build (7d9a3eb) with its serving switches: the
kernel IR before neuronx-cc is identical line for line in all 8 programs (344-458K lines a target program;
`verify/results/sdk234_v2/programs_ir.txt`). The prefill packages are unchanged (`dsv41cp` / `dsv41pf` hashes as
`dsv41-trn2-pd-decode`). The host code differs from the measured build only by removed paths (switches not set in
the measured runs) and in the text of the MoE counter log line.

### Known issues

- Queued launches only under synthetic acceptance (the AgentX benchmark mode). With real acceptance (evals,
  serving real traffic) the accept count needs the step's readback, the core falls back to depth 1 and logs
  `FALLBACK`; real-acceptance serving gets the expert and attention gains only.
- TTFT p90 at c16 varies between hours: 1.628 s in the measured hour, 1.435 s in the re-test hour (release hour
  1.377 s); the prefill engine is unchanged.
- The shipped size tables are larger than the cost optimum on the served loads (the region is entered in 0-4 % of
  the layer-calls; the cost model puts the optimum near 10 %): a refit from `DSV41_MOE_TOUCHED_LOG` data is
  estimated at -0.45 ms a step on AgentX, not measured.
- A request's output depends on the other live rows of its step (they enter the expert selection), so it repeats
  only for an identical batch.
- Top-p / top-k requests are not served under queued launches (synthetic acceptance only, a benchmark mode).

## Aggregated one-node deployment (`DSV41_AGG=1`, branch `dsv41-trn2-agg-clean`)

One trn2.48xlarge serves DeepSeek-V4.1-Flash alone: one SGLang-neuron server without `--disaggregation-mode`, prefill
and decode on the same 64 ranks (16 chips x 4 logical cores). Each rank's model host owns both engines - the decode GK
(dense routed experts) and the `dsv41cp` prefill engine on the GK's tensors - and SGLang's own scheduler interleaves
their forwards (an EXTEND runs the prefill, a DECODE the GK; one program on all ranks at a time). After a request's
final prefill call a local 64-rank hand-off program stages its FP8 KV records in the GK's `kv_stage` (one world
all-gather, no all-to-all; no NIXL, no balancer) and the slot's chip converts them at admission, in the same forward.
Code: `dsv41serve/agg.py`, `dsv41serve/agg_kernel.py`, the engine hooks of the first commit of this branch.

**When to use it.** Against the 1P1D pair it gives 1.6-1.7x the total throughput per accelerator at the same or lower
TTFT, for 34-39 % lower interactivity p50 (46-51 % at p90): every decode step waits while a prefill runs on the same
ranks (11-22 % of the wall time on AgentX), and the decode runs dense experts (the touched-only experts of "Decode v2"
need the TP-sliced store, which the prefill cannot share), ~4 ms a step more. Use it where accelerators are the cost
and ~60-70 tok/s/user is enough; use 1P1D for interactivity.

### HBM budget and what is shared

A logical core has 24 GiB, ~23.4 usable in practice (a program load failed at 23.02 GiB, a run-time DMA-ring
allocation at 23.44). The decode v2 node holds ~19.2 GiB a core and the prefill node ~21.2: two copies do not fit. The
prefill keeps no copy of what the GK holds (`DSV41_AGG_SHARE`, all items on by default):

| item | how | saving a core |
|---|---|---|
| `moe` routed experts | the GK's dense EP64 expert tensors as per-layer dtype views (same values as the prefill's weight cache: scales byte-equal, codes value-equal; FP4 -0 differs in encoding only); the decode runs `DSV41_MOE_SPARSE=0` | 7.9 GiB |
| `engram` Engram tables | the GK's device shards (the same bytes) | 2.95 GiB |
| `cbuf` gathered context | the prefill's six FP8-reader context buffers are views of `kv_stage` (never live at the same time); cut A: `kv_stage` sized to those buffers (1.225 GiB at 1M) and holding the decode's records of a window of 737,280 positions; a longer hand-off is staged and converted window by window (`kv_convert_win`) | 1.2 + 0.5 GiB |
| `attn` wq_b / wo_a / wo_b | the GK's FP8 codes + column scales read in place (`linear_fp8_kernel`, `o_path_fp8_kernel`) | 2.19 GiB |
| `router` | the GK's bf16 router (value for value the prefill's fp32 gate; `route_kernel` with a bf16 gate) | 0.29 GiB |
| `sh8` / `fr8` / `eg8` | the prefill's own shared expert, wq_a / wkv and Engram projection converted on the host at load to e4m3 codes + power-of-two column scales (99.989 % exact, the rest flushed tiny values; `shared_mlp_fp8_kernel`, `attn_front_fp8_kernel`, `linear_fp8_kernel`) | 0.33 + 0.64 GiB |

Plus: no batched-final programs (`DSV41CP_BATCH_FINALS=0`, -0.51 GiB: their code and scratch). Measured at 1M context
with a 3,145,728-token pool: **22.42 GiB a core at READY, 22.44-22.49 at peak** over every point (~0.9 GiB margin).
The pool costs 0.355 GiB a core a 1M tokens; context costs ~1.21 GiB a core a 256K positions (slot caches + stage).
Steps of the fit: `verify/results/sdk234_agg/memory_fit.txt`.

### Deployment

The node needs both roles' data, on the same node (README "Prerequisites"; one `pd.env` holds both):
1. The decode stores (`DSV41_STORE`: `attn`, `attn_fp8`, `moe` - the dense experts the prefill shares -, `dspark`):
   `SKIP_TS=1 pd/build_stores.sh` (the TP-sliced `moe_ts` store is not read in this mode).
2. The Engram token map (`pd/build_token_map.sh`, `DSV41CP_ENGRAM_TOKEN_MAP`) and the prefill engine's weight cache
   (`DSV41PF_WCACHE`, built from the checkpoint at the first start if empty; ~870 GB). `PF_ROOT` is the server's run
   directory (`hf/chat_template.jinja`, `env/recipe_pkg`, logs, the compile cache `agg_cache/`).
3. `pd.env`: `AGG_NODE=prefill` or `decode` (which node of `pd.env` runs it; a one-node site sets that node as the
   prefill node), the remote runner and paths as for the pair.
4. From the driver: `pd/fresh_agg.sh <tag>` (stop, drop the node's page cache, `start_node.sh agg agg_<tag>`, wait for
   `:30000`, three warm-up requests; ends `FRESH_AGG_READY <tag>`; `AL=3.51` for AgentX). On the node by hand:
   `pd/start_node.sh agg <name> [K=V ...]` or `pd/serve_agg.sh` itself. A first start compiles every program (~17 min
   to READY), later ~10 min. Requests go to `http://<node>:30000/v1/chat/completions`.
5. Checks: `evals/evals_agg.sh <outdir>` (real acceptance), `agentx/agx_run_agg.sh <name> [3600] [16]` (fresh server,
   VOID on any server fault), `tests/agg_longprobe.py` (a split hand-off), the tests below.

### Switches (defaults = the measured configuration; `serve_agg.sh` alone serves it)

| switch (default) | effect / when to change |
|---|---|
| `AGG_TOKENS` (`3145728`) | SGLang's pool = the prefill stores. A running request keeps its prompt pages until it finishes, so the pool must hold the running prompts (3M held them ~98 % of an AgentX c16 hour; above it SGLang queues). 1,048,576 limited AgentX c16 to 2-4 running requests |
| `DSV41_CTX` (`1048576`) | context of a slot = the prefill's single bucket, a multiple of 16K; smaller frees ~1.2 GiB a 256K |
| `PD_INTERVAL` (unset = 0) | SGLang `--prefill-decode-interval`: at c16, 4 / 12 cost +0.11 / +0.36 s TTFT mean and moved interactivity p90 by -0.34 / +0.55 (noise level); 0 kept |
| `DSV41_AGG_SHARE` (`moe,engram,cbuf,attn,router,sh8,fr8,eg8`) | fallback only: a subset needs a smaller context (`moe,engram,cbuf` fits 256K: 22.22 GiB with a 1M pool) |
| `DSV41_AGG_STAGE_WIN` (`auto`) | `kv_stage` window in positions (auto = 737,280 at 1M); `0` = the release's full layout (does not fit at 1M) |
| `AGG_RT` (`decode`) | the ranks' runtime settings: the PD decode role's (measured; both engines ran under them, no stall); `prefill` = the PD prefill's (fallback, not measured here) |
| `HICACHE` (`1`), `HICACHE_RATIO` (`8`) | HiCache host tier over the stores, write-through |
| `DSV41_SYNTHETIC_AL` (`0`) | golden-AL synthetic acceptance (AgentX 3.51): queued launches at depth 2; real acceptance runs depth 1 |
| `DSV41_AGG_HO_CHECK` (`0`) | verify the first N hand-offs byte for byte against the P3 push geometry on every rank (a mismatch raises) |
| `DSV41_AGG_LOG` (`1`) | one log line a hand-off: pieces, stage / small regions / admit ms, totals |

Fixed by `serve_agg.sh`: `DSV41_AGG=1`, `DSV41_MOE_SPARSE=0`, `DSV41CP_BATCH_FINALS=0`, `DSV41CP_MAXP=DSV41_CTX`; the
Engram tables stay on the device (the GK's and the prefill's defaults).

### Results (SDK 2.34; summaries in `verify/results/sdk234_agg/`)

Measured build `c2bebfc` of `dsv41-trn2-agg` in the final configuration, whose device programs this branch reproduces
(below). AgentX, 1M corpus, 1 h, AL 3.51, a fresh server a point, VALID, 0 client errors, 0 server faults:

| | agg c8 `fin8` (16 chips) | 1P1D c8 `v2sc8` (32 chips) | agg c16 `fin16` (16 chips) | 1P1D c16 `v2sc16` (32 chips) |
|---|---|---|---|---|
| TTFT mean / p50 / p90 / p95 | 0.639 / 0.511 / 0.966 / 1.212 s | 0.668 / 0.520 / 1.021 / 1.289 s | 0.813 / 0.588 / 1.438 / 2.066 s | 0.859 / 0.635 / 1.523 / 2.047 s |
| interactivity (full response) p50 / p90 | **71.20 / 53.54** tok/s/user | 108.12 / 98.90 | **61.59 / 44.41** | 100.91 / 91.28 |
| TPOT p50 / p90 | 14.1 / 18.5 ms | 9.2 / 10.1 ms | 16.2 / 22.5 ms | 9.9 / 10.9 ms |
| output throughput | 265.0 tok/s | 312.0 tok/s | 471.5 tok/s | 567.5 tok/s |
| total / output per accelerator | **2,052** / 16.56 tok/s (1.68x) | 1,221 / 9.75 | **3,891** / 29.47 tok/s (1.58x) | 2,469 / 17.73 |
| decode period (slots) | 37.9 ms (3.8) | 34.07 ms | 37.6 ms (7.7) | 33.35 ms |
| prefill busy share of the wall time | 11.2 % | (own node) | 21.6 % (finals 0.302 / 0.586 s p50 / p90) | (own node) |

30-min c16 points: `agx2c` (interval 0) 64.76 / 46.57, TTFT 0.813 s, 3,219 per accelerator; `pdi4` 65.48 / 46.23,
0.925 s; `pdi12` 64.50 / 47.12, 1.170 s. Hand-off a request: stage 8-12 ms, small regions 18-19 ms, admit 10.6 ms.

Accuracy (fresh server `ev1`, real acceptance): **GSM8K 96.89**, **MMLU-Pro standard 1,000 84.80**, **AIME 2025 x8
pooled 74.86** (runs 72.92 / 77.92 / 73.75); 1P1D decode v2: 97.12 / 85.40 / 74.03. Long-context retrieval over a
two-window hand-off (828K tokens): see `tests/agg_longprobe.py`'s header.

#### Re-test from a clean clone of this branch (`verify/AGG_RETEST.md`; `verify/results/sdk234_agg/retest_clean.txt`)

2026-12-22, `a6609e6` cloned from a git bundle onto both nodes (`install_clean.sh` INSTALL_OK, the package hashes above,
NKILIB_OK, HOST_CHECK PASS; the nodes' own stores, token map and weight cache, whose builders are the branch's), one
aggregated server a node, cold compile caches (READY in 17.4 min), AgentX 1 h, 1M corpus, AL 3.51, a fresh server a point,
every point VALID with 0 server faults (measured build in brackets):

| | c4 | c8 | c16 | c24 |
|---|---|---|---|---|
| run name | `rt4` | `rt8` | `rt16` | `rt24` |
| TTFT mean / p50 / p90 / p95 | 0.662 / 0.551 / 0.975 / 1.245 s | 0.659 / 0.517 / 0.999 / 1.294 s (measured 0.639 / 0.511 / 0.966 / 1.212) | 0.823 / 0.594 / 1.474 / 2.010 s (measured 0.813 / 0.588 / 1.438 / 2.066) | 4.860 / 2.693 / 8.775 / 14.621 s |
| interactivity p50 / p90 | 76.48 / 61.00 | **71.19 / 54.11** (71.20 / 53.54) | **61.48 / 44.51** (61.59 / 44.41) | 55.24 / 39.66 |
| output / total per accelerator | 131.6 / 1,065 | 264.7 / 2,050 (265.0 / 2,052) | 470.2 / 3,881 (471.5 / 3,891) | 648.1 / 5,711 |
| decode period, prefill busy | 38.5 ms, 4.8 % | 37.9 ms, 11.3 % (37.9 ms, 11.2 %) | 37.6 ms, 21.5 % (37.6 ms, 21.6 %) | 36.8 ms, 33.9 % |
| device memory READY / peak | 22.43 / 22.47 | 22.42 / 22.47 | 22.42 / 22.47 (22.42 / 22.47) | 22.43 / 22.46 |
| client errors | 0 / 384 | 0 / 956 | 0 / 1,733 | 2 / 2,449 (connection resets at request write, client side) |

Accuracy of the clean install: GSM8K **96.82** (96.89), MMLU-Pro **84.90** (84.80), AIME x8 pooled **72.78** (74.86; runs
72.50 / 71.67 / 74.17, each inside the measured build's 72.92-77.92; -15 of 720 samples, within the noise of a pooled 720).
Long probe at 828,027 tokens: first and last record right, as measured. One-node tests: `agg_handoff.py` 9 / 9 cases
verified at 1M, `agg_fp8_kernels.py` as expected (o_path8 104 one-ulp outputs), `agg_conv_win.py` byte-equal.
c4 and c24 were not measured on the source build (no reference numbers; c24 queues requests beyond the 16 slots, hence its
TTFT). The re-test found two script faults, fixed in the commit after `a6609e6`: `pd/fresh_agg.sh` failed a start that was
still in `serve_agg.sh`'s set-up, and `tests/agg_handoff.py` allocated the 1M `kv_stage` with a device-side zeros that
neuronx-cc does not compile.

### The device programs are the measured build's

Host only (no device), the method of "Decode v2": kernel IR before neuronx-cc, source locations stripped, traced from
this branch and the measured build `c2bebfc` (SDK 2.34 venv, the pinned public nki-library): with `DSV41_AGG` unset
the release programs (decode targets of the three variants and drafter at depth 2 and 1, admit conversion, the
prefill kernels whose files changed) equal `6b157ec`'s; with the aggregated defaults the dense-expert decode target
and drafter at depth 2 and 1, the windowed admit conversion, the FP8 prefill kernels, the bf16-gate route and the
hand-off program equal the measured build's (`verify/results/sdk234_agg/programs_ir.txt`). The launch environment and
command line of `serve_agg.sh` with no setting equal the measured runs' except paths and `DSV41_AGG_SHARE`, which the
measured runs passed and is now the code default (`launch_env.txt`).

### Tests

- `tests/agg_handoff.py` (64 ranks, `tests_cp/run_devbox.sh`): the hand-off program against the P3 push geometry,
  serving geometry by default (1M, windowed, split hand-offs), `--ctx 262144 --win 0` for the full layout.
- `tests/agg_fp8_kernels.py` (one core, `tests/run_onecore.sh`): the five FP8 prefill kernels against the bf16 ones.
- `tests/agg_conv_win.py` (one core): the windowed conversion against `kv_convert_all`, byte-equal.
- `tests/agg_longprobe.py` (client): synthetic long-context retrieval across a split hand-off.

### Known issues

- Interactivity: 34-39 % below 1P1D at p50 (46-51 % at p90): decoding stops while a prefill runs on the same ranks,
  and the decode runs dense experts (~37.6 ms a step at 7.7 slots against 33.35 ms). A touched-only decode on the EP
  store is the open lever (not built).
- Long cold prefills stall decoding: a 1M-token cold prompt is ~61 chunk calls (~60 s) during which every decoding
  request waits between chunks' rounds; `--prefill-decode-interval` only reorders the stalls (Switches).
- Memory margin ~0.9 GiB a core at 1M: a larger pool, batched finals or another resident program can push a core
  past the practical ceiling (an out-of-memory then ends the server: program load or DMA-ring allocation).
- Engram tables in host memory were measured and are not used: -2.91 GiB a core, but +4.0 / +4.3 / +4.8 ms a decode
  step at 4 / 8 / 16 requests (+9 to +11 %; depth 1 forced and the host lookup on the critical path), and a ~100K
  final +0.21 s with host rows in the prefill. Worth it only if a later item needs ~3 GiB more a core (c32, a larger
  pool).
- The small-region broadcast of a hand-off (host group, ~3 MB) is 18-19 ms of the ~38 ms a request; the FP8 prefill
  kernels are +5-9 % a call on wq_b / wo_a / wo_b (the scale is a separate pass at the PSUM evacuation).
- Real acceptance (evals, real traffic) runs the decode at depth 1, as on the pair.

## Verifying a clean checkout

1. `verify/install_clean.sh <checkout or bundle> <fresh dir>`: code only, into a fresh directory next to the existing
   deployment; checks every file against `verify/MANIFEST.md5` (`verify/make_bundle.sh` makes a bundle for a node
   without git access; `verify/make_manifest.sh` rewrites the manifest).
2. `verify/host_check.py` (after `source pd/node_env.sh <role>`), and where the release trees exist:
   `python verify/release_defaults.py check <cp_split11 tree> <cand_1208 dsv41gk dir> <dsv41serve dir>`: the code of
   this checkout (syntax trees without docstrings; comments were rewritten) equals the release sources with three
   listed sets of differences and nothing else (release values as defaults, 1 companion edit, path sites and helper
   imports), except the 12 files the port onto the public nki-library changed (listed as PORTED, proven by kernel
   IR instead: next section).
3. One node: `REF_WDIR=<cp_split11 dumps of the 16 gate prompts> tests_cp/gate_devbox.sh` with a FRESH compile cache
   (`DEVPF`): bitwise 16/16, then the boundary suite, finals, cold and stress stages. No engine switch is passed:
   only paths.
4. PD pair: `pd/fresh_pd.sh`, probes and dense colds, `evals/evals_pd.sh`, `agentx/agx_run.sh`.

## Port onto the public nki-library

The release (branch `dsv41-trn2-pd`) imported kernel code from two packages that are not public (`hy4gk`: a kernel
library branch; `hy4pf`: one gather kernel) and from a patched library tree. This branch imports only the public
nki-library at the pinned commit (`third_party/fetch_nkilib.sh`), plus its own code:

| piece | release | this branch |
|---|---|---|
| decode: utilities, attention projection primitives, indexer top-k merge, router helpers, residual-lane exchange, head-row gather, the head tail's stages | non-public library branch | the public library (`dsv41gk/nk.py` binds each name) |
| decode: head tail with sampling / filter | non-public library file with the GK's sampling added | `dsv41gk/head_sample.py`: the public tail's stages composed with the GK's sampling |
| decode: row publication, residual tile loads | non-public helpers | `dsv41gk/lanes.py` (GK code) |
| decode: expert MLPs | the non-public library's all-expert entry with the GK's edits | `dsv41gk/expert_mlp.py` (GK code: the all-expert loop for this configuration) on the public library's MoE building blocks; the GK's edits to the library's gate/up projection are `third_party/nkilib_dsv41.patch` (one file); `dsv41gk/w8a8_quant.py` |
| prefill: routed-expert helpers | the SDK 2.33 venv's nkilib | the public library at the pin |
| prefill: KV world gather | a non-public gather kernel | `dsv41pf/kernels/coll_kernels.cp_tp_gather_kernel` (engine code) |

Proof that the device programs are the release's (host only, traced kernel IR before neuronx-cc, source locations
stripped, compared line by line against the release with its non-public trees):
- decode target program and drafter program, context 16K and 1M: identical (625,566 / 637,504 and 30,543 lines);
- prefill routed-expert kernel (T = 512 and 16384): identical (5,198 / 6,190 lines);
- prefill KV gather: the two all-gathers are identical; the non-public kernel's unused live-count input, its
  1-element load and two 1x1 allocations are gone.
Device results of this branch are under "Expected numbers".

## SDK 2.34: the three changes

The same checkout runs on SDK 2.33 and 2.34. Three changes of this branch exist because of 2.34; each is listed with
its cause and its measured effect. The SDK 2.33 one-node results with them are under "Expected numbers".

### The torch-neuronx pins

Cause: the platform's executor-cache, direct-submit and output-buffer patches pin (by hash) the torch-neuronx
functions they wrap; the 2.34 build (2.14.3.1) changed those functions without changing the protocol the patches
rely on. Change: each pin lists the hashes of both builds (the first commit of this branch). Effect: the platform
starts on both SDKs; without it the patches refuse the 2.34 build.

### SDK 2.34: collectives stall and the ordering fix

What stalled: on SDK 2.34 (neuronx-cc 2.29, runtime 2.36) the prefill engine stalled in a collective 3 times in about
4,886 engine calls on the PD pair (`NEURON_RT_EXEC_TIMEOUT` turns a stall into a server restart). Every stall sat on
the MoE dispatch world all-gather of a layer's FFN (`dsv41pf/layer.py`, `ffn_block`: `xa = comm.world_gather(xq, 0)`).

Mechanism, as far as it was read from the compiled programs: the block-list kernel of the same FFN
(`kernels/moe.py`, `block_list_split_kernel`: indirect scatter DMAs and LNC core barriers) has no data dependency
on the gathered rows, so the compiler may run it while the all-gather is in flight. neuronx-cc 2.29 moved the kernel's
last scatters and core barriers behind the start of that all-gather in the decoder-tail programs (the encoder group
programs always had the overlap), and the stalls occurred in exactly that overlap. Why the runtime then waits forever
is inside closed components and was not established.

The fix is an ordering edge, not a change of values: one element of the gathered tensor is compared with +inf (always
False) and added to the routing weights the block list reads, so the block list can start only when the all-gather
has completed (`DSV41PF_BL_ORDER`: `all` = every program with the dispatch, the default; `tail` = the decoder tail
only; `0` = off, the earlier programs). It is a workaround for a compiler / runtime interaction, not a fix of it.

Evidence (PD pair, SDK 2.34, this branch, `DSV41PF_BL_ORDER=all`): 0 stalls in 14,720 prefill engine calls (four
AgentX c16 hours, two eval sets and the probes: 9,708 calls on the patched tree of 12-10 and 5,012 on the clean
checkout of `a057628`), against 3 stalls in about 4,886 calls without the edge; GATE2 on the 16 gate prompts
identical; boundary suite 24/24; evals within noise ("PD pair on SDK 2.34: results of this branch"). Cost,
with / without the edge: cached finals 2K / 105K / 1M 0.282 / 0.296 / 0.514 s against 0.2795 / 0.297 / 0.516 s; 105K
cold 4.010 against 4.008 s; the 16K encoder group program 174.4 against 174.0 ms.

### The fp32 sort in the indexer re-rank

Cause: torch-neuronx 2.14.3.1 lowers every int32 / int64 device sort or top-k to an NKI bitonic radix sort over the
flattened tensor (2^19 elements here, 2-3 passes, each followed by a gather of that size), where 2.14.3.0 used the
compiler's TopK. The indexer re-rank (`dsv41pf/kernels/__init__.py`, `rerank_fp32`) sorted int32 positions twice
per index layer, which made the 16K encoder group programs 13-15 ms slower and the 105K cold prefill 11 % slower on
SDK 2.34. Change: the two sorts run on fp32 copies and cast back (positions are below 2^24 and the padding value
is 2^30, so every value is exact; only sorted values are used; a CPU check against the int32 form found no
difference). Effect on the SDK 2.34 prefill node: `cp_e2grp16384` 174.4 -> 158.0 ms, `cp_e2g1416384` 178.0 -> 162.6
ms, 105K cold 4.010 -> 3.658 s (SDK 2.33: 3.610 s), finals unchanged, GATE2 on the 16 gate prompts identical.

## Fewer prefill programs a call

Branch `dsv41-trn2-pd-fuse` only. A cached final launched 26 programs back to back, 16 of them the single-layer
decoder-tail programs of L24-39 (`DSV41CP_TAIL_SPLIT=1`). With `DSV41CP_TAIL_SPLIT=0` (the default here) L24-39 run
as four 4-layer programs (three NEFFs: first group, middle groups, capture group): 14 launches a final. No code is
new: it is the grouping the per-layer split replaced on 12-04, when 4-layer programs hung at a 1M context with the
3,584-row tail of that time.

SDK 2.33, one node (clean install of a057628's code, the switch as the only difference; 2026-12-11):

| | per-layer tails (`1`) | 4-layer tails (`0`) |
|---|---|---|
| 16 gate prompts against the cp_split11 dumps | bitwise 16/16 | bitwise 16/16 |
| launches a cached final | 26 | 14 |
| cached finals 2K / 105K / 1M (async median) | 0.275 / 0.288 / 0.502 s | 0.269 / 0.285 / 0.500 s |
| L24-39, sum of synced program times, 2K / 1M | 135 / 207 ms | 91 / 171 ms |
| 105K cold | 3.622 s | 3.614 s |
| 2,500 back-to-back finals at 1M / 600K / 200K contexts (`tests_cp/stress_tail.py`), release tail (512 rows) | (release gate) | 2,500 / 2,500, no runtime report |
| the same with `DSV41CP_BOUNDED_TAIL=0` (the 3,584-row tail: the shape that hung 7 of 7 on 12-04/05) | - | 2,500 / 2,500, no runtime report |

What the numbers say: the per-program profile syncs after every program and charges about 3 ms to each; that is
where the earlier "1.6 ms a layer, 25 ms a final" estimate came from. Serving does not sync between programs, and
there a removed launch is worth about 0.5 ms: the final gets 2-6 ms faster, not 25. The other merges that were
considered (the three head programs, tail_enter, the four encoder programs of a sub-chunk) remove 1-3 launches each
and are worth correspondingly less; they were not built.

Why the old hang is not expected back: the 12-09 analysis tied it to the compiler's module reuse on large graphs
(the encoder stall of cp_split10 was the same family), which `DSV41PF_NO_MODULE_REUSE=1` has switched off since
cp_split11; the release tail is also 512 rows now. Both soaks above ran clean once each; that is evidence, not proof.
`DSV41CP_TAIL_SPLIT=1` restores the per-layer programs.

SDK 2.34: the three 4-layer tail programs compile with neuronx-cc 2.29 on a host (21-24 s, 2.8-3.0 MB each), and in
all four layers of each the MoE dispatch all-gather has none of the block list's DMAs or core barriers in its
window (the stall pattern of "SDK 2.34: collectives stall and the ordering fix"), with 2.28 and with 2.29. Not yet
run on a 2.34 device: the PD pair decides whether `0` stays the default.

## Workarounds removed

Branch `dsv41-trn2-pd-clean`. Each item below was a setting the releases carried as a precaution or a workaround;
each is now off by default behind a switch that restores it. What stays on purpose: `DSV41PF_NO_MODULE_REUSE`, the
runtime execution timeout with the hang watch and restart loop, the decode's gather detector, the ordering edge and
the fp32 sort ("SDK 2.34: the three changes").

| item | switch (old behaviour) | default before -> now |
|---|---|---|
| per-layer decoder-tail programs | `DSV41CP_TAIL_SPLIT=1` | `1` -> `0` ("Fewer prefill programs a call") |
| RDH handshake overrides (prefill) | `DSV41PF_RDH_HANDSHAKE=1` | on -> off |
| program-switch fence around the encoder sub-chunks | `DSV41CP_FENCE=enc` | `enc` -> `0` |
| the platform's four runtime deviations on the prefill ranks (no execution barrier, vector-DGE notifications skipped, 80 MiB intra-RDH channel buffer, 32 in-flight executions a core) | `DSV41_PF_PLATFORM_RT=1` | platform values -> the runtime's defaults |

SDK 2.33, one node, the branch with all new defaults (clean install of `258ae38`, fresh compile cache, no switch
in the environment; 2026-12-11) against the pushed branch `dsv41-trn2-pd-public-nkilib` on the same machine:

| | pushed branch (9a443dd's code) | this branch |
|---|---|---|
| 16 gate prompts against the cp_split11 dumps | bitwise 16/16 | bitwise 16/16 |
| boundary suite | 24/24 | 24/24 |
| launches a cached final | 26 | 14 |
| cached finals 2K / 105K / 1M (async median) | 0.275 / 0.288 / 0.502 s | 0.266 / 0.284 / 0.495 s |
| sum of synced program times of a final, 2K / 1M | 0.345 / 0.522 s | 0.315 / 0.481 s |
| 105K cold | 3.622 s | 3.600 s |
| 16K encoder group programs (`cp_e2grp16384` / `cp_e2g1416384`) | 159.7 / 160.7 ms | 159.7 / 159.7 ms |
| 300 dense ~100K colds, median / p90 | 3.36 / 3.55 s (rev ff50ee0) | 300/300, 3.35 / 3.54 s, no hang report |
| 2,500 back-to-back finals at 1M / 600K / 200K (`tests_cp/stress_tail.py`) | - | 2,500/2,500, no runtime report |

The platform runtime item does not exist on one node (the harness always ran with the runtime's defaults); it is
exercised only by the PD pair. The PD pair on SDK 2.34 ran this branch at `fa77af0` with every item at its new
default: "PD pair on SDK 2.34: the cleanup branch" (one node GATE2 identical and boundary 24/24, probes 16/16,
evals, two AgentX hours, 0 stalls in 4,694 AgentX engine calls and two eval cycles, warm-up clean).

**RDH handshake overrides.** The prefill set `NEURON_RT_DBG_ENFORCE_RDH_LOCAL_HANDSHAKE=1` and
`NEURON_RT_DBG_ENFORCE_RDH_GLOBAL_HANDSHAKE=1` (one-node harness: `dsv41pf/dist.py`; serving: `pd/serve_pd.sh`;
`tests_cp/run_devbox.sh`). They came with the launch scripts of an earlier model on this platform; no DeepSeek-V4.1
defect was ever tied to them. Read from the runtime binaries (2.35 and 2.36 alike) they only add synchronisation:
one more peer handshake per RDH step and never skipping the global handshake of a collective. With both at the
runtime's default, on SDK 2.34: 16 gate prompts GATE2 identical, boundary suite 24/24, decode core test 16/16
(12-10); on the PD pair at `fa77af0` a rank's environment has neither variable and the pair ran its evals and two
AgentX hours without a stall. The decode never set them. `DSV41PF_RDH_HANDSHAKE=1` restores them (as an argument of `run_devbox.sh`, or
in the environment of `serve_pd.sh`).

**Program-switch fence.** `DSV41CP_FENCE=enc` put the platform's program-switch fence (a device drain and a host
meeting of the 64 ranks whenever the next execution is a different NEFF) around the encoder sub-chunks; it was added
against the encoder stall of cp_split10. For these programs the fence's device wait does nothing (the engine's
programs are already ordered on each rank), and both stall families met since were inside ONE program: the
cp_split10 stall went away with `DSV41PF_NO_MODULE_REUSE`, the SDK 2.34 stalls with the ordering edge, each with
the fence in place. With `DSV41CP_FENCE=0` on SDK 2.34, one node: 16 gate prompts GATE2 identical, boundary suite
24/24 (12-10); at `fa77af0` on the PD pair: no fence line in the prefill log, 0 stalls, final call p50 / p90 0.280 /
0.459-0.461 s against 0.281 / 0.470 s with the fence. `DSV41CP_FENCE=enc` restores it (`stock`: around every engine
call).

**Platform runtime deviations on the prefill ranks.** The platform starts every rank of a disaggregated role with
`NEURON_RT_DISABLE_EXECUTION_BARRIER=1`, `NEURON_RT_DBG_VECTOR_DGE_SKIP_NOTIF=1`,
`NEURON_RT_DBG_INTRA_RDH_CHANNEL_BUFFER_SIZE` = 80 MiB and `NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=32`
(`model_executor/runtime_init.py`: settings its own graphs were validated with) unless the model or the launch
says otherwise. They were never chosen for this engine: the one-node harness, where every prefill gate of every
release ran, uses the runtime's defaults for all four (barrier on, notifications on, 40 MiB, 8), and a 12-08
comparison of the two environments gave identical final times. The model's launch hook (`dsv41serve/launch.py`,
`rank_runtime_env`) now gives the prefill ranks the runtime's defaults; the shared platform code and the decode are
unchanged. `DSV41_PF_PLATFORM_RT=1` restores the platform's values. On the in-flight limit: torch-neuronx enforces
it itself (2.14.3.0 and 2.14.3.1: an execution above the limit waits in torch-neuronx's stream queue and is
submitted at the next completion, the launch call returns at once), so the 14-26 back-to-back launches of a final
neither block the host nor overflow a runtime queue with 8; all one-node final times in this file were measured
with 8. On 12-10 a pair with these defaults (and the fence off) stalled during warm-up on SDK 2.34 - before the
ordering edge existed, with the stall signature the edge removes. With the edge, at `fa77af0`: warm-up clean on the
four pairs that ran (`c2r1`, `c2agx3`, `c2agx4`, `c2e2`), the rank environment as intended (barrier on, notifications on, 40 MiB, 8), 0 stalls, the launch bursts
of the finals unaffected (final call p50 0.280 s).

**Kept, with the reason.**
- `NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE=1` (prefill: `dsv41pf/dist.py`, `pd/serve_pd.sh`,
  `tests_cp/run_devbox.sh`): runtime 2.35 (SDK 2.33) needs it for the collectives inside runtime-count loops (the
  live-piece context gathers); runtime 2.36 (SDK 2.34) no longer has the name and runs the feature by default
  (`NEURON_RT_DBG_CC_CONTROL_FLOW_ENABLE`, default on). It is set on both: required on one, ignored on the other, so
  one checkout serves both SDKs without looking at the runtime version.
- Decode, deliberately not changed: the lane candidate gather in HBM with uint8-typed exchange buffers
  (`DSV41_IDX_GATHER_HBM=1`, `dsv41gk/indexer.py`) and its detector (`DSV41_IDX_GATHER_CHECK=1`). Both defects they
  work around were examined on SDK 2.34 (12-11): the SBUF lane exchange that delivered stale words differs from the
  HBM reference in 0 of 8 runs of the reproducer (SDK 2.33: 8 of 8), and an int32 HBM all-gather is exact. They still
  reproduce on runtime 2.35, so the workaround is still needed there, and switching it off on 2.34 brought no
  measurable gain (target program time unchanged at 16K and 1M in two A/B rounds; tokens identical). It stays on for
  both SDKs; the detector stays in any case.

## Known issues

- The encoder device stall of cp_split10 (3 in ~1,872 chunk calls on one machine, none on the PD pair) is avoided by
  compiling without module reuse; the mechanism is not explained. `NEURON_RT_EXEC_TIMEOUT=120` turns a stall into a
  runtime error: the prefill server exits, the restart loop brings it back (490-520 s), in-flight requests fail.
- The decode's lane-gather corruption is mitigated (HBM gather, `DSV41_IDX_GATHER_HBM=1`) and monitored (a detector
  counts out-of-range gathered positions every call), not root-caused.
- KL against the exact CPU reference on some single prompts is higher than with the cp_split9 kernels while every
  kernel is closer to fp64 than the path it replaced; accuracy is gated on the PD evals.
- A new checkout path or any kernel source change recompiles every program on the first start.
- Proving on a node that the prefill programs were compiled without module reuse: use the preserved neuronx-cc
  command lines (`--layer-unroll-factor=0`) or the size of the large layer-program NEFFs (an unrolled single-module
  program is about 35% larger, e.g. ~12-14 MB against ~9-10.6 MB). Byte differences between NEFFs of the same cache
  key are NOT evidence: NEFFs carry non-deterministic metadata.
- AgentX c32 was not measured on this release (a c32 point on an earlier build was prefill-bound).
- TTFT is not dominated by tokenisation. Rendering and tokenising a ~100K-token conversation takes ~70 ms
  (deepseek-recipe, about 0.6-1 ms per 1K tokens). Measured per request on the pair with both TTFT changes, the
  remaining non-engine time is:
  - the KV hand-off to the decode: final call end -> on the decode, p50 72 / p90 562 ms (with the early KV send and the late checkpoint,
    p50 67 / p90 180 ms; about 39 ms of the p50 is the decode seeing landed transfers at its next step);
  - the decode pre-allocation round trip (bootstrap): p50 42 / p90 112 ms;
  - queueing behind other requests' engine calls: p50 64 / p90 394 ms.
- A restart costs ~8-12 min of warm-up (prefill 495 s with every program cached); a first start from empty compile
  caches 22.5 min.
- Decode step changes: no gain below ~16K context (R2 scores 16,384 candidate keys a row whatever the length); one
  active slot is ~1.3 ms slower than 16 (dev box); TTFT p95 2.277 s in the R2 hour (2.016-2.158 s without) is not
  attributed (the prefill is unchanged; p90 1.490 s inside the earlier spread); R2 was validated on SDK 2.34 only (the
  PD pair), not re-gated on SDK 2.33.
- AIME greedy at n = 30 is not a usable acceptance statistic: at concurrency 16 two runs of one pair gave 56.67 and
  66.67 (the greedy output depends on the decode slot). Accuracy is judged on GSM8K, MMLU-Pro and AIME x8 pooled.
