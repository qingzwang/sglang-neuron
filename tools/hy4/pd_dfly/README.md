# Hy4-FP8 on 2x trn2.48xlarge: 1 prefill + 1 decode node (SGLang-neuron PD)

`tencent/Hy4-FP8` served by SGLang-neuron on two trn2.48xlarge with prefill / decode disaggregation:

- **prefill node**: the 64 ranks run as TP4 x CP16 (a request's chunk is dealt over 16 context-parallel groups of 4
  ranks), chunks of 4096 / 16384 tokens, prefix retention in host DRAM through SGLang's HiCache.
- **decode node**: a giga kernel (GK): one NKI program per step runs all 78 layers for 16 slots (16 requests, each on
  the 4 ranks of one chip), with the DFly drafter and the sampler inside the kernel (speculative decoding, 7 rows a
  request).
- **hand-off**: the prefill pushes each request's KV rows straight into the decode's slot caches over NIXL LIBFABRIC /
  EFA; a balancer on the prefill node is the client endpoint (`:8000`).

Context 262144 tokens, FP8 weights and FP8 KV rows, Neuron SDK 2.34.

This directory holds everything except the platform plugin itself: the node install, the prefill and decode runtimes
(loaded by SGLang-neuron as external runtimes), the decode kernel, the weight-store builders, and the drivers for the
accuracy evals and the AgentX benchmark. The SGLang-neuron side (external-runtime hooks, the CP prefill model, the SDK
2.34 pins) is in this branch's `sglang_neuron/`.

Nothing weight-derived is in the repository: weights are downloaded from Hugging Face, and the per-rank weight stores
and the compile caches are built on each node.

## 1. Layout

| path | content |
|---|---|
| `install/` | `install_node.sh` (prefill / decode / driver), `build_stores.sh` (decode weight stores), `requirements-sdk234.txt`, `make_text_model_dir.py` + `hy4_text_config.json` (text-only model directory) |
| `third_party/` | `fetch_nkilib.sh`: clones the public `aws-neuron/nki-library` at a pinned commit, applies `nkilib_hy4.patch` and verifies checksums |
| `hy4/env.sh` | the node environment every launch script sources (work root, SDK venv, `HY4_NKILIB`) |
| `hy4pf/` | prefill: `serve/` (runtime, KV hand-off, placement, `launch_pd_prefill.sh`), `hy4pf/` (NKI kernels and their wrappers), `tests/` |
| `hy4gk/src/hy4kern/` | the decode giga kernel; `nk.py` is the single module that binds library functions from nki-library |
| `hy4gk/src/hy4store/` | offline builder of the decode's per-rank weight store (CPU only) |
| `hy4gk/serve/` | decode runtime (GK step, receive side of the KV push), `pd_gk.sh` (balancer / plain GK decode), `query.py` |
| `hy4gk/dfly/` | decode runtime with in-kernel DFly, `pd_dfly.sh` (the decode launch used here), drafter store builder |
| `hy4gk/gkt/` | `rbg.sh` (background launch on the decode node), `stop_pd_node.sh`, `to_rowfp8.py` (row-FP8 expert requantization) |
| `driver/` | run from a third machine: `pd.sh` (SSM runner), `fresh_pd_dfly.sh` (fresh pair), `run_agentx_dfly.sh` |
| `agentx/` | AgentX point template and corpus pin |
| `tools/` | `eval_acc.py` / `run_evals.sh` (GSM8K, MMLU-Pro, AIME), comparison tools, `ttft/` (TTFT split) |
| `docs/` | the weight stores' reference stamps, reference AgentX result files |

## 2. Requirements

- 2x trn2.48xlarge in one placement group and subnet, EFA between them; a third machine ("driver") that can send SSM
  commands to both and reach ports 8000 / 30000 / 30001.
- AMI: Neuron Deep Learning AMI with SDK 2.34 (`/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1`: neuronx-cc 2.29,
  nki 0.8, torch-neuronx 2.14.3.1, torch 2.14.0).
- Instance store as one volume at `/mnt/nvme` on both nodes (model 786 GB; decode weight stores ~1.9 TB).
- The nodes reach GitHub, PyPI and Hugging Face. Root on the nodes.

Pinned dependencies (installed by `install/install_node.sh`):

| component | version |
|---|---|
| SGLang | `sgl-project/sglang` @ `43881a719e`, unmodified |
| SGLang-neuron | this checkout |
| NKI kernel library | `aws-neuron/nki-library` @ `7c9c5314` + `third_party/nkilib_hy4.patch` (6 files: Hy4's attention sinks and output gate, the MoE gate/up projection, the attention switches of section 11.4) |
| serving venv | `install/requirements-sdk234.txt` from PyPI + a `.pth` onto the AMI's Neuron venv |
| NIXL | 1.5.0 built without etcd by this repository's `tools/build_nixl.sh` |

## 3. Install

All commands as root. `REPO` is this directory inside a clone of this branch; the work root `W` defaults to
`/mnt/nvme/work` (set `W=<dir>` for every script to install elsewhere; the launch scripts find their root from their own
path).

### 3.1 Both PD nodes

```bash
git clone -b hy4-trn2-pd-dfly-public https://github.com/qingzwang/sglang-neuron.git /mnt/nvme/sglang-neuron-hy4-src
REPO=/mnt/nvme/sglang-neuron-hy4-src/tools/hy4/pd_dfly

# the model (both nodes; 786 GB, 294 files). Plain HTTPS with resume is the reliable way on these instances:
hf download tencent/Hy4-FP8 --local-dir /mnt/nvme/models/Hy4-FP8

bash $REPO/install/install_node.sh prefill     # on the prefill node
bash $REPO/install/install_node.sh decode      # on the decode node
```

`install_node.sh` copies `hy4/ hy4pf/ hy4gk/` to `$W`, clones SGLang, links this checkout as `$W/sglang-neuron-hy4`,
fetches and patches nki-library (`NKILIB_OK ... patched`), creates the venv, builds the NIXL overlay, creates
`/mnt/nvme/models/Hy4-FP8-text` (symlinks + the text-only config) and prints what the servers will import:

```
neuronx-cc 2.29.16866.0 | nki 0.8.0 | torch 2.14.0+cu130 | torch-neuronx 2.14.3.1.4
nkilib $W/nki-library/src/nkilib_src/nkilib/__init__.py
```

If the model finished downloading after the install, create the text directory by hand:
`python3 -I $REPO/install/make_text_model_dir.py /mnt/nvme/models/Hy4-FP8 /mnt/nvme/models/Hy4-FP8-text`.

### 3.2 Decode node: weight stores (once, CPU only, ~30 min)

```bash
bash $REPO/install/build_stores.sh all      # store78 (1.1 TB) -> store78row (725 GB + symlinks) -> store78ts (694 GB) -> dfly/store_dfly (52 GB)
bash $REPO/install/build_stores.sh check    # both stamps must "match the measured stamp"
```

`store78ts` is read only with `HY4_GK_MOE_SPARSE=1` (section 11); `SKIP_TS=1 ... all` leaves it out, `... ts` builds
it alone (~17 min, ends with `STORE_TS_CHECK OK`). The decode node needs ~2.6 TB for the three stores.

`store78row` symlinks into `store78` by absolute path: keep both where they were built.

### 3.3 Driver

```bash
vi $REPO/cluster.env                         # instance ids, private IPs, region, W
AGENTX_TGZ=<agentx-bench-main.tgz> bash $REPO/install/install_node.sh driver   # only for the AgentX benchmark
```

The AgentX harness is not part of this repository. The tokenizer the harness needs is the text model directory
(download the checkpoint's small files on the driver and run `make_text_model_dir.py` there too).

## 4. Start the servers

### 4.1 One command (from the driver)

```bash
cd $REPO && driver/fresh_pd_dfly.sh mytag
```

It stops every server on both nodes (and checks none is left), waits 80 s, starts the prefill (systemd unit
`pdh-p3-prefill`) and the balancer on the prefill node and the GK + DFly decode on the decode node, waits for the three
`/health` endpoints and sends warm-up requests until three in a row succeed.

First start: both sides compile (prefill ~25 min, decode ~12 min). Later starts read the compile caches: ~10 min.

### 4.2 By hand

On both nodes, make sure nothing is left (and wait 80 s after a stop before starting again):

```bash
systemctl stop pdh-p3-prefill 2>/dev/null; bash $W/hy4gk/gkt/stop_pd_node.sh        # prints "left: 0"
```

Decode node:

```bash
cd $W/hy4gk
gkt/rbg.sh gkdec_manual "export AGENTX=1 ADMIT=push PAGE=512 CTX=262144 TOKENS=4194304; cd dfly && ./pd_dfly.sh decode <PREFILL_IP> <DECODE_IP>"
tail -f logs/gkdec_manual.log
curl -s -o /dev/null -w '%{http_code}\n' http://<DECODE_IP>:30001/health
```

Prefill node:

```bash
systemd-run --unit pdh-p3-prefill --setenv=AGENTX=1 --setenv=HY4CP_CTX_BUCKETS=16384 \
  -p StandardOutput=file:/mnt/nvme/pdh_p3_prefill.log -p StandardError=file:/mnt/nvme/pdh_p3_prefill.log \
  /bin/bash $W/hy4pf/serve/launch_pd_prefill.sh <PREFILL_IP>
curl -s -o /dev/null -w '%{http_code}\n' http://<PREFILL_IP>:30000/health
nohup env HOME=/root BALANCER_HOST=<PREFILL_IP> bash -lc "$W/hy4gk/serve/pd_gk.sh balancer <PREFILL_IP> <DECODE_IP>" \
  > $W/hy4gk/logs/gkbal_manual.log 2>&1 &
```

Smoke test (any machine that reaches `:8000`):

```bash
QHOST=http://<PREFILL_IP> python3 hy4gk/serve/query.py 8000 driver/chat17.json 4      # prints "ids: [...]"
curl -s http://<PREFILL_IP>:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"tencent/Hy4-FP8",
  "messages":[{"role":"user","content":"What is 17*23? Reply with the number only."}],"temperature":0,"max_tokens":16,
  "chat_template_kwargs":{"reasoning_effort":"no_think"}}'                              # content: "391"
```

### 4.3 What the launch sets

| | prefill | decode |
|---|---|---|
| ranks | `--tp-size 64 --ep-size 64` (the runtime lays them out as TP4 x CP16) | `--tp-size 64 --ep-size 64` (GK: 16 slots x CP4) |
| page / context | `--page-size 512 --context-length 262144` | same |
| KV pool | `--max-total-tokens 1572864`, HiCache `--hicache-ratio 4 --hicache-write-policy write_through` | `--max-total-tokens 4194304` |
| chunks | `--chunked-prefill-size 16384 --max-running-requests 4`; `HY4CP_CHUNKS=4096`, `HY4CP_CTX_BUCKETS=16384` (+ 262144), `HY4CP_LIVE_GATHER=1`, `HY4CP_IDX_LIVE_TILES=1 HY4CP_IDX_LIVE_ROWS=1` | `--max-running-requests 16 --cuda-graph-bs-decode 16 --disable-overlap-schedule --disaggregation-decode-extra-slots 0` |
| speculation | - | `--speculative-algorithm DFLASH --speculative-num-draft-tokens 7` (one bucket of 112 rows) |
| sampler | `SGLANG_NEURON_SAMPLER=topk_topp` when `AGENTX=1`, else greedy | same |
| runtimes | `SGLANG_NEURON_EXTERNAL_RUNTIME_PREFILL=serve.runtime:Hy4CPPrefillRuntime` | `SGLANG_NEURON_EXTERNAL_RUNTIME_DECODE=hy4gk_dfly.runtime:Hy4GKDFlyRuntime`, `HY4_GK_ADMIT=push` |
| transfer | `--disaggregation-transfer-backend nixl`, `SGLANG_DISAGGREGATION_NIXL_BACKEND=LIBFABRIC` | same |

`AGENTX=1` also serves the model as `tencent/Hy4-FP8` with metrics and the cache report. A decode environment variable
`HY4_DFLY_SYNTHETIC_AL=<x>` fixes the drafter's accept length at `x` (the benchmark's "golden AL" rule); without it
the real accept length is used.

### 4.4 A healthy decode log

- `Hy4 GK P3: CP64 store dropped before the weights load`
- `Hy4 GK decode: rank r slot s, 78 layers, 262144 positions a slot, weights resident in ...s (resident 19.06 GiB ...)`
- `Hy4 GK DFly decode: rank r, draft layers (61, 65, 69, 73, 77) ...; HBM free (min over ranks) 3.8 GB before warm-up`
- while serving, every 64 steps: `Hy4 DFly: N steps, mean accepted drafts ... (accept length A); last 64 steps ~87 ms each`

## 5. Accuracy evals

On the driver, with the servers started as in section 4 (real accept length):

```bash
# data: GSM8K test (1319), MMLU-Pro (1000 items, seed 0), AIME 2025 (30) as json lists of {"id", "q", "a"} in $EVALDATA
tools/run_evals.sh http://<PREFILL_IP>:8000/v1 /path/to/out            # greedy, no_think, 16 concurrent, ~30 min
python3 tools/eval_acc.py --url http://<PREFILL_IP>:8000/v1 --task aime --data $EVALDATA/aime2025.json \
  --out /path/to/out_s8/aime.jsonl --conc 16 --temperature 0.9 --top-p 1.0 --repeat 8     # AIME x8 sampled, ~30 min
python3 tools/compare_evals.py /path/to/out /path/to/other_out A B     # paired, per item
```

`run_evals.sh` reads `EVALDATA` (default `/mnt/nvme/evaldata`) and `PY` (a Python with `openai`). Greedy decoding on
this stack is not run-to-run deterministic (collectives order), so compare runs item by item, and judge AIME by the
x8 run.

## 6. AgentX

```bash
cd $REPO
DEC_ENV="AGENTX=1 ADMIT=push PAGE=512 CTX=262144 TOKENS=4194304 HY4_DFLY_SYNTHETIC_AL=3.76" \
  RUN=myrun driver/run_agentx_dfly.sh 16 24
tail -f logs/points.log        # START / SERVERS READY / DONE rc=0 | Validated aiperf request error rate: 0/N
python3 tools/compare_points.py docs/results/agentx/trn2_1p1d_gk_dfly_goldenal376_public_sdk234 -- /mnt/nvme/agentx-bench-capped/results_myrun
```

Every concurrency point runs on a freshly started pair (the script does it); a point is about 80-95 minutes (start,
warm-up, 3600 s of measurement, drain). The point environment comes from `agentx/point.env.template`; Hy4 replays the
256K-capped corpus (`agentx/pins.env.capped`).

## 7. Reference results (2 x trn2.48xlarge, Neuron SDK 2.34)

Accuracy (greedy unless noted):

| eval | result |
|---|---|
| GSM8K (1319) | 96.36 % |
| MMLU-Pro (1000) | 84.80 % |
| AIME 2025 (30) | 76.67 % |
| AIME 2025 x8, T 0.9 (240) | 70.0 - 72.5 % (two runs) |

AgentX, accept length fixed at 3.76, 256K-capped corpus, one hour a point, 0 errors (c24 measured before the indexer
change of section 8)
(`docs/results/agentx/trn2_1p1d_gk_dfly_goldenal376_public_sdk234*`):

| | c16 | c24 |
|---|---|---|
| output tok/s per chip (32 chips) | 12.50 - 12.60 | 17.41 |
| TPOT p50 | 23.3 ms | 23.5 ms |
| ITL mean / p90 | 23.7 / 24.4 - 25.5 ms | 24.4 / 26.1 ms |
| TTFT p50 / mean / p90 | 1.72 / 2.98 - 3.04 / 6.96 - 7.27 s | - / 11.0 / 20.5 s |

At c24 the TTFT is the wait for one of the 16 decode slots.

## 8. Where the time goes

Decode (c16): one step is ~87 ms for 16 requests x 7 rows; ~82 ms of it is the kernel.

Prefill, device time of one forward (rank 0, `HY4CP_TIMING=1`), idle:

| 4096-token chunk, new tokens | prior 0 | prior 40K | prior 100K |
|---|---|---|---|
| 1 | 351 ms | 446 ms | 522 ms |
| 300 | 372 ms | 467 ms | 543 ms |
| 2048 | 425 ms | 569 ms | 644 ms |
| 4096 | 556 ms | 625 ms | 702 ms |

A 16384-token chunk takes 0.93 s at 4097 tokens, 1.03 s at 8192 and 1.24 s at 15000 (prior 0). The indexer computes
only the query tiles and row blocks that hold a computed row, and in the 4096 program each TP rank only the tile of
its own rows (`HY4CP_IDX_LIVE_TILES`, `HY4CP_IDX_LIVE_ROWS`, on by default; results are byte-identical to the full
scan, which took 70-150 ms more per 4096 forward and ~70 ms more per 16384 forward of up to 8192 tokens).

TTFT at c16 (balancer receipt to first chunk; `tools/ttft/`): front end (parse, tokenize, dispatch) 3 %, scheduler poll
4 %, queue behind other requests' forwards 60 %, the request's own forwards 28 %, hand-off and first decode step 5 %.
The median request does not queue; the tail is the queue of the serial prefill.

`tools/ttft/` has two logging-only patches (HTTP-side stamps for SGLang, one line per prefill forward for
SGLang-neuron; switched on by `HY4_TTFT_STAMPS=1` or the flag file `/tmp/hy4_ttft_stamps`) and `ttft_split.py`, which
joins them with the balancer's `--trace-file` (`BAL_ENV="BALANCER_TRACE=<file>"` for `fresh_pd_dfly.sh`).

## 9. Troubleshooting

| symptom | cause / fix |
|---|---|
| decode exits while loading weights with `NRT_RESOURCE` | something else holds HBM, or `ADMIT=push` is not set (the push path frees the platform's KV store before the weights load) |
| decode crashes when its pool fills | use `TOKENS=4194304` for the DFly decode |
| decode bus error right after a restart | wait 80 s between stopping and starting the pair |
| a server refuses its compile cache ("built from other NKI kernel sources") | the SGLang-neuron tree changed; both launch scripts re-stamp their cache directories, a manual start needs `python -m sglang_neuron.backend.compile_cache stamp <dir>` |
| all warm-up requests return 400 (top-k / top-p refused) | both servers need `SGLANG_NEURON_SAMPLER=topk_topp` (set by `AGENTX=1`) |
| `hf download` stalls | fetch the file list from the Hub API and download with parallel `curl -C -`, then verify each LFS file's sha256 |
| `pip` installs `torch 2.14.0+cpu` and the NIXL build refuses it | do not add the PyTorch CPU index to the requirements install (the script installs torchvision from it separately) |
| a multi-line command sent through `driver/pd.sh` does nothing | the node's outer shell expands `$(...)`; send scripts base64-encoded (as `fresh_pd_dfly.sh` does) |
| the prefill log shows old lines | systemd's `file:` output does not truncate: `/mnt/nvme/pdh_p3_prefill.log` keeps the tail of earlier runs; filter by timestamp |

## 10. Provenance of the kernel code

The decode kernel package `hy4kern` calls the public `aws-neuron/nki-library` for the attention layer, the indexer,
the MoE expert projections, the dense block, norms and the drafter helpers; `fetch_nkilib.sh` pins the commit and
verifies the patched files. The prefill kernels under `hy4pf/hy4pf/glm_kernels/`, the decode MoE layer
(`hy4kern/moe.py`) and the store sharding functions (`hy4store/weights.py`, `topology.py`) are adapted from the GLM-5.2
Trn2 kernels and host code and are carried in this repository as source.

## 11. Decode v2 switches (off by default)

Two changes to the decode step, ported from the DSv4.1 decode v2 (`dsv41-trn2-pd-decode-v2`). With both off the
decode kernel's IR is the release's (checked on the traced 78-layer program) and so is the host step.

### 11.1 Touched-only routed experts: `HY4_GK_MOE_SPARSE=1`

The release evaluates this rank's 4 whole routed experts on all 128 gathered rows in every MoE layer: 151 MB of expert
weights a layer and rank, whatever is routed. With the switch every rank holds its 1/64 intermediate-column slice of
ALL 256 experts (the TP-sliced store `store78ts`) and evaluates per layer only expert "slots": the experts in order of
the summed routing weight of the step's live rows. A layer runs a compiled number of slots (8-slot groups) and, when
more experts are touched, an overflow region of 8-slot trips for the rest, so no routed expert is dropped and the
result is bitwise the one of a size that never overflows. Selection, gathers and the slot loop are on the device
(`hy4kern/moe_sparse.py`, adapted from DSv4.1's `dsv41gk/moe_sparse.py`); the 64 ranks' partials sum in the layer's
reduce-scatter as before. The dense routed weights are not loaded (HBM as the release).

| | |
|---|---|
| store | `bash install/build_stores.sh ts` (part of `all`): `store78ts`, 694 GB, ~17 min; `HY4_GK_STORE_TS` overrides the path (default: next to `HY4_GK_STORE`). Requantized from the checkpoint at one FP8 scale a layer and projection; the build ends with a check against the checkpoint and `store78row` (`STORE_TS_CHECK OK`: output error 4.4 %, the same as the row-FP8 store's) and drops the page cache (the Neuron runtime's 4 MB host allocations fail at server start behind 700 GB of cached store files) |
| sizes | `HY4_GK_MOE_SIZES`: a table set of `hy4kern/sizes/` (default `agx`: three program variants for <= 4 / 8 / 16 live request slots, mean 104.5 / 148.8 / 183.3 slots a layer, fitted on served AgentX traffic by `tools/moe_sizes_fit.py`; `agx4` adds a variant for one live slot), a JSON path, `full` (256 slots in every layer: the never-overflow reference) or a number. One decode program a variant: +3.5 min of start-up and 0.45-0.6 GB of HBM a rank each (three: 1.49 GB of the 3.8 GB free); the runtime picks the variant of a step from its live request slots |
| order | `HY4_GK_MOE_SP_SHARED_FIRST` (default 1): the shared expert ahead of the slots, its weights prefetched under the dispatch all-gather |
| logs | rank 0: `Hy4 GK MOE_SPARSE: ... experts dropped 0, region_wrong 0, programs disagree 0 ...` every `HY4_GK_MOE_LOG_EVERY` (1024) steps and at any drop; `HY4_GK_MOE_TOUCHED_LOG=<file>`: per step the variant, the live slots and the 77 touched counts (the input of `tools/moe_sizes_fit.py`) |

Checks: `hy4gk/gkt/moe_sparse_unit.py` runs the sparse layer on one logical core against the store bytes and the
checkpoint (`unit:<layer>:<size>[:<live slots>[:<pool>]]`), times it against the dense experts (`ts:` / `dense:`),
profiles it (`UNIT_PROF`), and runs in the NKI simulator on a CPU (`UNIT_SIM=1`).

### 11.2 Launch-ahead: `HY4_GK_QUEUE_DEPTH=2`

Depth 1 (default): a scheduler call builds, launches and reads one step. Depth 2: after reading a step's tokens and
accepting, the call builds and launches the batch's NEXT step before it returns, so the device runs it while the
scheduler processes the results and forms the next batch; the next call starts with the read. It works with the real
acceptance (the accept is on the host before the next step is built). Steps and scheduler calls are decoupled by a
per-request FIFO of committed tokens (a call hands a request up to 7): a request's first call reads two launches (the
one in flight, then one that contains it) and the other requests' extra tokens are handed in the following calls.
Before a new request's KV push may land in a slot, the launch in flight (which may still hold rows of the request
that left the slot) is waited for (`p3.before_transfer`). Lean decode path only (`ADMIT=push`, unfiltered sampling);
a filtered row falls back to the release path.
A queue in DSv4.1's sense (launch BEFORE the previous step is read) is not possible with the real acceptance - the
next step's positions and bonus row depend on the accept - and is not built for the synthetic acceptance either.

### 11.3 Fewer live drafts: `HY4_DFLY_LIVE_DRAFTS=<k>`

Default 6 (all of a request's drafts). With `k` < 6 only the first `k` drafts of a request can be accepted (accept
length at most `k + 1`); with the sparse MoE the rows behind them are not live, so their experts are not touched, and
the size variant is picked for the same number of live rows (`ceil(live slots * (k + 1) / 7)` slots). The kernel's
shape (8 rows a slot, 6 draft heads) does not change, so only the routed experts get cheaper. At the benchmark's fixed
accept length 3.76 a step accepts 2 or 3 drafts, so `k = 4` commits the same tokens; with the real acceptance it cuts
the steps that would accept 5 or 6 drafts (not measured).

AgentX c16, 30 min, accept length 3.76, sparse + depth 2 (12-20, 0 errors in both):

| | 6 live drafts | `HY4_DFLY_LIVE_DRAFTS=4` |
|---|---|---|
| interactivity p50 / p90 | 45.85 / 43.12 tok/s/user | 46.65 / 43.91 |
| TPOT p50 / p90 | 21.81 / 23.19 ms | 21.44 / 22.77 ms |
| step period mean / p50 | 78.32 / 78.86 ms | 76.98 / 76.91 ms |
| experts touched a layer, mean | 140.3 | 120.2 |
| layer-calls that enter the overflow region | 10.2 % | 4.7 % |

### 11.4 Attention: `HY4_GK_GATE_GATHER=tile`, `HY4_GK_PAIR_COPY=gpsimd`

Both default unset (the traced program is then the released one) and read when the kernel is traced; they are in the
library patch. In the released program the compiler places three weight tiles of the query up-projection in the SBUF
region of the output gate's 16-rank all-gather source (the normed rows), so those loads wait for that gather to end.
`HY4_GK_GATE_GATHER=tile` gives the gather a small feature-major source tile of its own (the gather stays where it
is; the output gate orders the gathered tile with one copy instead of 48 transposes). `HY4_GK_PAIR_COPY=gpsimd` puts
the two copies into the latent-pair gather tile on GpSimd. (`HY4_GK_GATE_GATHER=late` issues the gather later
instead: measured, no gain.) Per layer on a 22-layer profile at 16 live slots: selection-reusing layer 844.5 ->
809.5 us, full-indexer layer 1194.0 -> 1154.3 us.

78 layers, sparse + depth 2 + `HY4_DFLY_LIVE_DRAFTS=4`, fresh pair each (12-20):

| | switches unset | `tile` + `gpsimd` |
|---|---|---|
| step period p50 at 1 / 4 / 8 / 12 / 16 live slots (GSM8K loads) | 72.35 / 72.53 / 76.32 / 80.16 / 79.86 ms | 71.05 / 71.22 / 75.25 / 78.65 / 78.39 ms |
| GSM8K (1319, c16) | 96.1 - 96.4 % (earlier runs) | 95.91 %, 96.13 % (two runs) |
| AgentX c16, 30 min, accept length 3.76: interactivity p50 / p90 | 46.65 / 43.91 tok/s/user | 47.48 / 44.66 |
| TPOT p50 / p90 | 21.44 / 22.77 ms | 21.06 / 22.39 ms |
| errors | 0 / 846 | 0 / 847 |

One request at a time the outputs are identical (40 of 40 GSM8K items); under concurrency they differ as two runs of
the same build do. Not run on a device: the dense build with these switches (it compiles), MMLU-Pro, AIME, the 1-hour
AgentX.

### 11.5 Results

Final gates of `HY4_GK_MOE_SPARSE=1 HY4_GK_QUEUE_DEPTH=2` (12-20, SDK 2.34, fresh pair; release = the same day's
code with both switches off):

| | release | sparse + depth 2 |
|---|---|---|
| GSM8K / MMLU-Pro / AIME greedy | 96.36 / 84.80 / 76.67 % | 96.13 / 84.50 / 80.00 % (paired McNemar p 0.65 / 0.77 / 1.00) |
| AIME x8, T 0.9 (240) | 72.50 % | 72.08 % (difference -0.4, 95 % CI [-4.2, +3.3]) |
| AgentX c16, 1 h, accept length 3.76: interactivity p50 / p90 | 42.76 / 40.91 tok/s/user | 45.94 / 43.18 (+7.4 % / +5.5 %) |
| TPOT p50 / p90 | 23.38 / 24.45 ms | 21.77 / 23.16 ms |
| output tok/s per chip | 12.64 | 13.19 |
| TTFT p50 / mean / p90 | 1.72 / 2.98 / 6.96 s | 1.76 / 2.96 / 6.76 s |
| errors | 0 / 1658 | 0 / 1736 |

Experts dropped: 0 in 3.47 M layer-calls (AgentX) and 2.92 M (evals). The step period follows the load: p50 by live
request slots 1 / 4 / 8 / 12 / 16, GSM8K loads: release 85.1 / 85.3 / 85.4 / 87.6 / 86.2 ms, sparse 74.2 / 75.2 / 79.2 /
83.1 / 84.1, sparse + depth 2 72.4 / 73.4 / 77.2 / 80.1 / 82.0. The 30-minute AgentX steps (release / sparse / sparse +
depth 2): step period p50 86.4 / 81.2 / 78.9 ms, interactivity p50 42.7 / 44.8 / 45.9.

What it costs and where it does not help:
- three program variants: ~11 min of NKI tracing at every start (dense: ~4 min) and 2.3 GB of HBM free a rank
  instead of 3.05; the optional `agx4` set adds a one-live-slot variant (68.3 ms at one live slot instead of 74.2) for
  another 0.45 GB and 3.5 min;
- the size tables are fitted on AgentX traffic. Text that touches more experts enters the overflow region more often
  (12 % of the layer-calls on AgentX, 45 % during the AIME x8 run at 16 concurrent): results stay exact, the step gets
  slower. `tools/moe_sizes_fit.py` fits a table set on a `HY4_GK_MOE_TOUCHED_LOG` of the traffic to serve;
- Hy4 routes densely (56 routes a request over 256 experts): at 9-16 live slots a layer touches 150-185 experts on
  average, so the gain shrinks with load (-11 ms a step at 1 live slot, -2 ms at 16).

Result files: `docs/results/agentx/trn2_1p1d_gk_dfly_goldenal376_decode_v2/`.

All switches of this section on (12-21, this branch's code installed on the decode node, one hour and one fresh pair a
point, accept length 3.76, 256K-capped corpus, 0 errors and 0 experts dropped at every point):

```bash
DEC_ENV="AGENTX=1 ADMIT=push PAGE=512 CTX=262144 TOKENS=4194304 HY4_DFLY_SYNTHETIC_AL=3.76 \
  HY4_GK_MOE_SPARSE=1 HY4_GK_MOE_SIZES=agx HY4_GK_QUEUE_DEPTH=2 HY4_DFLY_LIVE_DRAFTS=4 \
  HY4_GK_GATE_GATHER=tile HY4_GK_PAIR_COPY=gpsimd" \
  PF_ENV="HY4CP_IDX_LIVE_TILES=1 HY4CP_IDX_LIVE_ROWS=1" RUN=myrun driver/run_agentx_dfly.sh 4 8 16 24
```

| | c4 | c8 | c16 | c24 |
|---|---|---|---|---|
| interactivity p50 / p90, tok/s/user | 50.22 / 46.76 | 48.94 / 46.05 | 47.46 / 44.47 | 46.76 / 43.95 |
| TPOT p50 / p90, ms | 19.91 / 21.38 | 20.43 / 21.72 | 21.07 / 22.49 | 21.39 / 22.75 |
| output tok/s per chip (32 chips) | 4.26 | 7.38 | 13.51 | 18.83 |
| TTFT p50 / mean / p90, s | 1.17 / 1.60 / 2.56 | 1.31 / 1.64 / 2.42 | 1.76 / 2.94 / 6.63 | 7.53 / 9.09 / 18.87 |
| successful requests | 488 | 982 | 1779 | 2460 |
| live request slots, mean | 2.66 | 4.71 | 8.89 | 12.73 |
| decode step period, mean | 71.77 ms | 73.12 ms | 76.16 ms | 78.20 ms |

Against the release at c16 (42.76 / 40.91 tok/s/user, TPOT p50 23.38 ms, 12.64 tok/s per chip): interactivity p50
+11.0 %, TPOT p50 -9.9 %, throughput +6.9 %. The first attempt of the c24 point ended 14 minutes into the point with a
collectives hang on the prefill node (`HANG_ON_COLLECTIVES` in the kernel log of all 64 ranks; the prefill code is the
release's); the table has the re-run on a fresh pair. Result files:
`docs/results/agentx/trn2_1p1d_gk_dfly_goldenal376_decode_v2_final/`.

### 11.6 Other tools

`HY4_GK_STEP_LOG=<file>` + `hy4gk/gkt/step_log.py`: the step period by live request slots.
`HY4_GK_STREAMS_DUMP=<dir>` (debug, changes the program) + `hy4gk/gkt/streams_cmp.py`: per-layer cosine of a
request's first step between two records named explicitly (never `first0_slot0.npy`: the server's warm-up request,
which has no transferred KV).
