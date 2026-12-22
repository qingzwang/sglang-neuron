"""make_meta_agg.py <out metadata.toml> <gsm8k> <mmlu-pro> <aime x8> [--rev R] [--submitter S] [--team T]: metadata of
an aggregated one-node AgentX submission (pkg_agg.sh). The text describes serve_agg.sh's default configuration; the
accuracy numbers (the same configuration with real acceptance, evals/evals_agg.sh) go into the notes."""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("gsm")
ap.add_argument("mmlu")
ap.add_argument("aime")
ap.add_argument("--rev", default="unknown")
ap.add_argument("--submitter", default="<submitter>")
ap.add_argument("--team", default="<team>")
a = ap.parse_args()
out, gsm, mmlu, aime, rev = a.out, a.gsm, a.mmlu, a.aime, a.rev
meta = f'''submitter = "{a.submitter}"
team = "{a.team}"

description = "DeepSeek-V4.1-Flash FP8 on ONE trn2.48xlarge with SGLang-neuron, aggregated (prefill + decode on the same 64 ranks, one server, no disaggregation), EP64 dense experts, 1M context, DSpark spec decoding at golden AL 3.51, FP8 KV, HiCache host DRAM, Neuron SDK 2.34"

hardware_details = "trn2.48xlarge x1 (16 Trainium2 chips, LNC2 = 64 logical NeuronCores), one SGLang server on all 64 ranks"

server_launch_command = """
# Code: branch dsv41-trn2-agg-clean of github.com/qingzwang/sglang-neuron at {rev}, installed with
# tools/dsv41/verify/install_clean.sh (manifest verified); public aws-neuron/nki-library at the pinned commit +
# tools/dsv41/third_party/nkilib_dsv41.patch (fetch_nkilib.sh). Stores built on the node (tools/dsv41/pd/build_stores.sh).
# Started by tools/dsv41/pd/fresh_agg.sh -> start_node.sh agg -> serve_agg.sh with its defaults (DSV41_CTX=1048576,
#   AGG_TOKENS=3145728, DSV41_AGG_SHARE=moe,engram,cbuf,attn,router,sh8,fr8,eg8, DSV41CP_BATCH_FINALS=0, DSV41_AGG=1,
#   DSV41_MOE_SPARSE=0, the decode role's Neuron runtime settings) and DSV41_SYNTHETIC_AL=3.51 HICACHE_RATIO=8
#   SGLANG_NEURON_HICACHE_STATS=1; --prefill-decode-interval not set (SGLang default 0).
python -m sglang.launch_server --model-path $MODEL_DIR --chat-template $CT --speculative-draft-model-path $MODEL_DIR \\\\
  --tp-size 64 --ep-size 64 --page-size 512 --context-length 1048064 \\\\
  --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --disable-overlap-schedule --watchdog-timeout 3600 \\\\
  --enable-metrics --enable-cache-report --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \\\\
  --chunked-prefill-size 16384 --max-prefill-tokens 16384 --schedule-policy shortest-prefill-first \\\\
  --max-running-requests 16 --max-total-tokens 3145728 --mem-fraction-static 0.6 \\\\
  --enable-hierarchical-cache --hicache-ratio 8 --hicache-write-policy write_through --host 0.0.0.0 --port 30000
"""

fresh_server_per_point = true

notes = """
DeepSeek-V4.1-Flash aggregated on ONE trn2.48xlarge: one SGLang-neuron server without --disaggregation-mode on 64 ranks (16 chips x 4
logical cores, LNC2; Neuron TP 64 / EP 64; the TP / EP fields count chips: TP=16, EP=16, 16 chips in total). DSV41_AGG=1 builds both
engines in each rank's model host: the dsv41cp prefill engine (ENC2 device Engram, W8MIX MoE, FP8 KV records, no batched finals) on the
decode GK's tensors (EP64 dense experts, Engram shards, FP8 wq_b / wo_a / wo_b, bf16 router; FP8 shared expert / wq_a / wkv / Engram
projection in the prefill), and the decode GK (dense experts, 16 slots, 1M-token context, queued launches at depth 2). SGLang's
scheduler interleaves EXTEND and DECODE forwards; after a final prefill chunk a local 64-rank hand-off program (one world all-gather,
no all-to-all) stages the FP8 KV records in the decode's staging buffer and the slot's chip converts them at admission. Device memory
(measured build) 22.42 GiB a core at READY, 22.49 at peak (of 24). DSPARK drafter with synthetic acceptance at the InferenceX golden AL 3.51 (drafting
and verification run, accepted positions are forced, so the text is not the model's). HiCache host tier: ratio 8 x the 3,145,728-token
device pool.
Software: Deep Learning AMI Neuron SDK 2.34.0 (neuronx-cc 2.29.16866, NKI 0.8.0, torch-neuronx 2.14.3.1, runtime 2.36.8, driver
2.32.6), SGLang at the revision pinned by sglang-neuron, public aws-neuron/nki-library at the pinned commit.
Client: agentx-bench client (pinned InferenceX 8daf7a25), full corpus, 3600 s. Fresh server per point (stopped and restarted with the
full warm-up before each point).
Accuracy of the same server configuration with real acceptance (fresh server, clean install): GSM8K {gsm} (1,319),
MMLU-Pro {mmlu} (standard 1,000 questions), AIME 2025 x8 pooled {aime} (720).
The server_metrics_export.json in this package was reduced to the SGLang metric families the InferenceX SGLang adapter and the
agentx-bench tools read (prompt/generation/cached tokens, cache hit rate, token usage, max total tokens, HiCache host used/total
tokens, realtime tokens); the other exported families (per-rank histograms of 64 ranks) were removed. Nothing else was edited and the
aggregate recomputed by package_submission.py is unchanged.
This package holds points of one build and one configuration, each on a fresh server.
"""
'''
open(out, "w").write(meta)
print("wrote", out)
