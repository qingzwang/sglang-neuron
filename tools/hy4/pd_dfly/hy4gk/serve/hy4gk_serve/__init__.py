"""The Hy4 one-node decode giga kernel served by sglang-neuron as an external decode runtime.

Launch: SGLANG_NEURON_EXTERNAL_RUNTIME_DECODE=hy4gk_serve.runtime:Hy4GKDecodeRuntime (and on a PD decode role
SGLANG_NEURON_SKIP_GRAPH_WEIGHTS=decode), HY4_GK_STORE=<one-node store>, this directory, the hy4gk source and the
kernel library on PYTHONPATH (launch_gk.sh)."""
