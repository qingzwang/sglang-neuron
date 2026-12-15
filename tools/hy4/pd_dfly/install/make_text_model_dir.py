#!/usr/bin/env python3
"""make_text_model_dir.py <Hy4-FP8 dir> <text dir>: the text-only model directory the servers load.

Every file of the downloaded checkpoint (huggingface.co/tencent/Hy4-FP8) is symlinked, except config.json, which is
install/hy4_text_config.json: the checkpoint's ``text_config`` flattened to a causal LM config (architecture
HYV4ForCausalLM, model_type hy_v4, no vision tower and no image / video token ids, an explicit ``layer_types`` list).
The script refuses a checkpoint whose text_config disagrees with that file. No weight is read or copied.
"""
import json
import os
import sys

src, dst = (os.path.abspath(p) for p in sys.argv[1:3])
here = os.path.dirname(os.path.abspath(__file__))
text = json.load(open(os.path.join(here, "hy4_text_config.json")))
orig = json.load(open(os.path.join(src, "config.json")))
tc = orig.get("text_config", orig)
skip = {"architectures", "model_type", "dtype", "torch_dtype", "transformers_version", "use_cache", "layer_types"}
bad = {k: (tc[k], text[k]) for k in text if k in tc and k not in skip and tc[k] != text[k]}
if bad:
    sys.exit(f"{src}/config.json disagrees with install/hy4_text_config.json: {bad}")
os.makedirs(dst, exist_ok=True)
for name in sorted(os.listdir(src)):
    link = os.path.join(dst, name)
    if name == "config.json" or name.startswith("."):
        continue
    if os.path.islink(link):
        os.unlink(link)
    if not os.path.exists(link):
        os.symlink(os.path.join(src, name), link)
with open(os.path.join(dst, "config.json"), "w") as f:
    json.dump(text, f, indent=2)
    f.write("\n")
print(f"{dst}: {len(os.listdir(dst))} entries, {sum(k in tc for k in text)} config keys checked against the checkpoint")
