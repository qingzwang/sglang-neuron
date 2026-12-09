"""Build the Engram compressed token map once on a node (tokenizer-derived, not weights): writes
$DSV41CP_ENGRAM_TOKEN_MAP (default /mnt/nvme/dsv41/store/engram_token_map.npy), the file dsv41gk.host.SlotHash caches.
    python tests_cp/build_token_map.py"""
import os, sys
import numpy as np
sys.path.insert(0, "/mnt/nvme/dsv41/hf/inference")
import engram as E  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
out = os.environ.get("DSV41CP_ENGRAM_TOKEN_MAP", "/mnt/nvme/dsv41/store/engram_token_map.npy")
tok = AutoTokenizer.from_pretrained("/mnt/nvme/models/DeepSeek-V4.1-Flash")
tm, n = E.build_compressed_token_map(tok)
os.makedirs(os.path.dirname(out), exist_ok=True)
np.save(out + ".tmp.npy", np.asarray(tm, dtype=np.int64)); os.replace(out + ".tmp.npy", out)
print(f"TOKEN_MAP_OK {out} entries {len(tm)} compressed vocab {n}")
