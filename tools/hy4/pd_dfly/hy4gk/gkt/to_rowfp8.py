"""to_rowfp8.py <block store> <row store>: requantize a one-node store's routed and shared experts from 128x128
block FP8 to row FP8 (one fp32 scale per output column over the whole contraction, max |w| -> 240, trn2 legacy
e4m3), the GLM production moe_tkg format. Other files are symlinked."""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import ml_dtypes, numpy as np

E4 = ml_dtypes.float8_e4m3
SRC, DST = Path(sys.argv[1]), Path(sys.argv[2])
MOE = ("routed_gate_up_weights_all", "routed_down_weights_all", "shared_gate_up_weights_all", "shared_down_weights_all")


def gate_up(w8, sc):  # [E, H, 2, I] uint8, [E, 2, I/128, H/128] -> row [E, H, 2, I], [E, 2, I]
    w = w8.view(E4).astype(np.float32) * np.transpose(sc, (0, 3, 1, 2)).repeat(128, 1).repeat(128, 3)
    s = np.abs(w).max(1) / 240.0  # [E, 2, I]
    s = np.where(s > 0, s, 1.0).astype(np.float32)
    return (w / s[:, None]).astype(E4).view(np.uint8), s


def down(w8, sc):  # [E, I, H], [E, H/128, I/128] -> row [E, I, H], [E, H]
    w = w8.view(E4).astype(np.float32) * np.transpose(sc, (0, 2, 1)).repeat(128, 1).repeat(128, 2)
    s = np.abs(w).max(1) / 240.0  # [E, H]
    s = np.where(s > 0, s, 1.0).astype(np.float32)
    return (w / s[:, None, :]).astype(E4).view(np.uint8), s


def rank(d):
    src, dst = SRC / d, DST / d
    dst.mkdir(parents=True, exist_ok=True)
    skip = set(MOE) | {m.replace("weights_all", "weights_scale_all") for m in MOE}
    for f in os.listdir(src):
        if f[:-4] not in skip and not (dst / f).exists():
            os.symlink(src / f, dst / f)
    for kind in ("routed", "shared"):
        gu = np.load(src / f"{kind}_gate_up_weights_all.npy", mmap_mode="r")
        gus = np.load(src / f"{kind}_gate_up_weights_scale_all.npy", mmap_mode="r")
        dn = np.load(src / f"{kind}_down_weights_all.npy", mmap_mode="r")
        dns = np.load(src / f"{kind}_down_weights_scale_all.npy", mmap_mode="r")
        L = gu.shape[0]
        out = [gate_up(np.asarray(gu[l]), np.asarray(gus[l])) for l in range(L)]
        np.save(dst / f"{kind}_gate_up_weights_all.npy", np.stack([o[0] for o in out]))
        np.save(dst / f"{kind}_gate_up_weights_scale_all.npy", np.stack([o[1] for o in out]))
        out = [down(np.asarray(dn[l]), np.asarray(dns[l])) for l in range(L)]
        np.save(dst / f"{kind}_down_weights_all.npy", np.stack([o[0] for o in out]))
        np.save(dst / f"{kind}_down_weights_scale_all.npy", np.stack([o[1] for o in out]))
    return d


if __name__ == "__main__":
    cfg = json.loads((SRC / "store_config.json").read_text())
    for kind in ("routed", "shared"):
        g = cfg["spec"][f"{kind}_gate_up_weights_scale_all"]["shape"]  # [L, E, 2, I/128, H/128]
        cfg["spec"][f"{kind}_gate_up_weights_scale_all"]["shape"] = [g[0], g[1], 2, g[3] * 128]
        dsh = cfg["spec"][f"{kind}_down_weights_scale_all"]["shape"]  # [L, E, H/128, I/128]
        cfg["spec"][f"{kind}_down_weights_scale_all"]["shape"] = [dsh[0], dsh[1], dsh[2] * 128]
    cfg["format"] = cfg["format"].replace("blockfp8", "rowfp8")
    DST.mkdir(parents=True, exist_ok=True)
    (DST / "store_config.json").write_text(json.dumps(cfg, indent=1))
    ranks = sorted(d for d in os.listdir(SRC) if d.startswith("rank"))
    with Pool(32) as p:
        for d in p.imap_unordered(rank, ranks):
            print("done", d, flush=True)
