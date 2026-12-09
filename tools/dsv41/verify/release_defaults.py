"""release_defaults.py: the release switches whose values became code defaults in this checkout, and the check that
the checkout's model code is the release sources with exactly those defaults changed.

    python tools/dsv41/verify/release_defaults.py check <prefill tree> <dsv41gk dir> <dsv41serve dir>

  <prefill tree>   the released prefill tree (cp_split11: holds dsv41cp/ and dsv41pf/)
  <dsv41gk dir>    the released decode GK package directory (cand_1208)
  <dsv41serve dir> the released serving glue package directory

For every released *.py the check applies TABLE to the release source (the default argument of each
os.environ.get(NAME, default) read of a TABLE name, nothing else) plus the EXTRA edits and compares the result with
this checkout's file byte for byte. It lists REMOVED release modules and files only this checkout has (ADDED), and
fails on anything else. Host only (ast), no device.

TABLE: name -> (release source default, release value = this checkout's default). The release value is the one the
release ran with on every role that reads the switch (tools/dsv41/README.md, "Release switches")."""
import ast
import os
import sys

TABLE = {
    # prefill engine, cp_split11
    "DSV41CP_TAIL_SPLIT": ('"0"', '"1"'), "DSV41CP_BATCH_FINALS": ('"0"', '"1"'),
    "DSV41PF_HC_NKI": ('"0"', '"1"'), "DSV41PF_FRONT_NKI": ('"0"', '"1"'), "DSV41PF_SHARED_NKI": ('"0"', '"1"'),
    "DSV41PF_MOE_NOPAD": ('"0"', '"1"'), "DSV41PF_QB_NKI": ('"0"', '"1"'), "DSV41PF_OPATH_NKI": ('"0"', '"1"'),
    "DSV41PF_ROUTE_NKI": ('"0"', '"1"'), "DSV41PF_FFN_ACTQ_NKI": ('"0"', '"1"'), "DSV41PF_IFRONT_NKI": ('"0"', '"1"'),
    "DSV41CP_KV8": ('"0"', '"ci"'), "DSV41CP_KV8_READ8": ('"0"', '"1"'), "DSV41PF_MOE_W8MIX": ('"0"', '"1"'),
    "DSV41CP_WINHEAD": ('"0"', '"1"'), "DSV41CP_WINHEAD_EARLY": ('"0"', '"1"'),
    "DSV41CP_KV8_CHECK_EVERY": ('"1"', '"256"'), "DSV41CP_ENC2": ('"0"', '"1"'), "DSV41CP_FENCE": ('"0"', '"enc"'),
    "DSV41PF_NO_MODULE_REUSE": ('"0"', '"1"'), "DSV41CP_CMASK_ONCE": ('"0"', '"1"'), "DSV41PF_BL_SPLIT": ('"0"', '"1"'),
    "DSV41CP_STUB": ('"1"', '"0"'),
    # serving glue (the same value on both roles, or read on one role only)
    "DSV41_PF_ENGINE": ('"pf"', '"cp"'), "DSV41_XFER_DEVICE": ('"0"', '"1"'), "DSV41_XFER_FP8": ('"0"', '"1"'),
    "DSV41_PF_AGE_PASSES": ('"60"', '"250"'), "DSV41CP_DEFER_WARM": ('"0"', '"1"'),
    # decode GK (decode role only)
    "DSV41_ATTN_FP8": ('"0"', '"1"'), "DSV41_EMIT_LOGITS": ('"0"', '"1"'), "DSV41_ENGRAM": ('"host"', '"device"'),
}
# edits TABLE's rule does not cover: (file, release text, this checkout's text)
EXTRA = [
    # the fence mode was read a second time as os.environ[...]: with the default now "enc" it must not need the variable
    ("dsv41cp/engine.py", 'self._install_fence(os.environ["DSV41CP_FENCE"])',
     'self._install_fence(os.environ.get("DSV41CP_FENCE", "enc"))'),
]
# release modules this checkout does not carry (unreachable from the serving entry points and the kept tests)
REMOVED = {"dsv41serve/pd.py", "dsv41pf/server.py", "dsv41pf/compare.py", "dsv41pf/kernels/skew.py"}
ADDED = {"dsv41gk/__init__.py"}


def flipped(text: str, rel: str):
    """The release source ``text`` with TABLE applied; raises on a read of a TABLE name in a form TABLE cannot cover."""
    lines, edits = text.split("\n"), []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) \
                and node.args[0].value in TABLE:
            fn = ast.get_source_segment(text, node.func) or ""
            if not (fn.endswith("environ.get") and len(node.args) == 2):
                raise ValueError(f"{rel}:{node.lineno}: {ast.get_source_segment(text, node)}")
            a = node.args[1]
            old, new = TABLE[node.args[0].value]
            if ast.get_source_segment(text, a) != old or a.lineno != a.end_lineno:
                raise ValueError(f"{rel}:{node.lineno}: default {ast.get_source_segment(text, a)}, expected {old}")
            edits.append((a.lineno, a.col_offset, a.end_col_offset, new))
    for ln, c0, c1, new in sorted(edits, reverse=True):
        b = lines[ln - 1].encode()  # ast columns are utf-8 byte offsets
        lines[ln - 1] = (b[:c0] + new.encode() + b[c1:]).decode()
    out = "\n".join(lines)
    for f, old, new in EXTRA:
        if rel == f:
            if out.count(old) != 1:
                raise ValueError(f"{rel}: EXTRA text not found exactly once: {old}")
            out = out.replace(old, new)
    return out, len(edits)


def pyfiles(root: str, pkg: str) -> dict:
    out = {}
    for r, ds, fs in os.walk(root):
        ds[:] = [d for d in ds if d != "__pycache__"]
        for f in fs:
            if f.endswith(".py"):
                p = os.path.join(r, f)
                out[os.path.join(pkg, os.path.relpath(p, root))] = p
    return out


def check(prefill_tree: str, gk_dir: str, serve_dir: str) -> int:
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "sglang_neuron", "models", "dsv41")
    rel = {}
    for pkg, root in (("dsv41cp", os.path.join(prefill_tree, "dsv41cp")), ("dsv41pf", os.path.join(prefill_tree, "dsv41pf")),
                      ("dsv41gk", gk_dir), ("dsv41serve", serve_dir)):
        rel.update({k: v for k, v in pyfiles(root, pkg).items()
                    if pkg != "dsv41gk" and pkg != "dsv41serve" or os.sep not in os.path.relpath(v, root)})
    mine = {}
    for pkg in ("dsv41cp", "dsv41pf", "dsv41gk", "dsv41serve"):
        mine.update(pyfiles(os.path.join(here, pkg), pkg))
    bad = flips = same = 0
    for k in sorted(set(rel) | set(mine)):
        if k not in mine:
            print(("REMOVED " if k in REMOVED else "MISSING ") + k)
            bad += k not in REMOVED
            continue
        if k not in rel:
            print(("ADDED " if k in ADDED else "UNEXPECTED ") + k)
            bad += k not in ADDED
            continue
        try:
            want, n = flipped(open(rel[k]).read(), k)
        except ValueError as e:
            print(f"UNHANDLED {e}")
            bad += 1
            continue
        if want != open(mine[k]).read():
            print(f"DIFFERENT {k}: not the release source with the TABLE defaults")
            bad += 1
        else:
            flips += n
            same += 1
    print(f"files equal to the release source with the release defaults: {same}; default reads changed: {flips}; "
          f"problems: {bad}")
    print("RELEASE_DEFAULTS_CHECK " + ("PASS" if not bad else "FAIL"))
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "check":
        sys.exit(__doc__)
    sys.exit(check(*sys.argv[2:]))
