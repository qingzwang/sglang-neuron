"""kvstage.py: the decode staging buffer kv_stage of FP8-KV Stage A (contract v1.1 records).
Pure Python (the prefill imports it too: no torch / neuron). One kv_stage (uint8) on each decode rank = one slot
(slot = rank // 4; the slot's 4 ranks each hold a full replica). Regions at ABSOLUTE positions, so a push of rows
[R, P) lands where the admit's conversion reads it; regions 4 KiB aligned.

stage_layout(ctx) -> {xfer_p3 region name: (byte offset of item 0, item bytes, items)}:
  cmp1      comp_r1 rows in 8-row items (8 x 576 B)            items ctx / 8
  cmp2_g    comp_r2[g] rows in 4-row items (4 x 576 B)          items ctx / 2 / 4
  idx1      idxk_r1 pair tiles of 32 keys (4224 B)              items ctx / 32
  idx2_g    idxk_r2[g] pair tiles of 16 keys (2112 B)           items ctx / 2 / 16
plus "_total": (total bytes, 0, 0)."""

COMP_ROW = 576  # 512 e4m3fn code bytes (e2m1-grid values) + 32 bf16 per-16 scales
KB1, KB2 = 32, 16  # keys a tile: IDX1, IDX2 (contract v1.1)


def stage_layout(ctx: int) -> dict:
    out, off = {}, 0

    def put(name, item_bytes, items):
        nonlocal off
        out[name] = (off, item_bytes, items)
        off += -(-item_bytes * items // 4096) * 4096

    put("cmp1", 8 * COMP_ROW, ctx // 8)
    for g in range(3):
        put(f"cmp2_{g}", 4 * COMP_ROW, ctx // 2 // 4)
    put("idx1", 132 * KB1, ctx // KB1)
    for g in range(3):
        put(f"idx2_{g}", 132 * KB2, ctx // 2 // KB2)
    out["_total"] = (off, 0, 0)
    return out


# ---- DSV41_AGG cut A (tools/dsv41/README.md, aggregated): kv_stage sized to the prefill's gathered-context buffers
PIECE = 16384  # positions a hand-off program call stages (dsv41serve.agg.PIECE)


def _al(n: int) -> int:
    return -(-n // 4096) * 4096


def agg_cbuf_regions(maxp: int) -> list:
    """The aggregated server's prefill gathered-context buffers (dsv41cp.engine, FP8 readers) packed into kv_stage:
    [(name, byte offset, bytes)] for a context bucket of maxp positions (a multiple of 512): comp1 [maxp, 288] bf16,
    comp2 [maxp / 2, 288] bf16, tiles1 [maxp / 32, 66 x 32] bf16, tiles2 [maxp / 32, 66 x 16] bf16, keys1 [maxp, 128]
    fp8, keys2 [maxp / 2, 128] fp8; each 4 KiB aligned."""
    out, off = [], 0
    for name, n in (("comp1", maxp * COMP_ROW), ("comp2", maxp // 2 * COMP_ROW), ("tiles1", maxp // 32 * 132 * KB1),
                    ("tiles2", maxp // 32 * 132 * KB2), ("keys1", maxp * 128), ("keys2", maxp // 2 * 128)):
        out.append((name, off, n))
        off += _al(n)
    return out


def agg_window(ctx: int):
    """Cut A: None (the full stage_layout(ctx) kv_stage, the release layout) unless DSV41_AGG=1 and
    DSV41_AGG_STAGE_WIN is not 0. Else (win, kv_stage bytes): kv_stage holds the prefill's packed gathered-context
    buffers (agg_cbuf_regions(ctx)) and, at other times, the decode's records of a WINDOW of win positions
    (stage_layout(win), positions [w0, w0 + win) at item (x - w0) / ...): a hand-off of more than win positions is
    staged and converted window by window. win: DSV41_AGG_STAGE_WIN positions (a multiple of PIECE), 'auto' / unset:
    the largest multiple of PIECE whose stage_layout fits the prefill's buffers (737,280 at ctx 1M: one window for
    every prompt below that)."""
    import os

    if os.environ.get("DSV41_AGG", "0") != "1":
        return None
    raw = os.environ.get("DSV41_AGG_STAGE_WIN", "auto")
    if raw == "0":
        return None
    regs = agg_cbuf_regions(ctx)
    cb = regs[-1][1] + _al(regs[-1][2])
    if raw == "auto":
        win = ctx
        while win > PIECE and stage_layout(win)["_total"][0] > cb:
            win -= PIECE
    else:
        win = int(raw)
    if win % PIECE or not 0 < win <= ctx:
        raise ValueError(f"DSV41_AGG_STAGE_WIN={raw}: a multiple of {PIECE} up to the context {ctx}")
    return win, max(cb, stage_layout(win)["_total"][0])
