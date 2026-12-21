# SPDX-License-Identifier: Apache-2.0
"""The aggregated server's local hand-off (DSV41_AGG=1, dsv41serve.agg): one 16K-position piece of a finished prefill's
FP8 KV records, from the prefill stores of every rank into kv_stage on every rank, at the byte offsets the P3 push
writes (dsv41serve.xfer_p3.plan / dsv41gk.kvstage.stage_layout). All 64 ranks run this one program (no all-to-all:
one world all-gather, then static reorder DMAs).

local [K = 32 pages, W] bf16: this rank's items of the piece's 32 pool pages, the eight staged regions side by side
(cmp1 | cmp2_0..2 | idx1 | idx2_0..2; regions = ((col0, width, replicated, core), ...)). Prefill rank r = 4c + t holds,
of page k, block s = 16k + c: its CMP1 / CMP2_g sub-block t (destination item 4s + t = 64k + r) and the block's IDX
tiles (TP-replicated; destination tile s = 16k + c, taken from replica t = k % 4 as the P3 push does).
After the world all-gather (row r * K + k = rank r's page k) every region is K reorder DMAs through SBUF into
kv_stage, whose piece base comes at run time: offs int32 [1, 8] = each region's first item of the piece in 64-byte
stage rows (the scalar offset of the [bytes / 64, 32] bf16 view, as dsv41gk.kv_convert addresses it). The two cores of
the logical rank split the regions (core 0: cmp1 + idx, core 1: cmp2). kv_stage is aliased in place."""
import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

_HW = {"dge_mode": nisa.dge_mode.hwdge}


def _stage32(t):
    n = 1
    for d in t.shape:
        n *= d
    return t.reshape((n,)).view(nl.bfloat16).reshape((n // 64, 32))


@nki.jit
def agg_handoff_kernel(local, offs, kv_stage, world_cells, regions, tp, tag):
    K, W = local.shape
    R = len(world_cells[0])
    cpn = R // tp
    st = _stage32(kv_stage)
    wg = ncc.ReplicaGroup([list(c) for c in world_cells])
    allg = nl.ndarray((R * K, W), dtype=local.dtype, buffer=nl.shared_hbm, name=f"{tag}_all")
    ncc.all_gather(srcs=[local], dsts=[allg], replica_group=wg, collective_dim=0)
    prg = nl.program_id(0)
    lh = nl.ndarray((1, len(regions)), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_offs")
    nisa.dma_copy(dst=lh, src=offs)
    maxw = max(r[1] for r in regions)
    bufs = [nl.ndarray((R, maxw), dtype=local.dtype, buffer=nl.sbuf, name=f"{tag}_b{i}") for i in range(2)]
    n = 0
    for j, (col0, w, rep, core) in enumerate(regions):
        if core != prg:
            continue
        t = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_o{j}")
        nisa.tensor_scalar(dst=t, data=lh[0:1, j:j + 1], op0=nl.add, operand0=0)
        b = nisa.scalar_load(t)
        for k in range(K):
            buf = bufs[n % 2]
            n += 1
            if not rep:  # items 64 k + r <- rank r's page k
                nisa.dma_copy(dst=buf[0:R, 0:w], src=allg.ap(pattern=[[K * W, R], [1, w]], offset=k * W + col0),
                              name=f"{tag}_ld{j}_{k}")
                nisa.dma_copy(dst=st.ap(pattern=[[w, R], [1, w]], offset=k * R * w, scalar_offset=b, indirect_dim=0),
                              src=buf[0:R, 0:w], name=f"{tag}_st{j}_{k}", **_HW)
            else:  # tiles 16 k + c <- rank 4 c + k % 4's page k
                nisa.dma_copy(dst=buf[0:cpn, 0:w],
                              src=allg.ap(pattern=[[tp * K * W, cpn], [1, w]], offset=((k % tp) * K + k) * W + col0),
                              name=f"{tag}_ld{j}_{k}")
                nisa.dma_copy(dst=st.ap(pattern=[[w, cpn], [1, w]], offset=k * cpn * w, scalar_offset=b,
                                        indirect_dim=0), src=buf[0:cpn, 0:w], name=f"{tag}_st{j}_{k}", **_HW)
    # (no core barrier: nothing in the kernel reads kv_stage after the stores; ctx_into's in-place outputs have none)
    return kv_stage
