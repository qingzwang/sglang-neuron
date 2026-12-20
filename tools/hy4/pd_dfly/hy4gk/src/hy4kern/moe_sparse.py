"""moe_sparse.py: touched-only routed experts of the Hy4 decode MoE layer (HY4_GK_MOE_SPARSE=1, default 0; GK code).

Ported from the DSv4.1 decode v2 kernel (sglang_neuron/models/dsv41/dsv41gk/moe_sparse.py of the branch
dsv41-trn2-pd-decode-v2 of this repository) to Hy4's shapes: 256 experts (two 128-blocks instead of three), slice
width 32 (64-byte gate | up cells, no pad), H / 2 = 3072 (24 chunks a partition, 6 down accumulators), 8 slots a
gate/up group (two down chunks of 4 slots = 128 intermediate columns: every partition of a down tile is used). It
uses nki.isa / nki.language only.

The dense layer (moe.py, HY4_GK_MOE_SPARSE=0) evaluates this rank's 4 whole experts on all 128 gathered rows. Here
every rank holds its 1/64 column slice (32 of 2048 intermediate columns) of ALL 256 experts (hy4store/store_moe_ts.py)
and evaluates, per layer, S_l "slots" in a static loop (S_l COMPILED per layer, a multiple of 8: the per-variant size
table of moe_sizes.py) plus one runtime region for the touched experts beyond S_l, so no routed expert is ever dropped.

  slots     the experts in order of their summed LIVE-row routing weight, ties to the lower id. The first S_l run in
            the static loop; fewer touched experts than S_l: the rest are distinct untouched ones (pads, zero
            affinity: exact zeros). More: the overflow region (below) evaluates the ones ranked S_l and beyond.
  select()  all of it on the device from the gathered affinities [128, 256] (the dispatch all-gather's result) and
            the live-row mask (host, per call; idle slots and pad rows 0): keys by one matmul, rank by compares, the
            one-hot, the compacted affinities affK [T, S], the slot ids, and the offset tiles of the batched indirect
            gathers (column-major, 8 slots a gate/up gather = 1024 descriptors, 2 chunks a down gather = 256).
            Every rank computes the same selection from the same gathered tile: nothing new is exchanged.
  routed_rows()  whole 8-slot groups a physical core: the groups alternate between the two LNC2 programs (program p
            takes group odd + 2 s + p of step s; an odd group count runs its first group split by input lane with a
            pair exchange). A program gathers BOTH lanes' gate/up rows of its group (the peer lane's rows are the same
            store tensor at +-128 rows), accumulates the two lanes in two PSUM tiles (each lane has its own FP8 row
            scales), sums them, runs SwiGLU with the clamps and the slot's affinity folded in BEFORE the down
            projection, and sends the transposed bf16 h of its 2 down chunks (64 KB) to the peer once a step. The down
            projection is split by OUTPUT half: both programs run every chunk's down matmuls, in global chunk order,
            all slots of the layer in one fp32 accumulation (6 PSUM banks), one scale a layer -> this program's
            [T, H / 2] bf16 half of the rank's partial (the 64 ranks' partials sum to the routed output in the layer's
            reduce-scatter, as the dense layer's).
  overflow  one nl.fori_loop(0, n) a layer after the static loop, n = ceil(max(touched - S_l, 0) / 8): trip i
            evaluates the slots ranked S_l + 8 i .. S_l + 8 i + 7 by the same rule (offset tiles and affinities built
            in the trip from the layer's rank vector), gathers into the layer's one destination tensor (no new DGE
            address-table entry) and continues the SAME fp32 down sums: the result is the one of a size that never
            overflows. Both programs and all 64 ranks compute n from the same gathered affinities and live mask by the
            same instructions. The touched output is [77, 4]: per program (touched, n).

Not bitwise against the dense layer by construction (requantized store, affinity before the down projection, one fp32
accumulation over all slots, rows that are not live get no routed output).

Measured alternatives that are not in this file (one-rank bench on SDK 2.34, even group counts 112 .. 208 slots):
one 2048-descriptor gather for a group's rows of both lanes instead of two of 1024: +5 us a layer (the first group's
matmuls wait for the whole gather); overflow trips added to the bf16 partial instead of an fp32 copy of the down sums
before the region: no gain (-6 .. +7 us), and it gives up the bitwise never-overflow property.
An ODD number of 8-slot groups costs ~22 us a layer more than the next even one (its first group runs split by
input lane with a pair exchange of the fp32 gate / up): the fitted size tables use even counts
(tools/moe_sizes_fit.py, c_odd).

DGE address table: every source tensor and every newly placed destination tensor of an indirect gather takes one
entry of the DGE's address table, in order of first use; DSv4.1 measured that past entry ~136 a gather is issued
4-7 us (not 1.0 us) after its turn in the GpSimd queue. The gathers' weight tiles of a layer are therefore slices of
ONE tensor.

Ordering against collectives (SDK 2.34 stalled when a collective overlapped another kernel's indirect DMAs): every
gather here reads an offset tile computed from the affinities of the core-barriered dispatch all-gather result, and
the layer's reduce-scatter reads the rows these gathers feed, so no gather of a layer can be in flight during either
world collective of that layer; nothing else of the GK runs between the two.
"""

import numpy as np

import nki.isa as nisa
import nki.language as nl

H, E, T, P = 6144, 256, 128, 128
NB = E // P  # expert blocks of 128 (expert 128 b + p is on partition p of block b)
HH, KC = H // 2, (H // 2) // 128
SW, GS, DS, DU = 32, 8, 4, 2  # slice width; slots a gate/up group; slots a down chunk; chunks a down gather
RS = (2 * SW + 15) // 16 * 16  # 64 bytes a (partition, chunk)
PB = KC * RS  # 1536
DUS = DS * DU
UB = P // GS  # gather units (GS slots) a slot block: a block = 128 slots (partitions)
SB = UB * GS
UBD = SB // DUS
KMAX = E  # the constant table serves every compiled size up to all experts
LSPLIT, LSPLIT_DN = 26, 39  # layers a gate/up / a down store tensor (store_moe_ts)
NL = 77  # MoE layers
F8, BF = nl.float8_e4m3, nl.bfloat16
PIPE = 24  # LNC exchange pipes 24 / 25 (free in the Hy4 GK: attention 8, 12-15, 17-19; MoE 0-7, 28; dense 9; HC 10 / 11;
# greedy tail 16)
NRW, NDRW, NX = 2, 4, 4  # gate/up tiles (2 lanes each), down tiles, exchanged-h tiles in flight
WB = 2 * GS * PB  # 24,576 bytes a partition: one whole-slot gate/up tile (own lane | peer lane)

# columns of the constant table
C_EF, C_EYE, C_LT, C_WG = 0, E, 2 * E, (2 + NB) * E
C_WD = C_WG + P  # (one gate/up table: 128 is a multiple of GS, see const_table)
C_BD = C_WD + DU * P
C_BDD = C_BD + UB
C_IDM = C_BDD + UBD
C_PO = C_IDM + NB
C_W = C_PO + KMAX + KMAX // DS


def const_table() -> np.ndarray:
    """[2 programs, P, C_W] fp32, static (a resident input, moe_ctab): ef (e), eye (e % 128 == p), lt[b]
    (e < 128 b + p); WG[j, p] / WD[c][j, p]: the slot (within its gather unit) whose id the offset-tile element
    (p, c) of a gate/up / down gather needs (an indirect gather flattens its offset tile column-major: element (p, c)
    is entry i = 128 c + p of the list, and entry i goes to destination partition i // n, column i % n); BD / BDD:
    slot j is in unit u; idm (p, 128); PO / PD: the id-independent part of the gate/up / down offsets."""
    ct = np.zeros((2, P, C_W), np.float32)
    p, e, j = np.arange(P), np.arange(E), np.arange(P)
    ct[:, :, C_EF:C_EF + E] = e[None, None, :]
    ct[:, :, C_EYE:C_EYE + E] = (e[None, :] % P == p[:, None])
    for b in range(NB):
        ct[:, :, C_LT + b * E:C_LT + (b + 1) * E] = (e[None, :] < P * b + p[:, None])
    # (DSv4.1 has one table a tile column c, the slot being (128 c + p) % 6; with GS = 8 that is p % 8 for every c)
    assert P % GS == 0
    ct[:, :, C_WG:C_WG + P] = ((j[:, None] % GS) == (p % GS)[None, :]) & (j[:, None] < SB)
    for c in range(GS):
        i = c * P + p
        for g in range(2):
            ct[g, :, C_PO + c:C_PO + KMAX:GS] = (g * P + i // GS)[:, None]
    nch = KMAX // DS
    for c in range(DU):
        i = c * P + p
        ch, pd = i % DU, i // DU
        ct[:, :, C_WD + c * P:C_WD + (c + 1) * P] = (((j[:, None] % DUS) == (DS * ch + np.minimum(pd // SW, DS - 1))[None, :])
                                                    & (pd < DS * SW)[None, :] & (j[:, None] < SB))
        for g in range(2):
            ct[g, :, C_PO + KMAX + c:C_PO + KMAX + nch:DU] = (g * SW + pd % SW)[:, None]
    ct[:, :, C_BD:C_BD + UB] = (j[:, None] // GS == np.arange(UB)[None, :])
    ct[:, :, C_BDD:C_BDD + UBD] = (j[:, None] // DUS == np.arange(UBD)[None, :])
    ct[:, :, C_IDM] = p[None, :]
    for b in range(1, NB):
        ct[:, :, C_IDM + b] = float(P * b)
    return ct


def host_slots(aff: np.ndarray, live: np.ndarray, size: int) -> np.ndarray:
    """The rule on the host (tests / tools): the ``size`` experts with the largest live-row weight sum, ties to the
    lower id. aff [T, E], live [T] bool."""
    key = aff[live].astype(np.float64).sum(0)
    return np.lexsort((np.arange(aff.shape[1]), -key))[:size]


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def begin(ctab, live):
    """Once a call: the constant tiles (one DMA) and the live-row stationary [T, P] bf16 (live[t] in every column)
    from the host's mask live [T, 1] fp32."""
    prg = nl.program_id(0)
    ct = _sb((P, C_W))
    nisa.dma_copy(dst=ct, src=ctab[prg])
    c = dict(ef=ct[0:P, C_EF:C_EF + E], eye=ct[0:P, C_EYE:C_EYE + E],
             lt=[ct[0:P, C_LT + b * E:C_LT + (b + 1) * E] for b in range(NB)],
             wg=ct[0:P, C_WG:C_WG + P],
             wd=[ct[0:P, C_WD + k * P:C_WD + (k + 1) * P] for k in range(DU)],
             bd=ct[0:P, C_BD:C_BD + UB], bdd=ct[0:P, C_BDD:C_BDD + UBD],
             po=ct[0:P, C_PO:C_PO + KMAX], pd=ct[0:P, C_PO + KMAX:C_PO + KMAX + KMAX // DS])
    idm = _sb((P, NB), BF)  # bf16 moving columns of the id matmuls: p, 128
    nisa.tensor_copy(dst=idm, src=ct[0:P, C_IDM:C_IDM + NB])
    c["idm"] = idm
    lv = _sb((T, 1))
    nisa.dma_copy(dst=lv, src=live[0:T, 0:1])
    ones = _sb((T, P), BF)
    nisa.memset(dst=ones, value=1.0)
    live_sb = _sb((T, P), BF)
    nisa.tensor_scalar(dst=live_sb, data=ones, op0=nl.multiply, operand0=lv)
    c["live"] = live_sb
    return c


def select(K: int, aff_src, c, gu_base: int, dn_base: int, touched_out=None):
    """The layer's K slots from its gathered affinities aff_src [T, E] bf16 (HBM): the gather offset tiles
    gu [P, K] uint32 (K / GS gathers of GS slots; row offsets from gu_base) and dn [P, K / DS] uint32 (gathers of
    DU chunks; from dn_base), the compacted affinities affk [T, K] fp32 and what the overflow region needs.
    touched_out ([1, 4] fp32 HBM, both programs write their two columns): per program (the number of experts some live row routes to, the region's trips).
    = select_tiles(select_rank(...)): the layer emits work that does not depend on the selection between the two
    (the PE is in order: the rank's compares run on Vector meanwhile)."""
    return select_tiles(K, select_rank(K, aff_src, c, touched_out), c, gu_base, dn_base)


def select_rank(K: int, aff_src, c, touched_out=None):
    """First half of select(): keys, rank, one-hot [P, NB, K] and the transposed affinities [P, NB, T]."""
    a = _sb((T, E), BF)
    nisa.dma_copy(dst=a, src=aff_src)
    # keys: PS[m, e] = sum over live rows t of aff[t, e], the same row in all 128 partitions m
    psk = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=psk, stationary=c["live"], moving=a)
    kq = _sb((P, E))
    nisa.tensor_copy(dst=kq, src=psk)
    j1, j2 = _sb((P, E)), _sb((P, E))
    ovf = None
    # both programs: touched count, the overflow region's trip count n (fp32 integers) and its register
    prg = nl.program_id(0)
    tn = _sb((1, 2))
    nisa.tensor_scalar_reduce(dst=j1[0:1, 0:E], data=kq[0:1, 0:E], op0=nl.greater, operand0=0.0,
                              reduce_op=nl.add, reduce_res=tn[0:1, 0:1])
    M = (E - K) // GS
    if M > 0:  # n = #{i < M: S + 8 i < touched}
        thr = _sb((1, M))
        nisa.tensor_scalar(dst=thr, data=c["ef"][0:1, 0:M], op0=nl.multiply, operand0=float(GS), op1=nl.add,
                           operand1=float(K))
        nisa.tensor_scalar_reduce(dst=j2[0:1, 0:M], data=thr, op0=nl.less, operand0=tn[0:1, 0:1],
                                  reduce_op=nl.add, reduce_res=tn[0:1, 1:2])
        ni = _sb((1, 1), nl.int32)
        nisa.tensor_copy(dst=ni, src=tn[0:1, 1:2])
        ovf = nisa.scalar_load(ni)
    else:
        nisa.memset(dst=tn[0:1, 1:2], value=0.0)
    if touched_out is not None:
        nisa.dma_copy(dst=touched_out[0:1, 2 * prg:2 * prg + 2], src=tn)
    # the key of expert 128 b + p on partition p (the diagonal of block b): D [P, NB]
    dm = _sb((P, E))
    nisa.tensor_tensor(dst=dm, data1=kq, data2=c["eye"], op=nl.multiply)
    D = _sb((P, NB))
    nisa.tensor_reduce(dst=D, op=nl.add, data=dm.reshape((P, NB, P)), axis=2)
    # rank[e] = #(key > key_e) + #(key == key_e and e' < e): a permutation of 0 .. E - 1 whatever the ties
    R1, R2, R = _sb((P, NB)), _sb((P, NB)), _sb((P, NB))
    for b in range(NB):
        nisa.tensor_scalar_reduce(dst=j1, data=kq, op0=nl.greater, operand0=D[0:P, b:b + 1], reduce_op=nl.add,
                                  reduce_res=R1[0:P, b:b + 1])
        nisa.scalar_tensor_tensor(dst=j2, data=kq, op0=nl.equal, operand0=D[0:P, b:b + 1], op1=nl.multiply,
                                  operand1=c["lt"][b], reduce_op=nl.add, reduce_res=R2[0:P, b:b + 1])
    nisa.tensor_tensor(dst=R, data1=R1, data2=R2, op=nl.add)
    # one-hot: OH[e, j] = (rank_e == j), j < K (experts ranked >= K: the overflow region's)
    oh = _sb((P, NB, K), BF)
    for b in range(NB):
        nisa.tensor_scalar(dst=oh[0:P, b, 0:K], data=c["ef"][0:P, 0:K], op0=nl.equal, operand0=R[0:P, b:b + 1])
    # compacted affinities: affK[t, j] = sum_e affT[e, t] OH[e, j] (exact: one term)
    tp = nl.ndarray((P, NB, T), dtype=BF, buffer=nl.psum)
    for b in range(NB):
        nisa.nc_transpose(dst=tp[0:P, b, 0:T], data=a[0:T, P * b:P * b + P])
    at = _sb((P, NB, T), BF)
    nisa.tensor_copy(dst=at, src=tp)
    return oh, at, (None if ovf is None else dict(n=ovf, R=R, at=at, c=c))


def select_tiles(K: int, ranked, c, gu_base: int, dn_base: int):
    """Second half of select(): compacted affinities, slot ids, offset tiles."""
    oh, at, ovf = ranked
    nch, U, UD = K // DS, K // GS, K // DUS
    nblk = (K + SB - 1) // SB
    psa = nl.ndarray((T, K), dtype=nl.float32, buffer=nl.psum)
    for b in range(NB):
        nisa.nc_matmul(dst=psa, stationary=at[0:P, b, 0:T], moving=oh[0:P, b, 0:K], accumulate=(b > 0))
    affk = _sb((T, K))
    nisa.tensor_copy(dst=affk, src=psa)
    # the slot ids partition-major: idp[j, blk] = id of slot 126 blk + j = sum_e OH[e, j] id_e, id = p + 128 b
    # (bf16-exact terms, fp32 accumulation)
    psid = nl.ndarray((P, nblk), dtype=nl.float32, buffer=nl.psum)
    idp = _sb((P, nblk))
    kbs = [min(SB, K - SB * blk) for blk in range(nblk)]
    for blk, Kb in enumerate(kbs):
        first = True
        for b, cols in [(b_, (0,) if b_ == 0 else (0, b_)) for b_ in range(NB)]:
            for cc in cols:
                nisa.nc_matmul(dst=psid[0:Kb, blk:blk + 1], stationary=oh[0:P, b, SB * blk:SB * blk + Kb],
                               moving=c["idm"][0:P, cc:cc + 1], accumulate=not first)
                first = False
        nisa.tensor_copy(dst=idp[0:Kb, blk:blk + 1], src=psid[0:Kb, blk:blk + 1])
    # X[j, u] = id_j if slot j is in gather unit u: every offset-tile element is then one static 0/1 matmul away
    X = _sb((P, nblk, UB))
    for blk, Kb in enumerate(kbs):
        nisa.tensor_scalar(dst=X[0:Kb, blk, 0:Kb // GS], data=c["bd"][0:Kb, 0:Kb // GS], op0=nl.multiply,
                           operand0=idp[0:Kb, blk:blk + 1])
    Xd = X  # DUS == GS: the down gather units are the gate/up units
    psg = nl.ndarray((P, U), dtype=nl.float32, buffer=nl.psum)  # [p, unit]: the id of slot p % GS of the unit
    psn = nl.ndarray((P, DU * UD), dtype=nl.float32, buffer=nl.psum)
    for blk, Kb in enumerate(kbs):
        u0, ub = UB * blk, Kb // GS
        nisa.nc_matmul(dst=psg[0:P, u0:u0 + ub], stationary=c["wg"][0:Kb, 0:P], moving=X[0:Kb, blk, 0:ub],
                       is_stationary_onezero=True, accumulate=False)
        d0, db = UBD * blk, Kb // DUS
        for k in range(DU):
            nisa.nc_matmul(dst=psn[0:P, k * UD + d0:k * UD + d0 + db], stationary=c["wd"][k][0:Kb, 0:P],
                           moving=Xd[0:Kb, blk, 0:db], is_stationary_onezero=True, accumulate=False)
    sg, sn = _sb((P, U)), _sb((P, DU * UD))
    nisa.tensor_scalar(dst=sg, data=psg, op0=nl.multiply, operand0=float(2 * P))
    nisa.tensor_copy(dst=sn, src=psn)
    # offsets = id-dependent part ([c, unit] -> [unit, c]) * stride + the static part (+ the layer's first row);
    # fp32 integers (< 2^24) -> uint32
    tg, tn = _sb((P, U, GS)), _sb((P, UD, DU))
    nisa.tensor_tensor(dst=tg, data1=c["po"][0:P, 0:K].reshape((P, U, GS)),
                       data2=sg.reshape((P, U, 1)).broadcast(2, GS), op=nl.add)
    nisa.scalar_tensor_tensor(dst=tn, data=sn.ap(pattern=[[DU * UD, P], [1, UD], [UD, DU]], offset=0),
                              op0=nl.multiply, operand0=float(2 * SW), op1=nl.add,
                              operand1=c["pd"][0:P, 0:nch].reshape((P, UD, DU)))
    if gu_base:
        nisa.tensor_scalar(dst=tg, data=tg, op0=nl.add, operand0=float(gu_base))
    if dn_base:
        nisa.tensor_scalar(dst=tn, data=tn, op0=nl.add, operand0=float(dn_base))
    ixg, ixd = _sb((P, U, GS), nl.uint32), _sb((P, UD, DU), nl.uint32)
    nisa.tensor_copy(dst=ixg, src=tg)
    nisa.tensor_copy(dst=ixd, src=tn)
    out = dict(gu=ixg.reshape((P, K)), dn=ixd.reshape((P, nch)), affk=affk)
    if ovf is not None:  # what the overflow region needs
        out["ovf"] = dict(ovf, gu_base=gu_base, dn_base=dn_base)
    # the peer lane's gate/up rows: row (expert, program, p) = 2 P expert + P program + p
    ixg2 = _sb((P, U, GS), nl.uint32)
    nisa.tensor_scalar(dst=tg, data=tg, op0=nl.add, operand0=float(P if nl.program_id(0) == 0 else -P))
    nisa.tensor_copy(dst=ixg2, src=tg)
    out["gu2"] = ixg2.reshape((P, K))
    return out


def peer_lane(packed_ep, H_: int, T_ep: int):
    """The PEER lane's dispatched FP8 rows as xq [128, 24, T] and its row scales [T, 1] (the same
    instructions moe._fp8_dispatch_act_pe_lnc2 runs for the own lane)."""
    q = 1 - nl.program_id(0)
    K = HH // P
    rows = _sb((T_ep, HH), F8)
    nisa.dma_copy(dst=rows, src=packed_ep.view(F8)[0:T_ep, q * HH:(q + 1) * HH])
    rows_bf = _sb((T_ep, HH), BF)
    nisa.tensor_copy(dst=rows_bf, src=rows)
    xq2 = _sb((P, K, T_ep), F8)
    G = 8
    for k0 in range(0, K, G):
        g = min(G, K - k0)
        tp = nl.ndarray((P, G, T_ep), dtype=BF, buffer=nl.psum)
        for j in range(g):
            nisa.nc_transpose(dst=tp[0:P, j, 0:T_ep], data=rows_bf.ap(pattern=[[HH, T_ep], [K, P]], offset=k0 + j))
        nisa.tensor_copy(dst=xq2[0:P, k0:k0 + g, 0:T_ep], src=tp[0:P, 0:g, 0:T_ep])
    s2 = _sb((T_ep, 1))
    nisa.dma_copy(dst=s2, src=packed_ep.view(nl.float32)[0:T_ep, H_ // 4 + q:H_ // 4 + q + 1])
    return xq2, s2


def _swiglu(gu, j0: int, affk, limit: float):
    """In place on gu [T, 2, 256] fp32 (the pair-summed gate | up of slots j0 .. j0 + 7): clamps, SiLU(gate) x up, x
    the slots' affinities -> h in gu[:, 1]."""
    gate, up = gu[0:T, 0, 0:GS * SW], gu[0:T, 1, 0:GS * SW]
    nisa.tensor_scalar(data=gate, dst=gate, op0=nl.minimum, operand0=limit)
    nisa.activation(dst=gate, op=nl.silu, data=gate, scale=1.0)
    nisa.tensor_scalar(data=up, dst=up, op0=nl.minimum, operand0=limit, op1=nl.maximum, operand1=-limit)
    nisa.tensor_tensor(dst=up, data1=gate, data2=up, op=nl.multiply)
    h3 = gu[0:T, 1, 0:GS * SW].reshape((T, GS, SW))
    nisa.tensor_tensor(dst=h3, data1=h3, data2=affk[0:T, j0:j0 + GS].reshape((T, GS, 1)).broadcast(2, SW),
                       op=nl.multiply)


def _overflow_region(K: int, ov, xq, s8g, s8u, tgu8, tdn8, rapw, wt, dw, acs, limit: float):
    """The overflow region: nl.fori_loop(0, n) after the static loop; trip i = the 8 slots ranked K + 8 i .. K + 8 i + 7
    (ranks past the touched count are untouched experts: zero affinity, exact zeros), evaluated as a static group:
    gate / up gather into the static loop's ring tile wt (a slice of the layer's one destination tensor), the pair
    exchange, SwiGLU, 2 down chunks added chunk by chunk to acs, the fp32 copy of the static loop's down sums.
    Trip tiles from the rank vector R: one-hot (rank == base + j), affinities, ids, offsets as select_tiles() builds
    them for one 8-slot unit; base = K + 8 i is a loop-carried [P, 1] tile."""
    c, R, at = ov["c"], ov["R"], ov["at"]
    prg = nl.program_id(0)
    wsrc, wpp, woff = rapw
    bt = _sb((P, 1))
    nisa.memset(dst=bt, value=float(K))
    ht2 = [_sb((P, T), BF) for _ in range(2)]

    def trip(_i):
        oh = _sb((P, NB, GS), BF)
        for b in range(NB):
            nisa.tensor_scalar(dst=oh[0:P, b, 0:GS], data=c["ef"][0:P, 0:GS], op0=nl.add, operand0=bt[0:P, 0:1],
                               op1=nl.equal, operand1=R[0:P, b:b + 1])
        psa = nl.ndarray((T, GS), dtype=nl.float32, buffer=nl.psum)
        for b in range(NB):
            nisa.nc_matmul(dst=psa, stationary=at[0:P, b, 0:T], moving=oh[0:P, b, 0:GS], accumulate=(b > 0))
        ak = _sb((T, GS))
        nisa.tensor_copy(dst=ak, src=psa)
        psid = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
        first = True
        for b, cols in [(b_, (0,) if b_ == 0 else (0, b_)) for b_ in range(NB)]:
            for cc in cols:
                nisa.nc_matmul(dst=psid[0:GS, 0:1], stationary=oh[0:P, b, 0:GS], moving=c["idm"][0:P, cc:cc + 1],
                               accumulate=not first)
                first = False
        idp = _sb((P, 1))
        nisa.tensor_copy(dst=idp[0:GS, 0:1], src=psid[0:GS, 0:1])
        psg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
        psn = nl.ndarray((P, DU), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=psg[0:P, 0:1], stationary=c["wg"][0:GS, 0:P], moving=idp[0:GS, 0:1],
                       is_stationary_onezero=True, accumulate=False)
        for k in range(DU):
            nisa.nc_matmul(dst=psn[0:P, k:k + 1], stationary=c["wd"][k][0:GS, 0:P], moving=idp[0:GS, 0:1],
                           is_stationary_onezero=True, accumulate=False)
        sg, sn = _sb((P, 1)), _sb((P, DU))
        nisa.tensor_scalar(dst=sg, data=psg, op0=nl.multiply, operand0=float(2 * P))
        nisa.tensor_copy(dst=sn, src=psn)
        tg, tn = _sb((P, GS)), _sb((P, DU))
        nisa.tensor_scalar(dst=tg, data=c["po"][0:P, 0:GS], op0=nl.add, operand0=sg[0:P, 0:1])
        nisa.scalar_tensor_tensor(dst=tn, data=sn, op0=nl.multiply, operand0=float(2 * SW), op1=nl.add,
                                  operand1=c["pd"][0:P, 0:DU])
        if ov["gu_base"]:
            nisa.tensor_scalar(dst=tg, data=tg, op0=nl.add, operand0=float(ov["gu_base"]))
        if ov["dn_base"]:
            nisa.tensor_scalar(dst=tn, data=tn, op0=nl.add, operand0=float(ov["dn_base"]))
        ixg, ixd = _sb((P, GS), nl.uint32), _sb((P, DU), nl.uint32)
        nisa.tensor_copy(dst=ixg, src=tg)
        nisa.tensor_copy(dst=ixd, src=tn)
        nisa.dma_copy(dst=wt[0:P, 0:GS, 0:PB],
                      src=tgu8.ap(pattern=[[PB, P * GS], [1, PB]], offset=0, vector_offset=ixg[0:P, 0:GS],
                                  indirect_dim=0))
        nisa.dma_copy(dst=dw[0:P, 0:DU, 0:HH],
                      src=tdn8.ap(pattern=[[HH, P * DU], [1, HH]], offset=0, vector_offset=ixd[0:P, 0:DU],
                                  indirect_dim=0))  # (both gathers of the trip in flight together)
        ps = nl.ndarray((P, 2, GS * SW), dtype=nl.float32, buffer=nl.psum)
        pg, pu = ps[0:T, 0, 0:GS * SW], ps[0:T, 1, 0:GS * SW]
        for gi, pdst in ((0, pg), (1, pu)):
            for c2 in range(KC // 2):
                nisa.nc_matmul(dst=pdst, stationary=xq[0:P, 2 * c2:2 * c2 + 2, 0:T],
                               moving=wsrc.ap(pattern=[[wpp, P], [RS, 2], [PB, GS], [1, SW]],
                                              offset=woff + 2 * c2 * RS + gi * SW),
                               perf_mode=nisa.matmul_perf_mode.double_row, accumulate=(c2 > 0))
        gu, recv = _sb((T, 2, GS * SW)), _sb((T, 2, GS * SW))
        nisa.activation(dst=gu[0:T, 0, 0:GS * SW], data=pg, op=nl.copy, scale=s8g)
        nisa.activation(dst=gu[0:T, 1, 0:GS * SW], data=pu, op=nl.copy, scale=s8u)
        nisa.sendrecv(src=gu, dst=recv, send_to_rank=1 - prg, recv_from_rank=1 - prg, pipe_id=PIPE)
        nisa.tensor_tensor(dst=gu, data1=gu, data2=recv, op=nl.add)
        _swiglu(gu, 0, ak, limit)
        for q in range(2):
            tp = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[0:DS * SW, 0:T], data=gu[0:T, 1, q * DS * SW:(q + 1) * DS * SW])
            nisa.tensor_copy(dst=ht2[q][0:DS * SW, 0:T], src=tp[0:DS * SW, 0:T])
            for b in range(HH // 512):  # chunk by chunk into the fp32 sums: the PSUM chain's order of additions
                pt = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=pt[0:T, 0:512], stationary=ht2[q][0:DS * SW, 0:T],
                               moving=dw[0:DS * SW, q, 512 * b:512 * b + 512], accumulate=False)
                nisa.tensor_tensor(dst=acs[0:T, 512 * b:512 * b + 512], data1=acs[0:T, 512 * b:512 * b + 512],
                                   data2=pt[0:T, 0:512], op=nl.add)
        nisa.tensor_scalar(dst=bt, data=bt, op0=nl.add, operand0=float(GS))

    nl.fori_loop(0, ov["n"], trip)


def routed_rows(K: int, xq, s_col, peer, tgu8, tdn8, tsc, layer: int, sl, limit: float, hook=None, hooks: int = 0):
    """This program's [T, H / 2] bf16 SBUF half of the K slots' (+ the overflow region's) summed, routing-weighted
    output, in the whole-slot form (module docstring).

    xq [P, 24, T] FP8 / s_col [T, 1] fp32: this program's dispatched FP8 rows and their scales; peer: the peer lane's
    (xq, s_col) from peer_lane(); tgu8 / tdn8: the store tensors (FP8 views) the offset tiles sl["gu"] / sl["gu2"] /
    sl["dn"] address; tsc [77, 4] fp32 the layer scales. hook: background work (the FFN mixer); ``hooks`` > 0:
    emitted once before the first group and ``hooks - 1`` times between group pairs."""
    xq2, s_col2 = peer
    ngrp = K // GS
    odd, npair = ngrp % 2, ngrp // 2
    prg = nl.program_id(0)
    sc = _sb((T, 4))
    nisa.dma_copy(dst=sc, src=tsc.ap(pattern=[[0, T], [1, 4]], offset=4 * layer))
    s8 = []  # gate / up scale columns of the own lane, then of the peer lane
    for s_, k in ((s_col, 0), (s_col, 1), (s_col2, 0), (s_col2, 1)):
        t = _sb((T, 1))
        nisa.tensor_tensor(dst=t, data1=s_, data2=sc[0:T, k:k + 1], op=nl.multiply)
        s8.append(t)
    o_split = NRW * WB  # pool: [whole gate/up tiles | the odd group's one-lane tile | down tiles]
    d0 = o_split + (GS * PB if odd else 0)
    PW = d0 + NDRW * DU * HH
    pool = _sb((P, PW), F8)
    dring = [pool[0:P, d0 + i * DU * HH:d0 + (i + 1) * DU * HH].reshape((P, DU, HH)) for i in range(NDRW)]
    xs = _sb((P, NX, 2, T), BF)  # own transposed h (2 chunks a step), sent to the peer
    xr = _sb((P, NX, 2, T), BF)  # the peer's, received
    hT1 = [_sb((P, T), BF) for _ in range(2)] if odd else None
    psd = [nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum) for _ in range(HH // 512)]
    dstate = {"first": True}
    affk = sl["affk"]

    def gather_gu(off: int, key: str, j0: int):
        nisa.dma_copy(dst=pool[0:P, off:off + GS * PB].reshape((P, GS, PB)),
                      src=tgu8.ap(pattern=[[PB, P * GS], [1, PB]], offset=0,
                                  vector_offset=sl[key][0:P, j0:j0 + GS], indirect_dim=0))

    def gu_mm(pg, pu, stat, off: int):
        for gi, pdst in ((0, pg), (1, pu)):
            for c2 in range(KC // 2):
                nisa.nc_matmul(dst=pdst, stationary=stat[0:P, 2 * c2:2 * c2 + 2, 0:T],
                               moving=pool.ap(pattern=[[PW, P], [RS, 2], [PB, GS], [1, SW]],
                                              offset=off + 2 * c2 * RS + gi * SW),
                               perf_mode=nisa.matmul_perf_mode.double_row, accumulate=(c2 > 0))

    def ps_pair(i: int):
        ps = nl.ndarray((P, 2, GS * SW), dtype=nl.float32, buffer=nl.psum)
        return ps[0:T, 0, 0:GS * SW], ps[0:T, 1, 0:GS * SW]

    def drain(pg, pu, gs, us):
        gu = _sb((T, 2, GS * SW))
        nisa.activation(dst=gu[0:T, 0, 0:GS * SW], data=pg, op=nl.copy, scale=gs)
        nisa.activation(dst=gu[0:T, 1, 0:GS * SW], data=pu, op=nl.copy, scale=us)
        return gu

    def down_chunk(ch: int, ht):
        dw = dring[(ch // DU) % NDRW]
        if ch % DU == 0:  # one gather for DU chunks (all 128 partitions; rows >= DS * SW are spare)
            nisa.dma_copy(dst=dw[0:P, 0:DU, 0:HH],
                          src=tdn8.ap(pattern=[[HH, P * DU], [1, HH]], offset=0,
                                      vector_offset=sl["dn"][0:P, ch:ch + DU], indirect_dim=0))
        for b in range(HH // 512):
            nisa.nc_matmul(dst=psd[b][0:T, 0:512], stationary=ht,
                           moving=dw[0:DS * SW, ch % DU, 512 * b:512 * b + 512], accumulate=not dstate["first"])
        dstate["first"] = False

    def transpose_to(dst, gu, q: int):
        tp = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=tp[0:DS * SW, 0:T], data=gu[0:T, 1, q * DS * SW:(q + 1) * DS * SW])
        nisa.tensor_copy(dst=dst, src=tp[0:DS * SW, 0:T])

    def mm_split():  # the odd group (group 0) the old way: own lane, pair exchange of the fp32 gate / up
        gather_gu(o_split, "gu", 0)
        pg, pu = ps_pair(0)
        gu_mm(pg, pu, xq, o_split)
        gu = drain(pg, pu, s8[0], s8[1])
        recv = _sb((T, 2, GS * SW))
        nisa.sendrecv(src=gu, dst=recv, send_to_rank=1 - prg, recv_from_rank=1 - prg, pipe_id=PIPE + 1)
        return gu, recv

    def post_split(st):
        gu, recv = st
        nisa.tensor_tensor(dst=gu, data1=gu, data2=recv, op=nl.add)
        _swiglu(gu, 0, affk, limit)
        for q in range(2):
            transpose_to(hT1[q][0:DS * SW, 0:T], gu, q)
            down_chunk(q, hT1[q][0:DS * SW, 0:T])

    def mm_whole(s: int):  # this program's group of step s, both lanes
        j0 = (odd + 2 * s + prg) * GS
        off = (s % NRW) * WB
        gather_gu(off, "gu", j0)
        gather_gu(off + GS * PB, "gu2", j0)
        pg, pu = ps_pair(0)
        gu_mm(pg, pu, xq, off)
        qg, qu = ps_pair(1)
        gu_mm(qg, qu, xq2, off + GS * PB)
        return s, j0, drain(pg, pu, s8[0], s8[1]), drain(qg, qu, s8[2], s8[3])

    def post_whole(st):
        s, j0, gu, gv = st
        nisa.tensor_tensor(dst=gu, data1=gu, data2=gv, op=nl.add)  # own lane + peer lane (the pair sum's order)
        _swiglu(gu, j0, affk, limit)
        r = s % NX
        for q in range(2):
            transpose_to(xs[0:DS * SW, r, q, 0:T], gu, q)
        nisa.sendrecv(src=xs[0:DS * SW, r, 0:2, 0:T], dst=xr[0:DS * SW, r, 0:2, 0:T], send_to_rank=1 - prg,
                      recv_from_rank=1 - prg, pipe_id=PIPE + s % 2)

    def down_pair(s: int):
        r = s % NX
        for e in (0, 1):  # global chunk order on both programs
            src = xs if e == prg else xr
            for q in range(2):
                down_chunk(2 * (odd + 2 * s + e) + q, src[0:DS * SW, r, q, 0:T])

    hook_at = set()
    if hook is not None and hooks > 0:
        hook()
        hook_at = {(i * max(npair, 1)) // hooks for i in range(1, hooks)}
    cur1 = mm_split() if odd else None
    cur = mm_whole(0) if npair else None
    if odd:
        post_split(cur1)
    for s in range(npair):
        nxt = mm_whole(s + 1) if s + 1 < npair else None
        if s in hook_at:
            hook()
        post_whole(cur)
        down_pair(s)
        cur = nxt
    acc = [psd[b][0:T, 0:512] for b in range(HH // 512)]
    if sl.get("ovf") is not None:  # the overflow region (split by input lane), on this program's own-lane rows
        acs = _sb((T, HH))
        for b in range(HH // 512):
            nisa.tensor_copy(dst=acs[0:T, 512 * b:512 * b + 512], src=psd[b][0:T, 0:512])
        acc = [acs[0:T, 512 * b:512 * b + 512] for b in range(HH // 512)]
        _overflow_region(K, sl["ovf"], xq, s8[0], s8[1], tgu8, tdn8, (pool, PW, 0),
                         pool[0:P, 0:GS * PB].reshape((P, GS, PB)), dring[ngrp % NDRW], acs, limit)
    down = _sb((T, HH), BF)
    for b in range(HH // 512):
        nisa.tensor_scalar(dst=down[0:T, 512 * b:512 * b + 512], data=acc[b], op0=nl.multiply,
                           operand0=sc[0:T, 2:3])
    return down
