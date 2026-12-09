"""DSv4.1 target-GK head with per-row sampling + optional top-k / top-p (the ``sample_filter`` variant).

``dsv41_head_tail`` = glm53_mtp_greedy_tail (same norm / LM-head / Gumbel-max draw / global argmax, built from its
helpers) plus, when ``filt`` is given, a per-row logit threshold tau applied to the draw score: tokens with
logit < tau are excluded (score - 3e38), so the Gumbel-max draw samples softmax(logits / T) restricted to the kept set
and renormalized -- SGLang's top_k_top_p sampling (keep sorted rank < top_k and exclusive cumulative probability
<= top_p, of the tempered distribution).

tau comes from a pool of the global top POOL logits of each row: every program takes its column half's top POOL
(max8 / match_replace8 rounds) and its tempered partial sum sum exp((l - m_local) / T); the programs' lanes all-gather
them over the vocab group and swap halves, so every program holds 2 * ranks partial pools; their global top POOL gives
the sorted candidates, the partial sums the global normalizer Z, then n = min(top_k, #(exclusive cumsum <= top_p)) and
tau = pool[n - 1]. Exact for top_k <= POOL and nucleus sets inside the pool (a larger nucleus is truncated to the pool,
as sglang_neuron's topk_topp). Rows without a filter (k > POOL and p >= 1) get tau = -3e38: score unchanged (exact).

filt: dict(k=[R, 1] fp32 top_k (POOL + 1 when off), p=[R, 1] fp32 top_p (1 when off)).
"""

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from hy4gk.nkilib.models.glm53.core.mtp_tail import mtp_greedy_tail as T_
from hy4gk.nkilib.models.glm53.core.utils.tiled_range import TiledRange
from hy4gk.nkilib.models.glm53.core.utils.kernel_helpers import div_ceil

P_MAX, F_MAX = T_.P_MAX, T_.F_MAX
POOL = 32
_FILTER_PIPE = 29
_NEG = -3.0e38


def _sb(shape, dtype=nl.float32):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)


def _top_pool(src, rows, cols, k):
    """Sorted (descending) top-k values [rows, k] of src [rows, cols] (k multiple of 8), src untouched."""
    work = _sb((P_MAX, cols))
    nisa.tensor_copy(dst=work[0:rows, 0:cols], src=src[0:rows, 0:cols])
    vals = _sb((P_MAX, k))
    for r in range(k // 8):
        nisa.max8(dst=vals[0:rows, 8 * r:8 * r + 8], src=work[0:rows, 0:cols])
        if r + 1 < k // 8:
            nisa.nc_match_replace8(dst=work[0:rows, 0:cols], data=work[0:rows, 0:cols],
                                   vals=vals[0:rows, 8 * r:8 * r + 8], imm=_NEG)
    return vals


def filter_threshold(logits_sb, rows, cols, inv, filt, group):
    """Per-row tau [P, 1] fp32 (see the module doc)."""
    degree = len(group._value[0])
    W = POOL + 2
    part = _sb((P_MAX, W))
    lv = _top_pool(logits_sb, rows, cols, POOL)
    nisa.tensor_copy(dst=part[0:rows, 0:POOL], src=lv[0:rows, 0:POOL])
    # local tempered mass about the local max: sum exp((l - m) * inv)
    nb = _sb((P_MAX, 1))
    nisa.tensor_tensor(dst=nb[0:rows, 0:1], data1=lv[0:rows, 0:1], data2=inv[0:rows, 0:1], op=nl.multiply)
    nisa.tensor_scalar(dst=nb[0:rows, 0:1], data=nb[0:rows, 0:1], op0=nl.multiply, operand0=-1.0)
    junk = _sb((P_MAX, cols))
    nisa.activation(dst=junk[0:rows, 0:cols], op=nl.exp, data=logits_sb[0:rows, 0:cols], bias=nb[0:rows, 0:1],
                    scale=inv[0:rows, 0:1], reduce_op=nl.add, reduce_res=part[0:rows, POOL:POOL + 1])
    nisa.tensor_copy(dst=part[0:rows, POOL + 1:POOL + 2], src=lv[0:rows, 0:1])
    # this lane's partial pools of every rank, then the peer program's lane
    own = _sb((P_MAX, degree * W))
    ncc.all_gather(srcs=[part[0:rows, 0:W]], dsts=[own[0:rows, 0:degree * W]], replica_group=group, collective_dim=1)
    other = _sb((P_MAX, degree * W))
    peer = 1 - nl.program_id(0)
    nisa.sendrecv(src=own[0:rows, 0:degree * W], dst=other[0:rows, 0:degree * W], send_to_rank=peer,
                  recv_from_rank=peer, pipe_id=_FILTER_PIPE)
    both = _sb((P_MAX, 2, degree * W))
    nisa.tensor_copy(dst=both[0:rows, 0, 0:degree * W], src=own[0:rows, 0:degree * W])
    nisa.tensor_copy(dst=both[0:rows, 1, 0:degree * W], src=other[0:rows, 0:degree * W])
    srcs = both.reshape((P_MAX, 2 * degree, W))
    # global max m and Z = sum_s mass_s * exp((m_s - m) * inv)
    mx = _sb((P_MAX, 2 * degree))
    nisa.tensor_copy(dst=mx[0:rows, 0:2 * degree], src=srcs[0:rows, 0:2 * degree, POOL + 1])
    ms = _sb((P_MAX, 2 * degree))
    nisa.tensor_copy(dst=ms[0:rows, 0:2 * degree], src=srcs[0:rows, 0:2 * degree, POOL])
    m = _sb((P_MAX, 1))
    nisa.tensor_reduce(dst=m[0:rows, 0:1], op=nl.maximum, data=mx[0:rows, 0:2 * degree], axis=1)
    d = _sb((P_MAX, 2 * degree))
    nisa.tensor_tensor(dst=d[0:rows, 0:2 * degree], data1=mx[0:rows, 0:2 * degree],
                       data2=m[0:rows, 0:1].broadcast(1, 2 * degree), op=nl.subtract)
    nisa.activation(dst=d[0:rows, 0:2 * degree], op=nl.exp, data=d[0:rows, 0:2 * degree], scale=inv[0:rows, 0:1])
    nisa.tensor_tensor(dst=d[0:rows, 0:2 * degree], data1=d[0:rows, 0:2 * degree], data2=ms[0:rows, 0:2 * degree],
                       op=nl.multiply)
    z = _sb((P_MAX, 1))
    nisa.tensor_reduce(dst=z[0:rows, 0:1], op=nl.add, data=d[0:rows, 0:2 * degree], axis=1)
    # global sorted pool
    flat = _sb((P_MAX, 2 * degree, POOL))
    nisa.tensor_copy(dst=flat[0:rows, 0:2 * degree, 0:POOL], src=srcs[0:rows, 0:2 * degree, 0:POOL])
    gv = _top_pool(flat.reshape((P_MAX, 2 * degree * POOL)), rows, 2 * degree * POOL, POOL)
    # pool probabilities q_j = exp((gv_j - m) * inv) / Z; inclusive cumsum by sequential adds
    q = _sb((P_MAX, POOL))
    nisa.tensor_tensor(dst=q[0:rows, 0:POOL], data1=gv[0:rows, 0:POOL], data2=m[0:rows, 0:1].broadcast(1, POOL),
                       op=nl.subtract)
    nisa.activation(dst=q[0:rows, 0:POOL], op=nl.exp, data=q[0:rows, 0:POOL], scale=inv[0:rows, 0:1])
    rz = _sb((P_MAX, 1))
    nisa.reciprocal(dst=rz[0:rows, 0:1], data=z[0:rows, 0:1])
    nisa.tensor_scalar(dst=q[0:rows, 0:POOL], data=q[0:rows, 0:POOL], op0=nl.multiply, operand0=rz[0:rows, 0:1])
    ex = _sb((P_MAX, POOL))  # exclusive cumsum
    nisa.memset(dst=ex[0:rows, 0:1], value=0.0)
    for j in range(1, POOL):
        nisa.tensor_tensor(dst=ex[0:rows, j:j + 1], data1=ex[0:rows, j - 1:j], data2=q[0:rows, j - 1:j], op=nl.add)
    keep = _sb((P_MAX, POOL))
    nisa.tensor_scalar(dst=keep[0:rows, 0:POOL], data=ex[0:rows, 0:POOL], op0=nl.less_equal,
                       operand0=filt["p"][0:rows, 0:1])
    npk = _sb((P_MAX, 1))
    nisa.tensor_reduce(dst=npk[0:rows, 0:1], op=nl.add, data=keep[0:rows, 0:POOL], axis=1)
    n = _sb((P_MAX, 1))
    nisa.tensor_tensor(dst=n[0:rows, 0:1], data1=npk[0:rows, 0:1], data2=filt["k"][0:rows, 0:1], op=nl.minimum)
    # tau = gv[n - 1]: one-hot of the column index n - 1
    col = _sb((P_MAX, POOL), nl.int32)
    nisa.iota(col[0:rows, 0:POOL], pattern=[[1, POOL]], offset=1, channel_multiplier=0)
    colf = _sb((P_MAX, POOL))
    nisa.tensor_copy(dst=colf[0:rows, 0:POOL], src=col[0:rows, 0:POOL])
    oh = _sb((P_MAX, POOL))
    nisa.tensor_scalar(dst=oh[0:rows, 0:POOL], data=colf[0:rows, 0:POOL], op0=nl.equal, operand0=n[0:rows, 0:1])
    tv = _sb((P_MAX, POOL))
    nisa.tensor_tensor(dst=tv[0:rows, 0:POOL], data1=oh[0:rows, 0:POOL], data2=gv[0:rows, 0:POOL], op=nl.multiply)
    tau = _sb((P_MAX, 1))
    nisa.tensor_reduce(dst=tau[0:rows, 0:1], op=nl.add, data=tv[0:rows, 0:POOL], axis=1)
    # rows without a filter (k > POOL and p >= 1): tau = -3e38
    on = _sb((P_MAX, 1))
    nisa.tensor_scalar(dst=on[0:rows, 0:1], data=filt["k"][0:rows, 0:1], op0=nl.less, operand0=float(POOL + 1))
    onp = _sb((P_MAX, 1))
    nisa.tensor_scalar(dst=onp[0:rows, 0:1], data=filt["p"][0:rows, 0:1], op0=nl.less, operand0=1.0)
    nisa.tensor_tensor(dst=on[0:rows, 0:1], data1=on[0:rows, 0:1], data2=onp[0:rows, 0:1], op=nl.maximum)
    off = _sb((P_MAX, 1))
    nisa.tensor_scalar(dst=off[0:rows, 0:1], data=on[0:rows, 0:1], op0=nl.multiply, operand0=-1.0, op1=nl.add,
                       operand1=1.0)
    nisa.tensor_tensor(dst=tau[0:rows, 0:1], data1=tau[0:rows, 0:1], data2=on[0:rows, 0:1], op=nl.multiply)
    nisa.scalar_tensor_tensor(dst=tau[0:rows, 0:1], data=off[0:rows, 0:1], op0=nl.multiply, operand0=_NEG,
                              op1=nl.add, operand1=tau[0:rows, 0:1])
    return tau


def dsv41_head_tail(hidden_states, gamma, lm_head_weight_t, vocab_base, vocab_replica_group, vocab_size, eps,
                    emit_logits=False, sample=None, logits_out=None, filt=None):
    """glm53_mtp_greedy_tail with the optional top-k / top-p filter (module doc). Returns (tokens,) or
    (logits, tokens)."""
    if filt is None or sample is None:
        return T_.glm53_mtp_greedy_tail(hidden_states=hidden_states, gamma=gamma, lm_head_weight_t=lm_head_weight_t,
                                        vocab_base=vocab_base, vocab_replica_group=vocab_replica_group,
                                        vocab_size=vocab_size, eps=eps, emit_logits=emit_logits, sample=sample,
                                        logits_out=logits_out)
    T, H = hidden_states.shape
    v_s = lm_head_weight_t.shape[1]
    T_._validate_mtp_greedy_tail(hidden_states, gamma, lm_head_weight_t, vocab_base, vocab_size, T, H, v_s)
    xt, rms = T_._norm_stage(hidden_states, eps, T, H)
    if H % P_MAX == 0 and H // P_MAX <= P_MAX and (H // P_MAX) * T <= F_MAX:
        xt_chunks = T_._transpose_activations_banked(xt, gamma, T, H)
    else:
        xt_chunks = T_._transpose_activations(xt, T_._load_gamma_broadcast(gamma, H, T), T, H)
    n_programs = nl.num_programs(axes=0) if nl.program_ndim() != 0 else 1
    cols = v_s // n_programs
    col0 = nl.program_id(0) * cols if n_programs > 1 else 0
    logits_sb = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    for v_tile in TiledRange(cols, F_MAX):
        v0, v_len = v_tile.start_offset, v_tile.size
        acc_ps = nl.ndarray((P_MAX, F_MAX), dtype=nl.float32, buffer=nl.psum)
        for c in range(div_ceil(H, P_MAX)):
            h0 = c * P_MAX
            h_len = min(P_MAX, H - h0)
            w_sb = nl.ndarray((P_MAX, F_MAX), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=w_sb[0:h_len, 0:v_len], src=lm_head_weight_t[h0:h0 + h_len, col0 + v0:col0 + v0 + v_len],
                          dge_mode=nisa.dge_mode.none)
            nisa.nc_matmul(dst=acc_ps[0:T, 0:v_len], stationary=xt_chunks[c][0:h_len, 0:T],
                           moving=w_sb[0:h_len, 0:v_len], accumulate=c > 0)
        nisa.tensor_scalar(dst=logits_sb[0:T, v0:v0 + v_len], data=acc_ps[0:T, 0:v_len], op0=nl.multiply,
                           operand0=rms[0:T, 0:1])
    logits = None
    if emit_logits:
        logits = logits_out if logits_out is not None else nl.ndarray((T, v_s), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=logits[0:T, col0:col0 + cols], src=logits_sb[0:T, 0:cols])
    score_sb = T_.gumbel_scores(logits_sb, T, cols, col0, sample)
    # the filter: tokens below the row's threshold leave the draw
    inv = _sb((P_MAX, 1))
    nisa.dma_copy(dst=inv[0:T, 0:1], src=sample["inv"][0:T, 0:1])
    fk = _sb((P_MAX, 1))
    nisa.dma_copy(dst=fk[0:T, 0:1], src=filt["k"][0:T, 0:1])
    fp = _sb((P_MAX, 1))
    nisa.dma_copy(dst=fp[0:T, 0:1], src=filt["p"][0:T, 0:1])
    tau = filter_threshold(logits_sb, T, cols, inv, dict(k=fk, p=fp), vocab_replica_group)
    low = _sb((P_MAX, cols))
    nisa.tensor_scalar(dst=low[0:T, 0:cols], data=logits_sb[0:T, 0:cols], op0=nl.less, operand0=tau[0:T, 0:1])
    nisa.scalar_tensor_tensor(dst=score_sb[0:T, 0:cols], data=low[0:T, 0:cols], op0=nl.multiply, operand0=_NEG,
                              op1=nl.add, operand1=score_sb[0:T, 0:cols])
    local_max, local_idx = T_._local_argmax(score_sb, vocab_base, T, cols, col0)
    if n_programs > 1:
        tokens = T_._global_argmax_lnc2(local_max, local_idx, vocab_replica_group, vocab_size, T)
    else:
        tokens = T_._global_argmax(local_max, local_idx, vocab_replica_group, vocab_size, T)
    return (logits, tokens) if emit_logits else (tokens,)
