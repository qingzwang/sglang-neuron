"""Hy4's hyper-connections (iHC, hc_mult = 4 residual streams) on the residual tile layout.

Each stream is a residual tile ``[P_MAX, T, H1]`` (``residual_stream``: ``tile[p, t, j] = rows[t, p * H1 + j]``),
held whole on both programs, so a sublayer's mixing runs on every partition and needs no lane exchange:

    pre   (R = 2 n mixing rows):  flat = concat_s streams_s [T, n H] (fp32)
          mixes = (flat @ fn^T) * rsqrt(mean(flat^2) + eps)                       [T, R]
          pre_s = sigmoid(mixes_s * scale_0 + base_s) + hc_eps                    s < n
          post_s = magnitude * sigmoid(mixes_{n+s} * scale_1 + base_{n+s}) + hc_eps
          x = sum_s pre_s * streams_s  (bf16: the sublayer's input, before its own norm)
    post  streams_s += post_s * delta   (fp32, rounded once to bf16)
    head  (R = n): x = sum_s (sigmoid(mixes_s * scale_0 + base_s) + hc_eps) * streams_s

as sglang_neuron/models/hy4/model.py HyperConnection computes them. ``fn`` [R, n H] fp32 loads as
``fnt[p, j, s, h] = fn[j, s H + p H1 + h]``; each partition reduces its own columns and one fp32 matmul against
a ones block sums the partials over the partitions and broadcasts the totals back to every one."""

import nki.isa as nisa
import nki.language as nl

P_MAX = 128
_STATIC_DMA = {"dge_mode": nisa.dge_mode.none}


def load_streams(rows_hbm: nl.NkiTensor, n: int) -> list:
    """HBM rows ``[T, n, H]`` (bf16) -> n stream tiles ``[P_MAX, T, H1]``."""
    T, _, H = rows_hbm.shape
    h1 = H // P_MAX
    tiles = []
    for s in range(n):
        t = nl.ndarray((P_MAX, T, h1), dtype=rows_hbm.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=rows_hbm.ap(pattern=[[h1, P_MAX], [n * H, T], [1, h1]], offset=s * H), **_STATIC_DMA)
        tiles.append(t)
    return tiles


def store_streams(rows_hbm: nl.NkiTensor, tiles: list) -> None:
    """n stream tiles -> HBM rows ``[T, n, H]``."""
    T, n, H = rows_hbm.shape
    h1 = H // P_MAX
    for s, t in enumerate(tiles):
        nisa.dma_copy(dst=rows_hbm.ap(pattern=[[h1, P_MAX], [n * H, T], [1, h1]], offset=s * H), src=t, **_STATIC_DMA)


def _mixes(tiles: list, fn: nl.NkiTensor, affine: nl.NkiTensor, rms_eps: float):
    """(per-stream fp32 copies, gates [P_MAX, T, R] = sigmoid(mixes * scale + base), every partition alike)."""
    n = len(tiles)
    _, T, h1 = tiles[0].shape
    R, W = fn.shape
    H = W // n
    fnt = nl.ndarray((P_MAX, R, n, h1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=fnt, src=fn.ap(pattern=[[h1, P_MAX], [W, R], [H, n], [1, h1]], offset=0), **_STATIC_DMA)
    aff = nl.ndarray((P_MAX, 2, R), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=aff, src=affine.ap(pattern=[[0, P_MAX], [R, 2], [1, R]], offset=0), **_STATIC_DMA)
    sf = nl.ndarray((P_MAX, T, n, h1), dtype=nl.float32, buffer=nl.sbuf)
    for s in range(n):
        nisa.tensor_copy(dst=sf[0:P_MAX, 0:T, s, 0:h1], src=tiles[s])
    # part[p, t, 0] = sum of squares, part[p, t, 1 + j] = sum s * fn_j (this partition's columns)
    part = nl.ndarray((P_MAX, T, 1 + R), dtype=nl.float32, buffer=nl.sbuf)
    sq = nl.ndarray((P_MAX, n * h1), dtype=nl.float32, buffer=nl.sbuf)
    prod = nl.ndarray((P_MAX, R, n * h1), dtype=nl.float32, buffer=nl.sbuf)
    for t in range(T):
        flat_t = sf[0:P_MAX, t, 0:n, 0:h1].reshape((P_MAX, n * h1))
        nisa.tensor_tensor(dst=sq, data1=flat_t, data2=flat_t, op=nl.multiply)
        nisa.tensor_reduce(dst=part[0:P_MAX, t, 0:1], op=nl.add, data=sq, axis=1)
        nisa.tensor_tensor(dst=prod, data1=fnt.reshape((P_MAX, R, n * h1)),
                           data2=flat_t.reshape((P_MAX, 1, n * h1)).broadcast(1, R), op=nl.multiply)
        nisa.tensor_reduce(dst=part[0:P_MAX, t, 1:1 + R], op=nl.add, data=prod, axis=2)
    ones = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    tot_ps = nl.ndarray((P_MAX, T * (1 + R)), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=tot_ps, stationary=ones, moving=part.reshape((P_MAX, T * (1 + R))))
    tot = nl.ndarray((P_MAX, T, 1 + R), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tot.reshape((P_MAX, T * (1 + R))), src=tot_ps)
    rinv = nl.ndarray((P_MAX, T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rinv, data=tot[0:P_MAX, 0:T, 0:1], op0=nl.multiply, operand0=1.0 / W, op1=nl.add,
                       operand1=rms_eps)
    nisa.activation(dst=rinv, op=nl.rsqrt, data=rinv)
    gates = nl.ndarray((P_MAX, T, R), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=gates, data1=tot[0:P_MAX, 0:T, 1:1 + R], data2=rinv.broadcast(2, R), op=nl.multiply)
    for t in range(T):
        nisa.tensor_tensor(dst=gates[0:P_MAX, t, 0:R], data1=gates[0:P_MAX, t, 0:R], data2=aff[0:P_MAX, 0, 0:R],
                           op=nl.multiply)
        nisa.tensor_tensor(dst=gates[0:P_MAX, t, 0:R], data1=gates[0:P_MAX, t, 0:R], data2=aff[0:P_MAX, 1, 0:R],
                           op=nl.add)
    nisa.activation(dst=gates, op=nl.sigmoid, data=gates)
    return sf, gates


def _combine(sf, gates, n: int, hc_eps: float, dtype) -> nl.NkiTensor:
    """x = sum_s (gates_s + hc_eps) * streams_s, rounded to ``dtype``."""
    _, T, _, h1 = sf.shape
    acc = nl.ndarray((P_MAX, T, h1), dtype=nl.float32, buffer=nl.sbuf)
    pre = nl.ndarray((P_MAX, T, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pre, data=gates[0:P_MAX, 0:T, 0:n], op0=nl.add, operand0=hc_eps)
    for t in range(T):
        for s in range(n):
            if s == 0:
                nisa.tensor_scalar(dst=acc[0:P_MAX, t, 0:h1], data=sf[0:P_MAX, t, s, 0:h1], op0=nl.multiply,
                                   operand0=pre[0:P_MAX, t, s:s + 1])
            else:
                nisa.scalar_tensor_tensor(dst=acc[0:P_MAX, t, 0:h1], data=sf[0:P_MAX, t, s, 0:h1], op0=nl.multiply,
                                          operand0=pre[0:P_MAX, t, s:s + 1], op1=nl.add,
                                          operand1=acc[0:P_MAX, t, 0:h1])
    x = nl.ndarray((P_MAX, T, h1), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=x, src=acc)
    return x


def hc_pre(tiles: list, fn: nl.NkiTensor, affine: nl.NkiTensor, rms_eps: float, hc_eps: float, magnitude: float):
    """(x tile [P_MAX, T, H1] bf16, post weights [P_MAX, T, n] fp32) of one sublayer's mixer (R = 2 n)."""
    n = len(tiles)
    sf, gates = _mixes(tiles, fn, affine, rms_eps)
    x = _combine(sf, gates, n, hc_eps, tiles[0].dtype)
    _, T, _ = tiles[0].shape
    post = nl.ndarray((P_MAX, T, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=post, data=gates[0:P_MAX, 0:T, n:2 * n], op0=nl.multiply, operand0=magnitude, op1=nl.add,
                       operand1=hc_eps)
    return x, post


def hc_head(tiles: list, fn: nl.NkiTensor, affine: nl.NkiTensor, rms_eps: float, hc_eps: float) -> nl.NkiTensor:
    """The final mixer (R = n): the head's input tile."""
    sf, gates = _mixes(tiles, fn, affine, rms_eps)
    return _combine(sf, gates, len(tiles), hc_eps, tiles[0].dtype)


def hc_post(tiles: list, post: nl.NkiTensor, delta: nl.NkiTensor) -> list:
    """streams_s + post_s * delta (fp32, one rounding) -> new stream tiles; ``delta`` a tile [P_MAX, T, H1]."""
    _, T, h1 = tiles[0].shape
    out = []
    df = nl.ndarray((P_MAX, T, h1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=df, src=delta)
    for s, tl in enumerate(tiles):
        acc = nl.ndarray((P_MAX, T, h1), dtype=nl.float32, buffer=nl.sbuf)
        for t in range(T):
            nisa.scalar_tensor_tensor(dst=acc[0:P_MAX, t, 0:h1], data=df[0:P_MAX, t, 0:h1], op0=nl.multiply,
                                      operand0=post[0:P_MAX, t, s:s + 1], op1=nl.add, operand1=tl[0:P_MAX, t, 0:h1])
        new = nl.ndarray((P_MAX, T, h1), dtype=tl.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=new, src=acc)
        out.append(new)
    return out
