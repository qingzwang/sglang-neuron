"""rows.py: small row helpers of the Hy4 GK that the kernel library does not provide."""
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from hy4kern.nk import kernel_assert, unique_name


def all_gather_rows(src: nl.NkiTensor, group: ReplicaGroup, rows: int, H: int) -> nl.NkiTensor:
    """Every rank's ``src`` [rows, H] concatenated along the rows, in group order -> [rows * degree, H] private HBM.
    One SBUF tile: the gathered rows must fit 128 partitions. The gather is SBUF to SBUF (lane-local at LNC2: each
    program gathers its own copy)."""
    degree = len(group._value[0])
    kernel_assert(rows * degree <= 128, f"[Hy4 GK rows] a gather of {rows * degree} rows exceeds one tile")
    src_sb = nl.ndarray((rows, H), dtype=src.dtype, buffer=nl.sbuf)
    dst_sb = nl.ndarray((rows * degree, H), dtype=src.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=src_sb[0:rows, 0:H], src=src[0:rows, 0:H])
    ncc.all_gather(srcs=[src_sb], dsts=[dst_sb], replica_group=group, collective_dim=0)
    out = nl.ndarray((rows * degree, H), dtype=src.dtype, buffer=nl.private_hbm, name=unique_name("mtp_head_rows"))
    nisa.dma_copy(dst=out[0 : rows * degree, 0:H], src=dst_sb[0 : rows * degree, 0:H])
    return out
