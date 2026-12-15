"""dense.py: the Hy4 GK's dense MLP sublayer (model layer 0 and the DFly draft layers): TP8 over 8 consecutive ranks.

Built from the kernel library's dense block (nk.dense_block): its TP8 all-gather of the group's rows, its local bf16
SwiGLU MLP (RMSNorm inside, output in SBUF) and its TP8 reduce-scatter. Different from the library's layer entry in
two ways, which is why the entry is the GK's own: with ``add_residual`` off it returns the MLP **delta** (the trunk:
Hy4's hyper-connections add it to the four residual streams with their own weights; the DFly draft layers have one
plain residual and keep the add), and it takes Hy4's intermediate shard (18432 / 8 = 2304 columns a rank; the
library entry asserts GLM's 1536).

Contract: ``x_shard`` [T, 6144] bf16 lane-owned shared-HBM rows (program p owns columns [p H/2, (p+1) H/2)); returns
lane-owned shared-HBM rows [T, 6144] bf16: the delta, or ``x_shard + delta`` with ``add_residual``."""
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from hy4kern.nk import dense_block as D
from hy4kern.nk import kernel_assert, unique_name

_ERR = "[Hy4 GK dense]"
_LNC_CORES = (0, 1)
H, TP_SIZE = 6144, 8
INTERMEDIATE_SHARDS = (1536, 2304)


def _validate(x_shard, gamma, gate_weights, up_weights, down_weights, tp_replica_group: ReplicaGroup) -> None:
    T = x_shard.shape[0]
    I = gate_weights.shape[1]
    kernel_assert(nl.num_programs(axes=0) == 2, f"{_ERR} requires an LNC2 launch")
    kernel_assert(x_shard.shape == (T, H) and 1 <= T * TP_SIZE <= 128, f"{_ERR} rows [T, {H}], T * {TP_SIZE} <= 128")
    kernel_assert(gamma.shape == (1, H), f"{_ERR} gamma [1, {H}]")
    kernel_assert(I in INTERMEDIATE_SHARDS and gate_weights.shape == (H, I) and up_weights.shape == (H, I)
                  and down_weights.shape == (I, H), f"{_ERR} gate / up [{H}, I], down [I, {H}], I in {INTERMEDIATE_SHARDS}")
    groups = tp_replica_group._value
    ranks = sum(len(g) for g in groups)
    kernel_assert(groups == [list(range(s, s + TP_SIZE)) for s in range(0, ranks, TP_SIZE)],
                  f"{_ERR} TP groups must be the contiguous blocks of {TP_SIZE} ranks")


def hy4_dense_decode_layer(x_shard, gamma, gate_weights, up_weights, down_weights, tp_replica_group: ReplicaGroup,
                           eps: float, add_residual: bool):
    _validate(x_shard, gamma, gate_weights, up_weights, down_weights, tp_replica_group)
    T = x_shard.shape[0]
    pid = nl.program_id(0)
    half = H // len(_LNC_CORES)
    hidden_tp = D._tp8_all_gather_lnc2(x_shard=x_shard, tp_replica_group=tp_replica_group)
    local_out = D._local_dense_mlp_sbuf(hidden=hidden_tp, gamma=gamma, gate_weights=gate_weights,
                                        up_weights=up_weights, down_weights=down_weights, eps=eps)
    partial = nl.ndarray((T * TP_SIZE, H), dtype=nl.bfloat16, buffer=nl.shared_hbm,
                         name=unique_name("dense_partial_shared"))
    nisa.dma_copy(dst=partial.slice(dim=1, start=pid * half, end=(pid + 1) * half), src=local_out)
    nisa.core_barrier(data=partial, cores=_LNC_CORES)
    reduced = D._tp8_reduce_scatter_lnc2(partial_shared=partial, tp_replica_group=tp_replica_group)
    out = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name=unique_name("dense_decode_out"))
    own = dict(dim=1, start=pid * half, end=(pid + 1) * half)
    # the SBUF tiles in the order the validated program allocates them; the residual add only for the draft layers
    residual_sb = nl.ndarray((T, half), dtype=nl.bfloat16, buffer=nl.sbuf) if add_residual else None
    reduced_sb = nl.ndarray((T, half), dtype=nl.bfloat16, buffer=nl.sbuf)
    sum_sb = nl.ndarray((T, half), dtype=nl.bfloat16, buffer=nl.sbuf) if add_residual else reduced_sb
    nisa.dma_copy(dst=reduced_sb, src=reduced.slice(**own))
    if add_residual:
        nisa.dma_copy(dst=residual_sb, src=x_shard.slice(**own))
        nisa.tensor_tensor(dst=sum_sb, data1=residual_sb, data2=reduced_sb, op=nl.add)
    nisa.dma_copy(dst=out.slice(**own), src=sum_sb)
    nisa.core_barrier(data=out, cores=_LNC_CORES)
    return out
