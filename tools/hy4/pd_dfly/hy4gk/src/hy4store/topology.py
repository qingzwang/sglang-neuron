# SPDX-License-Identifier: Apache-2.0
"""Frozen topology of the GLM-5.2 decode gigakernel at its LNC2 points: one, two or four nodes.

Pure Python: no torch, no nki. A ``trn2.48xlarge`` node at LNC2 has 64 ranks. The
decode world is one node (64 ranks), two nodes (128 ranks) or four nodes (256 ranks),
and :class:`World` holds the values that change with the node count:

* One node runs CP4 (the kernel's frozen default point, ``lnc2_token_topology(64)``:
  ``T_shard = 2, CP4, token_shard 16, key_size 4``, ``lnc2_head_shard = 1``). A sequence
  spans the 4 ranks of one chip, each rank owns two token rows, and the node serves 16
  sequences. The query group, the token group and the CP group are the same 4 ranks
  (:attr:`World.query_group`): rank ``r`` holds query shard ``r % 4`` (a quarter of
  ``wq_a`` / ``wkv_a`` / ``wq_b``, 16 absorbed heads), and the indexer query shards over
  the key group, which is that CP group too. The MoE is the one-node dense dispatch (not
  the two-level one): EP64, ``256 / 64 = 4`` whole routed experts a rank, and the shared
  expert at TP8 as ONE sub-expert of 256 intermediate columns (``lnc2_moe_widths(64)``).
  o_proj stays TP16 and the dense MLP TP8. A one-node world has its own store (kernel
  rank ``r`` is store rank ``r``), not the two-node CP8 store below, whose query shards
  are eighths: the :class:`RankCoords` store helpers refuse it.

* Four nodes run CP8 (``lnc2_token_topology``: ``T_shard = 1, CP8, token_shard 8,
  key_size 8``). Every rank owns one token row, and a sequence spans 8 contiguous ranks
  (two chips). Each node serves 8 sequences, so the world serves 32.
* Two nodes run CP8 or CP4. ``--max-num-seqs`` selects the point (:meth:`World.of_ranks`):

  * Up to 16 sequences: CP8, as on four nodes. Each node serves 8 sequences, so the
    world serves 16.
  * Above 16 sequences: CP4 (``T_shard = 2, CP4, token_shard 16, key_size 4``). A
    sequence spans the 4 ranks of one chip, and each rank owns two token rows. Each node
    serves 16 sequences, so the world serves 32. The two chips of a chip pair make one
    query group (``lnc2_head_shard`` = 2): the query path runs the rows of both sequences
    over the 8 ranks of the pair. Thus the query weights keep the CP8 shards.

  CP8 has the shorter round, because each rank owns one token row and not two.

Every kernel launch is a grid of two programs (the two physical cores of one LNC2 rank).
On two and four nodes the query group has :data:`QUERY_GROUP` ranks: rank ``r`` holds
query shard ``r % 8``. On one node it is the CP group of 4 (:attr:`World.query_group`).

On two and four nodes the MoE is the dense two-level EP (``lnc2_dense_two_level_moe``). Each
rank holds ``256 / ranks`` whole routed experts: two on two nodes, one on four. The
shared expert runs at TP4 over the rank's chip as two TP8 sub-experts.

The weight stores keep the two-node CP8 layout (:data:`STORE_RANKS`). On two nodes,
kernel rank ``r`` is store rank ``r``. On four nodes, the attention, cache, o_proj and
dense shards repeat for each node pair, so kernel rank ``r`` reads store rank
``r % 128`` and takes its expert and shared sub-experts out of the store ranks that
hold them (:class:`RankCoords`).

The indexer key cache uses the latent cache's layout: blocks of :data:`BLOCK_SIZE`
positions, dealt round-robin over the CP group (:data:`INDEXER_BLOCK`). So the indexer
keys of a rank are the positions of its latent rows.

This module is the host-side mirror of the kernel's frozen topology values; the Hy4 store builder
(:mod:`.build_hy4_store`) uses the one-node world ``World(1, CP4)`` only.

Context is a parameter (:class:`Geometry`): 131072 and 1048576 are both valid. At
1M the 78-layer latent cache is past the 4 GiB DMA-offset limit, and the kernel
takes it as two stacks (``kv_cache_all`` + ``kv_cache_hi_all``), split where
``kv_cache_stack_starts`` says.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

# ---- the selected kernel points ------------------------------------------------------------

USE_LNC2 = True
PROGRAMS = 2
"""LNC2: one rank is two physical cores, traced as a grid of two programs."""
NODE_RANKS = 64
DECODE_NODES = (1, 2, 4)
"""Node counts with a validated decode point. The world size is ``64 * nodes``."""
CHIP_RANKS = 4
"""LNC2 ranks per Trainium2 chip: the shared expert's TP group."""

SPEC = 8
NUM_DRAFTS = SPEC - 1
CP8 = 8
CP4 = 4
QUERY_GROUP = 8
"""Ranks of one query group on two and four nodes: one CP8 group, or the two CP4 groups of a
chip pair. The query weights, ``embed_tokens`` and ``eh_proj`` shard over it. One node's query
group is its CP4 group (:data:`ONE_NODE_QUERY_GROUP`, :attr:`World.query_group`)."""
ONE_NODE_QUERY_GROUP = CP4
"""One node: the query group is the token group is the CP group, 4 ranks (``lnc2_head_shard = 1``)."""

TP_SIZE = 8
OPROJ_TP = 16
NUM_EXPERTS = 256
TOP_K = 8
# lnc2_moe_widths(ranks, dense_two_level=True):
# (256 / ranks local experts, routed intermediate, shared sub-experts, shared intermediate)
ROUTED_INTERMEDIATE = 2048
SHARED_EXPERTS = TP_SIZE // CHIP_RANKS
"""Shared sub-experts per rank on two and four nodes: a TP4 shard is two TP8 shards, each with
its own block scales. One node runs one TP8 sub-expert (:attr:`World.shared_experts`)."""
SHARED_INTERMEDIATE = 256
"""Intermediate width of one shared sub-expert (one TP8 shard)."""
DENSE_INTERMEDIATE = 1536 * 8 // TP_SIZE

# ---- the weight-store world ----------------------------------------------------------------

STORE_RANKS = 128
STORE_CP_DEGREE = CP8
"""Ranks a store holds shards for: the two-node CP8 layout (``ep = 128``, two experts a rank).
Every shard but the experts and the shared expert is the same at each world's rank ``r % 128``."""
STORE_LOCAL_EXPERTS = NUM_EXPERTS // STORE_RANKS

NUM_LAYERS = 78
MTP_LAYER = 78
FIRST_DENSE_LAYERS = 3
SPARSE_LAYERS = NUM_LAYERS - FIRST_DENSE_LAYERS
"""Trunk layers with a sparse MoE. The router, the experts and their norm stack on this axis."""
INDEX_SHARE_PERIOD = 4
INDEX_SKIP_TOPK_OFFSET = 3

HIDDEN = 6144
VOCAB = 154880
NUM_HEADS = 64
QK_NOPE_HEAD_DIM = 192
QK_ROPE_HEAD_DIM = 64
KV_LORA_RANK = 512
V_HEAD_DIM = 256
Q_LORA_RANK = 2048
IDX_N_HEADS = 32
IDX_HEAD_DIM = 128
IDX_ROPE_DIM = 64
INDEX_TOPK = 2048
EMBED_VOCAB_SHARD = VOCAB // QUERY_GROUP
"""``embed_tokens`` is vocab-sharded over the query group."""
HEAD_VOCAB_SHARD = VOCAB // NODE_RANKS
"""``lm_head`` is vocab-sharded over one node's ranks and replicated across nodes."""

BLOCK_SIZE = 32
KV_CACHE_ROW_BYTES = 640
KV_CACHE_STACK_NAMES = ("kv_cache_all", "kv_cache_hi_all", "kv_cache_hi2_all", "kv_cache_hi3_all")
KV_CACHE_STACK_LIMIT_BYTES = 1 << 32
ROPE_HALF = QK_ROPE_HEAD_DIM // 2
ROPE_THETA = 8_000_000.0

INDEXER_BLOCK = BLOCK_SIZE
"""The indexer key cache's round-robin block (``attention.gigakernel_idx_rr_block``).
Key rank ``r`` holds the blocks ``b`` of ``INDEXER_BLOCK`` positions with ``b % key_size == r``,
in order. This is the latent cache's layout, because the key size is the CP degree. The host
helpers are ``round_state.rr_owner``, ``rr_local`` and ``rr_threshold``."""

MIN_CONTEXT = 131072
CONTEXTS = (131072, 1048576)
"""Contexts with a validated kernel build. Others that satisfy the kernel's divisibility
rule also trace; :class:`Geometry` accepts them."""

SEQUENCE_BUCKETS = (8192, 20480, 40960, 98304)
"""Sequence buckets with a validated kernel build (``indexer_key_limit``). A bucket NEFF
scores only the indexer keys below position ``bucket``. This is exact for a round whose
every position stays below ``bucket``."""

ReplicaGroupSpec = tuple[tuple[int, ...], ...]


def is_full_indexer_layer(layer: int) -> bool:
    """Whether model layer ``layer`` runs the DSA indexer: 0, 1, 2, 6, 10, ..., 74, and 78.

    ``megakernel._is_full_layer`` at ``layer_offset = 0``.
    """
    return max(layer - INDEX_SKIP_TOPK_OFFSET + 1, 0) % INDEX_SHARE_PERIOD == 0


FULL_INDEXER_LAYERS = tuple(layer for layer in range(NUM_LAYERS) if is_full_indexer_layer(layer))


def kv_cache_stack_starts(num_layers: int, layer_bytes: int) -> tuple[int, ...]:
    """First layer of each upper latent-cache stack; ``megakernel.kv_cache_stack_starts``."""
    for stacks in range(1, len(KV_CACHE_STACK_NAMES) + 1):
        per_stack = -(-num_layers // stacks)
        if per_stack * layer_bytes < KV_CACHE_STACK_LIMIT_BYTES:
            return tuple(range(per_stack, num_layers, per_stack))
    raise ValueError(
        f"{num_layers} cache layers of {layer_bytes} bytes need more than "
        f"{len(KV_CACHE_STACK_NAMES)} stacks"
    )


@dataclass(frozen=True)
class Geometry:
    """Context-dependent sizes of one rank's caches and tables.

    One sequence per CP group, so a rank's paged latent cache is exactly its
    ``1 / cp_degree`` of one sequence: ``num_blocks = local_blocks``. The key size is the
    CP degree. Get the geometry of a world from :meth:`World.geometry`.
    """

    context: int = CONTEXTS[-1]
    cp_degree: int = CP8

    def __post_init__(self) -> None:
        if self.cp_degree not in (CP4, CP8):
            raise ValueError(f"cp_degree must be {CP4} or {CP8}, got {self.cp_degree}")
        alignment = BLOCK_SIZE * self.cp_degree * self.key_size
        if self.context < MIN_CONTEXT or self.context % alignment:
            raise ValueError(
                f"context must be >= {MIN_CONTEXT} and a multiple of block * cp * key = "
                f"{alignment}, got {self.context}"
            )

    @property
    def key_size(self) -> int:
        """Ranks of the indexer key group: the CP group."""
        return self.cp_degree

    @property
    def local_blocks(self) -> int:
        """Blocks of the sequence this CP rank owns (every ``cp_degree``-th block)."""
        return self.context // BLOCK_SIZE // self.cp_degree

    @property
    def num_blocks(self) -> int:
        return self.local_blocks

    @property
    def block_table_width(self) -> int:
        """``local_blocks + 1``: column 0 is the CP-shift sentinel, never a block."""
        return self.local_blocks + 1

    @property
    def idx_keys(self) -> int:
        """Indexer key rows one key rank holds: every ``key_size``-th block (:data:`INDEXER_BLOCK`)."""
        return self.context // self.key_size

    def indexer_key_limit(self, sequence_bucket: int) -> int:
        """The kernel's ``indexer_key_limit`` for rounds whose positions stay below
        ``sequence_bucket``; 0 (score every key) when the bucket is the whole context.

        The limit is a position. The kernel converts it to the rows of each key rank.

        Raises:
            ValueError: the bucket has no validated build.
        """
        if sequence_bucket >= self.context:
            return 0
        if sequence_bucket not in SEQUENCE_BUCKETS:
            raise ValueError(
                f"sequence bucket {sequence_bucket} at context {self.context} has no validated "
                f"build. Use one of {SEQUENCE_BUCKETS}, or the whole context."
            )
        return sequence_bucket

    @property
    def kv_layer_bytes(self) -> int:
        return self.num_blocks * BLOCK_SIZE * KV_CACHE_ROW_BYTES

    @cached_property
    def kv_cache_stacks(self) -> tuple[tuple[str, int, int], ...]:
        """``(input name, first layer, end layer)`` of every latent-cache stack, lowest first."""
        bounds = (0, *kv_cache_stack_starts(NUM_LAYERS, self.kv_layer_bytes), NUM_LAYERS)
        return tuple(
            (KV_CACHE_STACK_NAMES[i], bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)
        )

    @property
    def upper_kv_cache_names(self) -> tuple[str, ...]:
        """The extra stacks past ``kv_cache_all``, in kernel argument (and output) order."""
        return tuple(name for name, _, _ in self.kv_cache_stacks[1:])

    @property
    def rope_rows(self) -> int:
        """Positions a round can rotate: verify rows reach ``context - 1``, MTP_k queries ``N + 5``."""
        return self.context + SPEC


CP_DEGREES = {1: (CP4,), 2: (CP8, CP4), 4: (CP8,)}
"""The CP degrees each node count serves, the shortest round first."""


@dataclass(frozen=True)
class World:
    """The decode world: one, two or four ``trn2.48xlarge`` nodes at LNC2, at one CP degree.

    One node runs CP4 (query group = CP group, module docstring). Four nodes run CP8. Two nodes run CP8 (16 sequences) or CP4 chip pairs (32 sequences),
    see :data:`CP_DEGREES`. :meth:`of_ranks` selects the point of an engine. The kernel
    selects its point from ``ep_size``, which is :attr:`ranks`, and from the width of the
    CP replica group.

    Example:
        >>> World(2, CP4).num_seqs
        32
    """

    nodes: int
    cp_degree: int

    def __post_init__(self) -> None:
        if self.nodes not in DECODE_NODES:
            raise ValueError(
                f"the decode gigakernel runs on {' or '.join(map(str, DECODE_NODES))} trn2 nodes, "
                f"not {self.nodes}"
            )
        if self.cp_degree not in CP_DEGREES[self.nodes]:
            raise ValueError(
                f"{self.nodes} nodes run CP{' or CP'.join(map(str, CP_DEGREES[self.nodes]))}, "
                f"not CP{self.cp_degree}"
            )

    @classmethod
    def of_ranks(cls, ranks: int, max_num_seqs: int) -> World:
        """The world of an engine with ``ranks`` LNC2 ranks and ``max_num_seqs`` sequences.

        The world is the point with the shortest round that holds ``max_num_seqs``
        sequences. The decode model and the KV connector both call this, so both get
        the same point.

        Example:
            >>> World.of_ranks(128, 16).cp_degree, World.of_ranks(128, 32).cp_degree
            (8, 4)

        Raises:
            ValueError: no decode point has ``ranks`` ranks, or no point of ``ranks``
                ranks holds ``max_num_seqs`` sequences.
        """
        if ranks % NODE_RANKS or ranks // NODE_RANKS not in DECODE_NODES:
            sizes = ", ".join(f"{nodes * NODE_RANKS} ({nodes} nodes)" for nodes in DECODE_NODES)
            raise ValueError(
                f"the engine world is {ranks} ranks, and the decode gigakernel runs on {sizes}. "
                f"Set --tensor-parallel-size to one of these values and --data-parallel-size to 1."
            )
        nodes = ranks // NODE_RANKS
        worlds = [cls(nodes, cp) for cp in CP_DEGREES[nodes]]
        for world in worlds:
            if max_num_seqs <= world.num_seqs:
                return world
        most = max(world.num_seqs for world in worlds)
        raise ValueError(
            f"--max-num-seqs is {max_num_seqs}, and the decode gigakernel on {nodes} nodes "
            f"holds at most {most} sequences. Set --max-num-seqs to {most} or less."
        )

    @property
    def ranks(self) -> int:
        """World size. Also the kernel's ``ep_size``, which is how it selects this point."""
        return self.nodes * NODE_RANKS

    @property
    def key_size(self) -> int:
        """Ranks of the indexer key group: the CP group."""
        return self.cp_degree

    @property
    def query_group(self) -> int:
        """Ranks of one query group: the CP4 group on one node, :data:`QUERY_GROUP` (8) else."""
        return ONE_NODE_QUERY_GROUP if self.nodes == 1 else QUERY_GROUP

    @property
    def head_shard(self) -> int:
        """CP groups in one query group (``lnc2_head_shard``): 2 at two-node CP4, else 1."""
        return self.query_group // self.cp_degree

    @property
    def dense_two_level(self) -> bool:
        """Whether the MoE is the dense two-level EP (``lnc2_dense_two_level_moe``): not on one node."""
        return self.nodes > 1

    @property
    def shared_experts(self) -> int:
        """Shared sub-experts a rank holds (``lnc2_moe_widths``): one TP8 shard on one node, else
        :data:`SHARED_EXPERTS` (the chip's TP4 shard as two TP8 shards)."""
        return 1 if self.nodes == 1 else SHARED_EXPERTS

    @property
    def embed_vocab_shard(self) -> int:
        """``embed_tokens`` rows a rank holds: the vocabulary over the query group."""
        return VOCAB // self.query_group

    @property
    def t_shard(self) -> int:
        """Token rows each rank owns: the 8 rows of its sequence over its CP group."""
        return SPEC // self.cp_degree

    @property
    def token_shard(self) -> int:
        """CP groups on one node (``lnc2_token_topology``)."""
        return NODE_RANKS // self.cp_degree

    @property
    def node_rows(self) -> int:
        """Token rows per node: the head group's rows, and so the length of ``tokens``."""
        return NODE_RANKS * self.t_shard

    @property
    def node_seqs(self) -> int:
        """Sequences one node serves per round."""
        return self.node_rows // SPEC

    @property
    def query_seqs(self) -> int:
        """Sequences of one query group: the rows of ``cos``, the MTP rows and the carry."""
        return self.head_shard

    @property
    def query_rows(self) -> int:
        return self.query_seqs * SPEC

    @property
    def num_seqs(self) -> int:
        """Sequences the world serves per round: the decode batch."""
        return self.nodes * self.node_seqs

    @property
    def local_experts(self) -> int:
        """Routed experts each rank holds whole."""
        return NUM_EXPERTS // self.ranks

    def geometry(self, context: int = CONTEXTS[-1]) -> Geometry:
        """The cache geometry of one rank of this world at ``context``."""
        return Geometry(context, self.cp_degree)

    def coords(self, rank: int) -> RankCoords:
        return RankCoords(rank, self)

    def replica_groups(self) -> dict[str, ReplicaGroupSpec]:
        """Every caller-supplied replica group as static tuples, in :data:`REPLICA_GROUP_ORDER`.

        Static tuples, not ``ReplicaGroup`` objects: Dynamo cannot carry a ReplicaGroup across
        the trace boundary, so the launch shim rebuilds them in-trace from these. The kernel
        builds its MoE inter-node and node groups and its chip groups itself. The token group
        is the query group.
        """
        cp_blocks = _contiguous(self.cp_degree, self.ranks)
        singletons = tuple((rank,) for rank in range(self.ranks))
        return {
            "token": _contiguous(self.query_group, self.ranks),
            "cp": cp_blocks,
            "head": singletons,
            "seq": singletons,
            "key": cp_blocks,
            "oproj": _contiguous(OPROJ_TP, self.ranks),
            "ep": (tuple(range(self.ranks)),),
            "tp": _contiguous(TP_SIZE, self.ranks),
            # The head is node-local: one vocab group per node (megakernel._validate_mtp_round).
            "vocab": _contiguous(NODE_RANKS, self.ranks),
        }


WORLDS = tuple(World(nodes, cp) for nodes in DECODE_NODES for cp in CP_DEGREES[nodes])
STORE_WORLD = World(STORE_RANKS // NODE_RANKS, STORE_CP_DEGREE)
"""The world a store's shards are cut for: its rank ``r`` is this world's rank ``r``."""


@dataclass(frozen=True)
class RankCoords:
    """One global rank's place in the grid of its :class:`World`.

    ``cp_rank`` (latent block owner) and ``key_rank`` (indexer key shard) coincide at both
    points, but they are different axes of the kernel and are kept apart so each call site
    states which one it means. ``query_position`` is the rank's place in its query group:
    the CP rank at CP8, and ``query_slot * 4 + cp_rank`` at two-node CP4. The decomposition
    is the kernel driver's ``Topology`` (``mtp_round_inputs.py``) at the world's point.
    """

    rank: int
    world: World

    def __post_init__(self) -> None:
        if not 0 <= self.rank < self.world.ranks:
            raise ValueError(f"rank must be in [0, {self.world.ranks}), got {self.rank}")

    @property
    def node(self) -> int:
        return self.rank // NODE_RANKS

    @property
    def node_rank(self) -> int:
        return self.rank % NODE_RANKS

    @property
    def seq(self) -> int:
        """This rank's sequence within its node, ``0 .. world.node_seqs - 1``."""
        return self.node_rank // self.world.cp_degree

    @property
    def global_seq(self) -> int:
        """This rank's sequence in the world batch, ``0 .. world.num_seqs - 1``."""
        return self.rank // self.world.cp_degree

    @property
    def cp_rank(self) -> int:
        return self.rank % self.world.cp_degree

    @property
    def key_rank(self) -> int:
        return self.rank % self.world.key_size

    @property
    def query_position(self) -> int:
        """Position in this rank's contiguous query group of :attr:`World.query_group` ranks."""
        return self.rank % self.world.query_group

    @property
    def query_slot(self) -> int:
        """This rank's sequence within its query group (the kernel's ``_query_slot``)."""
        return self.query_position // self.world.cp_degree

    @property
    def query_first_seq(self) -> int:
        """The first sequence of this rank's query group, in the world batch."""
        return self.global_seq - self.query_slot

    @property
    def slot(self) -> int:
        """``mtp_slot_index``: this rank's first row of its query group's rows."""
        return self.world.t_shard * self.query_position

    @property
    def seq_base(self) -> int:
        """``mtp_seq_base``: the first row of this rank's query group in its node's ``tokens``."""
        return (self.seq - self.query_slot) * SPEC

    @property
    def own_rows_base(self) -> int:
        """The first row of this rank's own sequence in its node's ``tokens``."""
        return self.seq * SPEC

    @property
    def cp_shift(self) -> int:
        """The CP position shift; ``positions`` and ``cp_pos_offset`` both carry it."""
        return (self.world.cp_degree - self.cp_rank) * BLOCK_SIZE

    @property
    def key_offset(self) -> int:
        """The kernel's ``key_offset``: the position of row 0 of this rank's indexer cache."""
        return self.key_rank * INDEXER_BLOCK

    @property
    def embed_vocab_base(self) -> int:
        return self.query_position * self.world.embed_vocab_shard

    @property
    def head_vocab_base(self) -> int:
        return self.node_rank * HEAD_VOCAB_SHARD

    @property
    def oproj_position(self) -> int:
        """Position in this rank's contiguous 16-rank o_proj block."""
        return self.rank % OPROJ_TP

    @property
    def tp_rank(self) -> int:
        """Position in this rank's contiguous TP8 shared/dense group."""
        return self.rank % TP_SIZE

    @property
    def experts(self) -> range:
        """The routed experts this rank holds whole (dense two-level dispatch)."""
        width = self.world.local_experts
        return range(self.rank * width, (self.rank + 1) * width)

    @property
    def chip_position(self) -> int:
        """Position in this rank's chip: its TP4 shard of the shared expert."""
        return self.rank % CHIP_RANKS

    # -- where this rank's shards sit in a two-node store (STORE_RANKS) --

    def _two_node_store(self) -> None:
        if self.world.nodes == 1:
            raise ValueError(
                "a one-node world reads a one-node store (kernel rank r is store rank r); the two-node "
                "CP8 store's query shards are eighths, not the one-node quarters"
            )

    @property
    def store_rank(self) -> int:
        """The store rank holding this rank's attention, indexer, router, dense, o_proj and
        head shards: the same query, TP8, o_proj and node position."""
        self._two_node_store()
        return self.rank % STORE_RANKS

    @property
    def expert_store_rank(self) -> int:
        """The store rank holding this rank's routed experts."""
        self._two_node_store()
        return self.experts.start // STORE_LOCAL_EXPERTS

    @property
    def expert_store_slice(self) -> slice:
        """This rank's experts within :attr:`expert_store_rank`'s expert axis."""
        self._two_node_store()
        first = self.experts.start % STORE_LOCAL_EXPERTS
        return slice(first, first + self.world.local_experts)

    @property
    def shared_store_ranks(self) -> tuple[int, ...]:
        """The store ranks holding the TP8 shards that make up this rank's TP4 shared shard,
        in sub-expert order: TP8 positions ``2c`` and ``2c + 1`` of chip position ``c``, taken
        from the store's TP8 group that :attr:`store_rank` belongs to."""
        self._two_node_store()
        group = self.store_rank - self.store_rank % TP_SIZE
        first = self.chip_position * SHARED_EXPERTS
        return tuple(group + first + part for part in range(SHARED_EXPERTS))


def _contiguous(width: int, ranks: int) -> ReplicaGroupSpec:
    return tuple(tuple(range(start, start + width)) for start in range(0, ranks, width))


REPLICA_GROUP_ORDER = ("token", "cp", "head", "seq", "key", "oproj", "ep", "tp", "vocab")
"""The kernel's caller-supplied groups: eight positional, then ``vocab_replica_group``."""


__all__ = [
    "CONTEXTS",
    "CP4",
    "CP8",
    "CP_DEGREES",
    "DECODE_NODES",
    "FULL_INDEXER_LAYERS",
    "Geometry",
    "INDEXER_BLOCK",
    "ONE_NODE_QUERY_GROUP",
    "QUERY_GROUP",
    "REPLICA_GROUP_ORDER",
    "SEQUENCE_BUCKETS",
    "STORE_RANKS",
    "STORE_WORLD",
    "WORLDS",
    "RankCoords",
    "World",
    "kv_cache_stack_starts",
]
