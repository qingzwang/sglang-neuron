"""Kernel entries of the queued-launch decode (DSV41_QUEUE_DEPTH > 1; host side: queue_core).

The drafter with its block rows built on the device: the same kernel as dspark.dsv41_dspark_kernel without the host's
x_shard / t_a (rows_device builds both from row_host_ids / row_tidx / tok_in / embed_shard)."""

from .dspark import dsv41_dspark_kernel


def dsv41_dspark_q(**kw):
    return dsv41_dspark_kernel(x_shard=None, t_a=None, **kw)
