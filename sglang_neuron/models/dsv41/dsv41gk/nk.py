"""nk.py: every piece of the NKI kernel library the decode GK uses, bound in one place.

The GK modules import these names from here and from nowhere else, so this file is the list of what the decode needs
from a kernel library and from where. Two trees are named today:
  nkilib   the public NKI kernel library (github.com/aws-neuron/nki-library) at the pinned commit
           (tools/dsv41/third_party/fetch_nkilib.sh; NKILIB_SRC on PYTHONPATH)
  hy4gk    the Hy4 giga-kernel package (not public); its uses are being moved to the public library and to code of
           this package, one group at a time
"""
# ---- trace-unique buffer names (one counter a kernel trace: every user below must take the same one)
from nkilib.models.glm53_trn2.giga_kernel.core.utils import trace_names as _trace_names
from nkilib.models.glm53_trn2.giga_kernel.core.utils.trace_names import reset_trace_names, unique_name  # noqa: F401
# ---- small utilities
from nkilib.models.glm53_trn2.giga_kernel.core.utils.kernel_assert import kernel_assert  # noqa: F401
from nkilib.models.glm53_trn2.giga_kernel.core.utils.kernel_helpers import div_ceil  # noqa: F401
from nkilib.models.glm53_trn2.giga_kernel.core.utils.tiled_range import TiledRange  # noqa: F401
# ---- attention projection primitives
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_proj_primitives import (  # noqa: F401
    load_gamma_broadcast,
    rmsnorm_inplace,
    transpose_into_k_tiles,
)
# ---- indexer: the global top-k merge of the per-lane candidates
from nkilib.models.glm53_trn2.giga_kernel.core.attention.indexer_tkg.indexer_topk_merge import indexer_topk_merge  # noqa: F401
# ---- head: the library tail's stages (norm, LM head transposes, local / global argmax); head_sample.py composes them
# with the GK's sampling and filter
from nkilib.models.glm53_trn2.giga_kernel.core.mtp_tail import mtp_greedy_tail  # noqa: F401
# ---- residual lanes at LNC2 (the library's lane exchange and tile access pattern) and the head-row gather; the row
# publication / tile loads are the GK's own (lanes.py)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.mtp_rows import gather_head_rows  # noqa: F401
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.residual_stream import _tile_ap as tile_ap  # noqa: F401
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.residual_stream import load_lane_residual_lnc2  # noqa: F401

from dsv41gk.lanes import load_rows as load_residual  # noqa: E402,F401
from dsv41gk.lanes import publish_lane_half as _publish_lane_half  # noqa: E402,F401
from dsv41gk.lanes import publish_rows as _publish_rows  # noqa: E402,F401
# ---- routed-expert MoE and its router
from hy4gk.nkilib.core.moe import moe_tkg  # noqa: F401
from hy4gk.nkilib.core.moe.moe_tkg import all_expert_impl, mlp_tkg_down_projection, mlp_tkg_gate_up_projection, w8a8_quant  # noqa: F401
from hy4gk.nkilib.core.utils.common_types import ActFnType, DtypeMode, ExpertAffinityScaleMode, MoEAllToAllVStrategy  # noqa: F401
from nkilib.experimental.deepseek_v32.deepseek_v3_router import DeepseekV3RouterShape  # noqa: F401
import importlib as _importlib

# (the package also exports a kernel named like its module: take the module by its dotted name)
_router = _importlib.import_module("nkilib.experimental.deepseek_v32.deepseek_v3_router.deepseek_v3_router")
from nkilib.experimental.deepseek_v32.deepseek_v3_router.deepseek_v3_router import _select_top_experts  # noqa: F401


class _StaticDma:
    """A module's ``nisa`` with ``dma_copy`` defaulting to the static descriptor mode (``dge_mode.none``): the GK's
    small constant loads have trace-time addresses, and it states that instead of leaving the mode to the compiler."""

    def __init__(self, nisa):
        self._nisa = nisa

    def __getattr__(self, name):
        return getattr(self._nisa, name)

    def dma_copy(self, *args, **kwargs):
        kwargs.setdefault("dge_mode", self._nisa.dge_mode.none)
        return self._nisa.dma_copy(*args, **kwargs)


def _add_selection_bias(*args, **kwargs):
    """The library router's selection-bias add, its bias load issued as a static DMA."""
    saved = _router.nisa
    _router.nisa = _StaticDma(saved)
    try:
        return _router._add_selection_bias(*args, **kwargs)
    finally:
        _router.nisa = saved


def hc_streams():
    """The stream load / store helpers of the mHC unit-test entry (engram.engram_test)."""
    from dsv41gk import lanes

    return lanes


# ---- transition (until the MoE is on the public library too): the hy4gk modules still in use number their buffer
# names with their own counter cell; forward that cell to the public library's counter, so a kernel trace has one
# sequence of names and reset_trace_names restarts it for every user.
import hy4gk.nkilib.models.glm53.core.utils.trace_names as _hy4_trace_names  # noqa: E402


class _SharedCounter:
    def __getitem__(self, i):
        return getattr(_trace_names._STATE, "count", 0)

    def __setitem__(self, i, value):
        _trace_names._STATE.count = value


_hy4_trace_names._COUNTER = _SharedCounter()
