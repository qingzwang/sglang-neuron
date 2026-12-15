"""nk.py: every piece of a kernel library the Hy4 decode GK uses, bound in one place.

The GK modules import these names from here and from nowhere else, so this file is the list of what the decode needs
from a kernel library and from where. One tree is named:
  nkilib   the public NKI kernel library (github.com/aws-neuron/nki-library) at the pinned commit, with this
           repository's patch (third_party/fetch_nkilib.sh; NKILIB_SRC on PYTHONPATH)
"""
# ---- the attention layer (with the Hy4 sinks / output gate patch), its indexer masks, state and selection carry
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.attention_block import (  # noqa: F401
    glm53_dsa_attention_decode_layer_trn2_kernel as glm_attention_layer,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.attention_indexer import indexer_residency_masks  # noqa: F401
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.attention_state import AttentionState  # noqa: F401
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_attention import SelectionCarry  # noqa: F401

from nkilib.models.glm53_trn2.giga_kernel.core.mtp_tail import mtp_greedy_tail  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.core.utils.kernel_helpers import div_ceil  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.core.utils.tiled_range import TiledRange  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.core.utils.kernel_assert import kernel_assert  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.core.utils.trace_names import reset_trace_names, unique_name  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.core.mtp_prologue.mtp_prologue import mtp_prologue  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.core.mtp_embed.mtp_embed_gather import glm53_mtp_embed_gather  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.mtp_block import _all_gather_columns_lnc2  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.mtp_rows import gather_head_rows as _gather_head_rows  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.mtp_rows import int32_add as _int32_add  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.mtp_rows import int32_constant as _int32_constant  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.mtp_rows import rms_norm_rows as _rms_norm_rows  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.mtp_rows import select_rows as _select_rows  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.residual_stream import load_lane_residual_lnc2  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.residual_stream import residual_add as glm_residual_add  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53 import dense_block  # noqa: F401,E402
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_proj_primitives import (  # noqa: F401,E402
    load_gamma_broadcast,
    rmsnorm_inplace,
    transpose_into_k_tiles,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53 import residual_stream  # noqa: F401,E402
# ---- expert MLPs: the public library's token-generation MoE building blocks (the tree with the row-quant
# column-tiled projections), with the GK's patch to the gate/up projection (weight prefetch, W8A8 activations, staged
# post-processing: third_party/nkilib_hy4.patch, applied to the checkout by fetch_nkilib.sh). The
# all-expert driver is the GK's own (expert_mlp.py), and so is the activation quantizer (w8a8_quant.py), installed
# into the projection's hook here.
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_tkg import mlp_tkg_down_projection, mlp_tkg_gate_up_projection  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_tkg.all_expert_impl import _select_expert_params as select_expert_params  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_tkg.mlp_parameters import MLPExpertParameters, MLPParameters  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_tkg.mlp_tkg_constants import MLPTKGConstants  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_tkg.mlp_tkg_down_projection import process_down_projection  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_tkg.mlp_tkg_gate_up_projection import process_gate_up_projection  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.moe.moe_tkg.moe_tkg_affinity_masking import mask_expert_affinities  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.utils.allocator import SbufManager  # noqa: F401
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.utils.common_types import (  # noqa: F401
    ActFnType,
    DtypeMode,
    ExpertAffinityScaleMode,
    NormType,
    QuantizationType,
)
from nkilib.experimental.kimi_k3.situ_moe_kernel.core.utils.logging import get_logger  # noqa: F401

if not hasattr(mlp_tkg_gate_up_projection, "prefetch_gate_up_tiles"):
    raise ImportError(
        "the nki-library checkout on PYTHONPATH does not carry the Hy4 GK patch (gate/up projection): "
        "run third_party/fetch_nkilib.sh and point NKILIB_SRC at the directory it prints")
from hy4kern import w8a8_quant  # noqa: E402,F401

mlp_tkg_gate_up_projection._w8a8 = w8a8_quant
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


