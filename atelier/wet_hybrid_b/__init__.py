"""Arch B-Hybrid: Mixed-media watercolor architecture package."""

from wet_hybrid_b.compare import build_comparison_grid, evaluate_prediction
from wet_hybrid_b.metrics import (
    anti_blur_score,
    compute_hf_metrics,
    full_grad_mag,
    hf_grad_loss_and_grad,
    patch_grad_mag,
)
from wet_hybrid_b.pipeline import run_arch_b_hybrid
from wet_hybrid_b.primitives import (
    composite_hybrid_op_inplace,
    render_hybrid_op_masks,
    replay_wet_hybrid,
    valley_peak_weights,
)
from wet_hybrid_b.refit import compact_hybrid_ops_by_gain, refit_wet_hybrid_ops

__all__ = [
    "anti_blur_score",
    "build_comparison_grid",
    "compact_hybrid_ops_by_gain",
    "composite_hybrid_op_inplace",
    "compute_hf_metrics",
    "evaluate_prediction",
    "full_grad_mag",
    "hf_grad_loss_and_grad",
    "patch_grad_mag",
    "refit_wet_hybrid_ops",
    "render_hybrid_op_masks",
    "replay_wet_hybrid",
    "run_arch_b_hybrid",
    "valley_peak_weights",
]
