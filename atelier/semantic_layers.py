"""Semantic subject/background irregular segmentation via BiRefNet-Lite ONNX (CPU)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "birefnet-general-lite.onnx"
DEFAULT_DEPTH_MODEL = Path(__file__).resolve().parent.parent / "models" / "depth-anything-v2-small.onnx"
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


@lru_cache(maxsize=2)
def _load_session(model_path: str):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])


def segment_subject_birefnet(
    src_rgb: np.ndarray,
    *,
    model_path: Path | None = None,
    max_infer_size: int = 1024,
) -> tuple[np.ndarray, dict]:
    """Run BiRefNet-Lite ONNX on CPU and return float32 subject alpha matte in [0, 1]."""
    t0 = perf_counter()
    mp = Path(model_path) if model_path is not None else DEFAULT_MODEL
    if not mp.is_file():
        raise FileNotFoundError(f"BiRefNet ONNX model not found: {mp}")

    sess = _load_session(str(mp.resolve()))
    inp = sess.get_inputs()[0]
    shape = inp.shape
    in_h = int(shape[2]) if (len(shape) >= 4 and isinstance(shape[2], int)) else max_infer_size
    in_w = int(shape[3]) if (len(shape) >= 4 and isinstance(shape[3], int)) else max_infer_size

    h, w = src_rgb.shape[:2]
    resized = cv.resize(src_rgb, (in_w, in_h), interpolation=cv.INTER_LINEAR).astype(np.float32) / 255.0
    normed = (resized - _MEAN) / _STD
    nchw = np.transpose(normed, (2, 0, 1))[None, :, :, :].astype(np.float32)

    out = sess.run(None, {inp.name: nchw})[0]
    pred = np.squeeze(out).astype(np.float32)
    if pred.ndim == 3:
        pred = pred[0]

    # Auto-apply sigmoid if model outputs raw logits
    if float(pred.min()) < -0.05 or float(pred.max()) > 1.05:
        pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -20.0, 20.0)))
    pred = np.clip(pred, 0.0, 1.0)
    alpha = cv.resize(pred, (w, h), interpolation=cv.INTER_LINEAR).astype(np.float32)
    alpha = np.clip(alpha, 0.0, 1.0)

    fg_frac = float((alpha >= 0.5).mean())
    return alpha, {
        "model": mp.name,
        "infer_size": [in_w, in_h],
        "fg_area_frac": round(fg_frac, 4),
        "seconds": round(perf_counter() - t0, 2),
    }


def build_layered_masks(
    alpha_f32: np.ndarray,
    *,
    bg_dilate_px: int = 5,
    fg_feather_sigma: float = 0.85,
    seam_outer_px: int = 4,
    seam_inner_px: int = 3,
) -> dict[str, np.ndarray]:
    """Derive foreground matte, halo-free background painting mask, and boundary seam band."""
    fg_hard = (alpha_f32 >= 0.5).astype(np.uint8)
    k_erode_bg = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * bg_dilate_px + 1, 2 * bg_dilate_px + 1))
    fg_inner = cv.erode(fg_hard, k_erode_bg)
    # Background paints everywhere OUTSIDE fg_inner (extends bg_dilate_px under foreground!)
    bg_paint_mask = (1 - fg_inner).astype(np.float32)

    if fg_feather_sigma > 0.2:
        fg_matte = np.clip(cv.GaussianBlur(alpha_f32, (0, 0), fg_feather_sigma), 0.0, 1.0).astype(np.float32)
    else:
        fg_matte = alpha_f32.astype(np.float32)

    k_out = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * seam_outer_px + 1, 2 * seam_outer_px + 1))
    k_in = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * seam_inner_px + 1, 2 * seam_inner_px + 1))
    seam_band = ((cv.dilate(fg_hard, k_out) > 0) & (cv.erode(fg_hard, k_in) == 0)).astype(np.float32)

    return {
        "fg_matte": fg_matte,
        "fg_hard": fg_hard.astype(np.float32),
        "bg_paint_mask": bg_paint_mask,
        "seam_band": seam_band,
    }


def save_mask_preview(
    src_rgb: np.ndarray,
    alpha_f32: np.ndarray,
    masks: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Save 4-panel segmentation diagnostic: Target | Alpha | FG Cutout | BG + Seam Band."""
    h, w = src_rgb.shape[:2]
    t_f = src_rgb.astype(np.float32)

    alpha_rgb = np.repeat(np.clip(np.rint(alpha_f32 * 255.0), 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
    fg_a = masks["fg_matte"][:, :, None]
    checker = np.full_like(t_f, 40.0)
    fg_vis = np.clip(np.rint(t_f * fg_a + checker * (1.0 - fg_a)), 0, 255).astype(np.uint8)

    bg_vis = (t_f * (1.0 - fg_a) + checker * fg_a).copy()
    seam = masks["seam_band"] > 0.5
    bg_vis[seam] = 0.45 * bg_vis[seam] + 0.55 * np.array([255.0, 60.0, 60.0], dtype=np.float32)
    bg_vis_u8 = np.clip(np.rint(bg_vis), 0, 255).astype(np.uint8)

    panels = [
        ("Target", Image.fromarray(src_rgb)),
        ("BiRefNet Alpha", Image.fromarray(alpha_rgb)),
        ("FG Layer (soft matte)", Image.fromarray(fg_vis)),
        ("BG + Seam Band (red)", Image.fromarray(bg_vis_u8)),
    ]
    pad, hdr = 10, 24
    canvas = Image.new("RGB", (4 * w + 5 * pad, h + hdr + 2 * pad), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for i, (lbl, im) in enumerate(panels):
        x = pad + i * (w + pad)
        draw.text((x + 4, pad + 3), lbl, fill=(238, 238, 238))
        canvas.paste(im, (x, pad + hdr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def estimate_depth_v2(
    src_rgb: np.ndarray,
    *,
    model_path: Path | None = None,
    default_size: int = 518,
) -> tuple[np.ndarray, dict]:
    """Run Depth Anything V2 Small ONNX on CPU and return normalized depth in [0, 1] (1=nearest)."""
    t0 = perf_counter()
    mp = Path(model_path) if model_path is not None else DEFAULT_DEPTH_MODEL
    if not mp.is_file():
        raise FileNotFoundError(f"Depth Anything V2 ONNX model not found: {mp}")

    sess = _load_session(str(mp.resolve()))
    inp = sess.get_inputs()[0]
    shape = inp.shape
    in_h = int(shape[2]) if (len(shape) >= 4 and isinstance(shape[2], int)) else default_size
    in_w = int(shape[3]) if (len(shape) >= 4 and isinstance(shape[3], int)) else default_size

    h, w = src_rgb.shape[:2]
    resized = cv.resize(src_rgb, (in_w, in_h), interpolation=cv.INTER_CUBIC).astype(np.float32) / 255.0
    normed = (resized - _MEAN) / _STD
    nchw = np.transpose(normed, (2, 0, 1))[None, :, :, :].astype(np.float32)

    out = sess.run(None, {inp.name: nchw})[0]
    pred = np.squeeze(out).astype(np.float32)
    if pred.ndim == 3:
        pred = pred[0]
    lo, hi = float(np.percentile(pred, 1)), float(np.percentile(pred, 99))
    norm_d = np.clip((pred - lo) / max(1e-5, hi - lo), 0.0, 1.0)
    depth = cv.resize(norm_d, (w, h), interpolation=cv.INTER_LINEAR).astype(np.float32)
    return np.clip(depth, 0.0, 1.0), {
        "model": mp.name,
        "infer_size": [in_w, in_h],
        "seconds": round(perf_counter() - t0, 2),
    }


def build_depth_stratified_masks(
    depth_01: np.ndarray,
    *,
    feather_sigma: float = 2.0,
    bg_dilate_px: int = 5,
) -> dict[str, np.ndarray]:
    """Partition depth map into 3 natural irregular strata (Far / Mid / Near) via 1D 3-means."""
    d_flat = depth_01.ravel()
    c = np.array([float(np.percentile(d_flat, 18)), float(np.percentile(d_flat, 52)), float(np.percentile(d_flat, 85))], dtype=np.float32)
    for _ in range(15):
        dists = np.abs(d_flat[:, None] - c[None, :])
        lbl = np.argmin(dists, axis=1)
        for k in range(3):
            pts = d_flat[lbl == k]
            if pts.size > 0:
                c[k] = float(pts.mean())
    c.sort()
    t_mid = 0.5 * (float(c[0]) + float(c[1]))
    t_near = 0.5 * (float(c[1]) + float(c[2]))

    mid_plus_hard = (depth_01 >= t_mid).astype(np.uint8)
    near_hard = (depth_01 >= t_near).astype(np.uint8)

    # Smooth morphological cleanup so depth strata don't have 1px dust specks
    k_clean = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    mid_plus_hard = cv.morphologyEx(mid_plus_hard, cv.MORPH_CLOSE, k_clean)
    mid_plus_hard = cv.morphologyEx(mid_plus_hard, cv.MORPH_OPEN, k_clean)
    near_hard = cv.morphologyEx(near_hard, cv.MORPH_CLOSE, k_clean)
    near_hard = cv.morphologyEx(near_hard, cv.MORPH_OPEN, k_clean)

    k_dil = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * bg_dilate_px + 1, 2 * bg_dilate_px + 1))
    k_out = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
    k_in = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))

    far_paint_mask = (1 - cv.erode(mid_plus_hard, k_dil)).astype(np.float32)
    mid_only = ((mid_plus_hard > 0) & (cv.erode(near_hard, k_dil) == 0)).astype(np.uint8)
    mid_paint_mask = cv.dilate(mid_only, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))).astype(np.float32)
    near_paint_mask = cv.dilate(near_hard, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))).astype(np.float32)

    mid_matte = np.clip(cv.GaussianBlur(mid_plus_hard.astype(np.float32), (0, 0), feather_sigma), 0.0, 1.0)
    near_matte = np.clip(cv.GaussianBlur(near_hard.astype(np.float32), (0, 0), max(1.0, feather_sigma * 0.65)), 0.0, 1.0)

    seam1 = (cv.dilate(mid_plus_hard, k_out) > 0) & (cv.erode(mid_plus_hard, k_in) == 0)
    seam2 = (cv.dilate(near_hard, k_out) > 0) & (cv.erode(near_hard, k_in) == 0)
    seam_band = (seam1 | seam2).astype(np.float32)

    return {
        "far_paint_mask": far_paint_mask,
        "mid_paint_mask": mid_paint_mask,
        "near_paint_mask": near_paint_mask,
        "mid_matte": mid_matte.astype(np.float32),
        "near_matte": near_matte.astype(np.float32),
        "seam_band": seam_band,
        "thresholds": np.array([t_mid, t_near], dtype=np.float32),
    }


def save_depth_preview(
    src_rgb: np.ndarray,
    depth_01: np.ndarray,
    dmasks: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Save 4-panel landscape depth stratification diagnostic."""
    h, w = src_rgb.shape[:2]
    d_u8 = np.clip(np.rint(depth_01 * 255.0), 0, 255).astype(np.uint8)
    d_col = cv.cvtColor(cv.applyColorMap(d_u8, cv.COLORMAP_INFERNO), cv.COLOR_BGR2RGB)

    # Color-coded strata overlay: Blue=Far, Green=Mid, Orange=Near, Red=Seam
    strata = src_rgb.astype(np.float32) * 0.55
    mid_m = dmasks["mid_matte"] > 0.5
    near_m = dmasks["near_matte"] > 0.5
    far_m = ~mid_m & ~near_m
    strata[far_m] += np.array([40, 100, 220], dtype=np.float32) * 0.45
    strata[mid_m & ~near_m] += np.array([50, 195, 110], dtype=np.float32) * 0.45
    strata[near_m] += np.array([245, 160, 45], dtype=np.float32) * 0.45
    strata[dmasks["seam_band"] > 0.5] = np.array([255, 55, 55], dtype=np.float32)
    strata_u8 = np.clip(np.rint(strata), 0, 255).astype(np.uint8)

    near_cut = np.clip(
        np.rint(src_rgb.astype(np.float32) * dmasks["near_matte"][:, :, None] + 38.0 * (1.0 - dmasks["near_matte"][:, :, None])),
        0,
        255,
    ).astype(np.uint8)

    panels = [
        ("Target", Image.fromarray(src_rgb)),
        ("Depth Anything V2 Small", Image.fromarray(d_col)),
        ("3-Strata (Far/Mid/Near + Seam)", Image.fromarray(strata_u8)),
        ("Near Layer Cutout", Image.fromarray(near_cut)),
    ]
    pad, hdr = 10, 24
    canvas = Image.new("RGB", (4 * w + 5 * pad, h + hdr + 2 * pad), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for i, (lbl, im) in enumerate(panels):
        x = pad + i * (w + pad)
        draw.text((x + 4, pad + 3), lbl, fill=(238, 238, 238))
        canvas.paste(im, (x, pad + hdr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
