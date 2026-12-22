"""Layered irregular-mask painting with BiRefNet-Lite segmentation and seam-band repair."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from canvas_analysis import compute_detail_weight_map, scan_canvas_texture
from dry_flow_pipeline import compute_tangent_flow
from paper import sheet_from_scan
from semantic_layers import (
    build_depth_stratified_masks,
    build_layered_masks,
    estimate_depth_v2,
    save_depth_preview,
    save_mask_preview,
    segment_subject_birefnet,
)
from wet_hybrid_b.brushes_v2 import sample_physical_brush_params
from wet_hybrid_b.metrics import compute_hf_metrics, patch_grad_mag
from wet_hybrid_b.pipeline import run_arch_b_hybrid
from wet_hybrid_b.primitives import composite_hybrid_op_inplace, render_hybrid_op_masks
from wet_hybrid_b.refine import _find_hotspot_rois
from wet_hybrid_b.solver import solve_single_op_antiblur
from wet_wash_d import (
    _extract_contour_polygons,
    _make_soft_sheet,
    _trace_flow_points,
    compute_local_granulation_map,
    compute_soft_edge_gate,
    detect_conservative_border,
)


def _seam_repair_pass(
    canvas: np.ndarray,
    src_rgb: np.ndarray,
    seam_band: np.ndarray,
    *,
    budget: int = 36,
    seed: int = 19,
) -> tuple[np.ndarray, list[dict]]:
    """Apply targeted cross-boundary micro strokes strictly along the irregular seam band."""
    h, w = src_rgb.shape[:2]
    side_scale = max(0.55, min(2.5, min(w, h) / 380.0))
    t_f32 = src_rgb.astype(np.float32)
    rng = np.random.default_rng(seed)

    tex_scan = scan_canvas_texture(src_rgb, extract_tile=True)
    grain_sigma = float(tex_scan["grain_sigma"])
    grain_factor = float(np.clip((grain_sigma - 1.2) / 6.0, 0.0, 1.0))
    sheet = sheet_from_scan(tex_scan, (w, h), seed=seed)
    if sheet is None:
        sheet = _make_soft_sheet((w, h), tone=tex_scan["estimated_profile"]["tone"], seed=seed)

    edge_soft_gate = compute_soft_edge_gate(src_rgb)
    detail_wm = compute_detail_weight_map(src_rgb, grain_sigma=grain_sigma)
    local_gran = compute_local_granulation_map(src_rgb)
    tx, ty, _coh, _en = compute_tangent_flow(src_rgb, smooth_sigma=1.5, tensor_sigma=3.8)
    target_grad_patch = patch_grad_mag(t_f32)

    seam_mask = seam_band > 0.5
    if int(seam_mask.sum()) < 20:
        return canvas, []

    work = canvas.copy()
    seam_ops: list[dict] = []

    for _ in range(budget):
        err_map = np.abs(t_f32 - work).mean(axis=2) * seam_band
        flat = err_map.ravel()
        nz = flat[flat > 2.0]
        if nz.size < 8:
            break
        thr = max(3.0, float(np.percentile(nz, 80)))
        hot = np.flatnonzero(flat >= thr)
        if len(hot) == 0:
            break
        chosen = rng.choice(hot, size=min(10, len(hot)), replace=False)

        best_op = None
        best_score = 1e-2
        best_pack = None
        for idx_px in chosen:
            cy, cx = int(idx_px // w), int(idx_px % w)
            hsteps = int(rng.integers(2, 5))
            slen = float(rng.uniform(1.8, 3.4)) * side_scale
            pts = _trace_flow_points(cx, cy, tx, ty, half_steps=hsteps, step_len=slen, horiz_bias=0.0)
            if len(pts) < 2:
                continue
            wv = float(rng.uniform(1.2, 3.0)) * side_scale
            brist = int(rng.integers(1, 4))
            probe = {
                "kind": "micro_dab",
                "layer": 5,
                "subkind": "seam_repair",
                "points": pts,
                "width": round(wv, 2),
                "bristles": brist,
                "soft_sigma": 0.14,
                "tooth_mode": "dry",
                "tooth_mix": round(0.20 * max(0.25, grain_factor), 3),
                "granulation": round(float(local_gran[cy, cx] * 0.6 * grain_factor), 3),
                "alpha": 255,
                "rgb": [128, 128, 128],
                "blend": "normal",
            }
            box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
            l, t, r, b = box
            if r <= l or b <= t:
                continue
            tg_sub = target_grad_patch[t : b - 1, l : r - 1] if (r - l >= 2 and b - t >= 2) else None
            sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
                work[t:b, l:r],
                t_f32[t:b, l:r],
                u,
                blends=("normal", "multiply", "screen"),
                alpha_grid=(72, 124, 178, 232),
                weight_sub=detail_wm[t:b, l:r] * (0.4 + 1.6 * seam_band[t:b, l:r]),
                target_grad_sub=tg_sub,
                lambda_hf=0.40,
            )
            if sc > best_score:
                best_score = sc
                best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                best_pack = (box, u)

        if best_op is not None and best_pack is not None:
            composite_hybrid_op_inplace(work, best_pack[0], best_pack[1], None, best_op)
            seam_ops.append(best_op)

    return work, seam_ops


def run_layered_hybrid(
    src_path: Path,
    out_dir: Path,
    *,
    total_ops: int = 465,
    seam_ops_budget: int = 36,
    seed: int = 7,
) -> dict:
    """Run irregular BiRefNet subject/background layered painting + seam-band repair."""
    t0 = perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    full_im = Image.open(src_path).convert("RGB")
    full_rgb = np.asarray(full_im, dtype=np.uint8)
    h_full, w_full = full_rgb.shape[:2]

    border_crop, border_rgb = detect_conservative_border(full_rgb)
    bl, bt, br, bb = border_crop
    if any(v > 0 for v in border_crop):
        src_rgb = full_rgb[bt : h_full - bb, bl : w_full - br].copy()
    else:
        src_rgb = full_rgb
    h, w = src_rgb.shape[:2]

    # 1. Semantic subject/background segmentation on interior painting
    alpha_f32, seg_stats = segment_subject_birefnet(src_rgb)
    masks = build_layered_masks(alpha_f32, bg_dilate_px=5, fg_feather_sigma=0.85, seam_outer_px=4, seam_inner_px=3)
    save_mask_preview(src_rgb, alpha_f32, masks, out_dir / "mask_preview.png")

    fg_frac = float(seg_stats["fg_area_frac"])
    paint_pool = max(120, total_ops - seam_ops_budget)
    # Give subject a saliency boost (~1.25x area share) so face/details get richer ops
    fg_share = float(np.clip(fg_frac, 0.35, 0.65))
    fg_budget = max(80, int(round(paint_pool * fg_share)))
    bg_budget = max(60, paint_pool - fg_budget)

    # 2. Background Layer: inpaint deep foreground interior so background washes never bleed subject colors
    fg_deep = (masks["bg_paint_mask"] < 0.5).astype(np.uint8) * 255
    bg_target_rgb = cv.inpaint(src_rgb, fg_deep, inpaintRadius=7, flags=cv.INPAINT_TELEA)
    bg_src_path = out_dir / "_bg_target_inpainted.png"
    Image.fromarray(bg_target_rgb).save(bg_src_path)
    bg_rep = run_arch_b_hybrid(
        bg_src_path,
        out_dir / "layer_bg",
        target_max_ops=bg_budget,
        paint_mask=masks["bg_paint_mask"],
        seed=seed,
    )
    bg_im = Image.open(out_dir / "layer_bg" / "final_preview.png").convert("RGB")
    bg_np = np.asarray(bg_im, dtype=np.float32)

    # 3. Foreground Layer: crop tightly to subject bbox and paint with focused budget
    ys, xs = np.nonzero(masks["fg_matte"] > 0.04)
    pad = 6
    fx0 = max(0, int(xs.min()) - pad)
    fy0 = max(0, int(ys.min()) - pad)
    fx1 = min(w, int(xs.max()) + pad + 1)
    fy1 = min(h, int(ys.max()) + pad + 1)
    fg_crop_rgb = src_rgb[fy0:fy1, fx0:fx1].copy()
    fg_src_path = out_dir / "_fg_target_crop.png"
    Image.fromarray(fg_crop_rgb).save(fg_src_path)
    fg_mask_crop = masks["fg_matte"][fy0:fy1, fx0:fx1]
    fg_rep = run_arch_b_hybrid(
        fg_src_path,
        out_dir / "layer_fg",
        target_max_ops=fg_budget,
        paint_mask=fg_mask_crop,
        seed=seed + 101,
    )
    fg_crop_pred = np.asarray(
        Image.open(out_dir / "layer_fg" / "final_preview.png").convert("RGB"), dtype=np.float32
    )

    # 4. Soft-feathered irregular mask compositing
    fg_full_np = bg_np.copy()
    fg_full_np[fy0:fy1, fx0:fx1] = fg_crop_pred
    m3 = masks["fg_matte"][:, :, None]
    comp_before = bg_np * (1.0 - m3) + fg_full_np * m3

    t_f32 = src_rgb.astype(np.float32)
    seam_bool = masks["seam_band"] > 0.5
    before_in_mae = float(np.abs(t_f32 - comp_before).mean())
    before_seam_mae = float(np.abs(t_f32[seam_bool] - comp_before[seam_bool]).mean()) if seam_bool.any() else 0.0

    # 5. Seam-Band Repair Pass
    comp_after, seam_ops = _seam_repair_pass(comp_before, src_rgb, masks["seam_band"], budget=seam_ops_budget, seed=seed + 202)
    after_in_mae = float(np.abs(t_f32 - comp_after).mean())
    after_seam_mae = float(np.abs(t_f32[seam_bool] - comp_after[seam_bool]).mean()) if seam_bool.any() else 0.0

    # Re-attach conservative border matte
    inner_u8 = np.clip(np.rint(comp_after), 0, 255).astype(np.uint8)
    inner_im = Image.fromarray(inner_u8)
    if any(v > 0 for v in border_crop):
        full_out = Image.new("RGB", (w_full, h_full), tuple(int(c) for c in border_rgb))
        full_out.paste(inner_im, (bl, bt))
    else:
        full_out = inner_im

    full_np = np.asarray(full_out, dtype=np.float32)
    full_diff = full_rgb.astype(np.float32) - full_np
    full_mae = float(np.abs(full_diff).mean())
    full_rmse = float(np.sqrt((full_diff * full_diff).mean()))
    hf_in = compute_hf_metrics(src_rgb, inner_u8)

    # Compute subject-only MAE and background-only MAE for diagnostics
    fg_bool = masks["fg_hard"] > 0.5
    fg_mae = float(np.abs(t_f32[fg_bool] - comp_after[fg_bool]).mean()) if fg_bool.any() else 0.0
    bg_mae = float(np.abs(t_f32[~fg_bool] - comp_after[~fg_bool]).mean()) if (~fg_bool).any() else 0.0

    Image.fromarray(np.clip(np.rint(comp_before), 0, 255).astype(np.uint8)).save(out_dir / "composited_before_seam.png")
    full_out.save(out_dir / "final_preview.png")
    (out_dir / "seam_ops.json").write_text(json.dumps(seam_ops, indent=2), encoding="utf-8")

    total_used_ops = int(bg_rep["final_ops"]) + int(fg_rep["final_ops"]) + len(seam_ops)
    report = {
        "source": str(src_path),
        "arch": "B_hybrid_layered_birefnet_seam",
        "size": [w_full, h_full],
        "border_crop": [int(bl), int(bt), int(br), int(bb)],
        "segmentation": seg_stats,
        "budgets": {"bg": bg_budget, "fg": fg_budget, "seam": seam_ops_budget},
        "ops_used": {
            "bg": int(bg_rep["final_ops"]),
            "fg": int(fg_rep["final_ops"]),
            "seam": len(seam_ops),
            "total": total_used_ops,
        },
        "before_seam_in_mae": round(before_in_mae, 3),
        "after_seam_in_mae": round(after_in_mae, 3),
        "before_seam_band_mae": round(before_seam_mae, 3),
        "after_seam_band_mae": round(after_seam_mae, 3),
        "fg_mae": round(fg_mae, 3),
        "bg_mae": round(bg_mae, 3),
        "final_mae": round(full_mae, 3),
        "final_rmse": round(full_rmse, 3),
        "hf_metrics_interior": hf_in,
        "seconds": round(perf_counter() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _layered_refine_pass(
    canvas: np.ndarray,
    src_rgb: np.ndarray,
    *,
    budget: int = 120,
    n_rois: int = 4,
    use_physical_brush_v25: bool = True,
    seed: int = 313,
) -> tuple[np.ndarray, list[dict], list[tuple[int, int, int, int]]]:
    """Post-composite Pass 2 refinement: auto-discovered hotspot ROIs + chiaroscuro accents."""
    h, w = src_rgb.shape[:2]
    side_scale = max(0.55, min(2.5, min(w, h) / 380.0))
    t_f32 = src_rgb.astype(np.float32)
    rng = np.random.default_rng(seed)

    tex_scan = scan_canvas_texture(src_rgb, extract_tile=True)
    grain_sigma = float(tex_scan["grain_sigma"])
    grain_factor = float(np.clip((grain_sigma - 1.2) / 6.0, 0.0, 1.0))
    sheet = sheet_from_scan(tex_scan, (w, h), seed=seed)
    if sheet is None:
        sheet = _make_soft_sheet((w, h), tone=tex_scan["estimated_profile"]["tone"], seed=seed)

    edge_soft_gate = compute_soft_edge_gate(src_rgb)
    detail_wm = compute_detail_weight_map(src_rgb, grain_sigma=grain_sigma)
    wm_norm = detail_wm / max(1e-3, float(detail_wm.mean()))
    local_gran = compute_local_granulation_map(src_rgb)
    tx, ty, _coh, _en = compute_tangent_flow(src_rgb, smooth_sigma=1.5, tensor_sigma=3.8)
    target_grad_patch = patch_grad_mag(t_f32)

    def _slice_g(box):
        l, t, r, b = box
        return target_grad_patch[t : b - 1, l : r - 1] if (r - l >= 2 and b - t >= 2) else None

    work = canvas.copy()
    ref_ops: list[dict] = []

    # 1. Hotspot ROI zoom-in refinement (70% of budget)
    roi_budget = int(round(budget * 0.70))
    dark_budget = int(round(budget * 0.17))
    bright_budget = max(8, budget - roi_budget - dark_budget)

    err_init = np.abs(t_f32 - work).mean(axis=2) * (0.45 + 1.15 * np.clip(wm_norm, 0.0, 2.5))
    rois = _find_hotspot_rois(
        err_init,
        n_rois=n_rois,
        roi_half_w=int(round(46 * side_scale)),
        roi_half_h=int(round(36 * side_scale)),
        min_dist=58.0 * side_scale,
    )
    if rois and roi_budget > 0:
        per_roi = max(8, roi_budget // len(rois))
        n_fine = int(round(per_roi * 0.42))
        n_micro = per_roi - n_fine

        for rl, rt, rr, rb in rois:
            for _ in range(n_fine):
                res_rgb = t_f32 - work
                polys = _extract_contour_polygons(
                    res_rgb,
                    scale=1.15 * side_scale,
                    percentiles=(80, 90),
                    roi=(rl, rt, rr, rb),
                    max_polys=8,
                    min_area=1.8,
                )
                best_op = None
                best_sc = 1e-2
                best_pack = None
                for pts in polys[:5]:
                    for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                        spts = [[p[0] + dx, p[1] + dy] for p in pts] if (dx or dy) else pts
                        probe = {
                            "kind": "fine_shape",
                            "layer": 6,
                            "subkind": "layered_refine_roi",
                            "points": spts,
                            "sigma_tight": 0.30,
                            "sigma_wide": 0.30,
                            "tooth_mix": round(0.06 * grain_factor, 3),
                            "granulation": 0.0,
                            "alpha": 255,
                            "rgb": [128, 128, 128],
                            "blend": "normal",
                        }
                        box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
                        l, t, r, b = box
                        if r <= l or b <= t:
                            continue
                        sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
                            work[t:b, l:r],
                            t_f32[t:b, l:r],
                            u,
                            blends=("normal", "multiply", "screen"),
                            alpha_grid=(96, 152, 208, 250),
                            weight_sub=detail_wm[t:b, l:r],
                            target_grad_sub=_slice_g(box),
                            lambda_hf=0.35,
                        )
                        if sc > best_sc:
                            best_sc = sc
                            best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                            best_pack = (box, u)
                        if dx == 0 and dy == 0 and sc < 1e-2:
                            break
                if best_op is not None and best_pack is not None:
                    composite_hybrid_op_inplace(work, best_pack[0], best_pack[1], None, best_op)
                    ref_ops.append(best_op)

            for _ in range(n_micro):
                err_sub = np.abs(t_f32[rt:rb, rl:rr] - work[rt:rb, rl:rr]).mean(axis=2) * (
                    0.5 + 1.0 * np.clip(wm_norm[rt:rb, rl:rr], 0.0, 2.2)
                )
                flat = err_sub.ravel()
                p85 = float(np.percentile(flat, 85))
                hot = np.flatnonzero(flat >= max(1.5, p85))
                if len(hot) == 0:
                    break
                rw = rr - rl
                chosen = rng.choice(hot, size=min(8, len(hot)), replace=False)
                best_op = None
                best_sc = 1e-2
                best_pack = None
                for idx_px in chosen:
                    cy = rt + int(idx_px // rw)
                    cx = rl + int(idx_px % rw)
                    hsteps = int(rng.integers(2, 4))
                    slen = float(rng.uniform(1.4, 2.8)) * side_scale
                    pts = _trace_flow_points(cx, cy, tx, ty, half_steps=hsteps, step_len=slen, horiz_bias=0.0)
                    if len(pts) < 2:
                        continue
                    wv = float(rng.uniform(1.1, 2.6)) * side_scale
                    brist = int(rng.integers(2, 5))
                    sg_m = float(edge_soft_gate[cy, cx])
                    dw_m = float(wm_norm[cy, cx])
                    if use_physical_brush_v25:
                        phys = sample_physical_brush_params(sg_m, dw_m, grain_factor, rng, role="micro_dab")
                        probe = {
                            "kind": "micro_dab",
                            "layer": 6,
                            "subkind": "layered_refine_micro",
                            "points": pts,
                            "width": round(wv, 2),
                            "bristles": brist,
                            "wetness": phys["water_load"],
                            **phys,
                            "alpha": 255,
                            "rgb": [128, 128, 128],
                            "blend": "normal",
                        }
                    else:
                        probe = {
                            "kind": "micro_dab",
                            "layer": 6,
                            "subkind": "layered_refine_micro",
                            "points": pts,
                            "width": round(wv, 2),
                            "bristles": brist,
                            "wetness": round(float(np.clip(0.18 + 0.40 * sg_m, 0.14, 0.60)), 2),
                            "depletion": round(float(0.55 * max(0.30, grain_factor)), 2),
                            "edge_darkening": round(0.22 * sg_m, 2),
                            "alpha": 255,
                            "rgb": [128, 128, 128],
                            "blend": "normal",
                        }
                    box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
                    l, t, r, b = box
                    if r <= l or b <= t:
                        continue
                    sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
                        work[t:b, l:r],
                        t_f32[t:b, l:r],
                        u,
                        blends=("normal", "multiply", "screen", "km_glaze"),
                        alpha_grid=(56, 108, 168, 224),
                        weight_sub=detail_wm[t:b, l:r],
                        target_grad_sub=_slice_g(box),
                        lambda_hf=0.45,
                    )
                    if sc > best_sc:
                        best_sc = sc
                        best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                        best_pack = (box, u)
                if best_op is not None and best_pack is not None:
                    composite_hybrid_op_inplace(work, best_pack[0], best_pack[1], None, best_op)
                    ref_ops.append(best_op)

    # 2. Chiaroscuro accents (darkest structural valleys + brightest gouache highlights)
    for polarity, p_budget in (("dark", dark_budget), ("bright", bright_budget)):
        for _ in range(p_budget):
            res_lum = (t_f32 - work).mean(axis=2)
            err_pol = np.maximum(0.0, -res_lum if polarity == "dark" else res_lum) * (
                0.5 + 0.9 * np.clip(wm_norm, 0.0, 2.0)
            )
            flat = err_pol.ravel()
            p975 = float(np.percentile(flat, 97.5))
            hot = np.flatnonzero(flat >= max(4.0, p975))
            if len(hot) == 0:
                break
            chosen = rng.choice(hot, size=min(8, len(hot)), replace=False)
            best_op = None
            best_sc = 1e-2
            best_pack = None
            for idx_px in chosen:
                cy, cx = int(idx_px // w), int(idx_px % w)
                pts = _trace_flow_points(
                    cx, cy, tx, ty, half_steps=int(rng.integers(2, 4)), step_len=float(rng.uniform(1.4, 2.6)) * side_scale, horiz_bias=0.0
                )
                if len(pts) < 2:
                    continue
                wv = float(rng.uniform(1.1, 2.4)) * side_scale
                if use_physical_brush_v25:
                    phys = {
                        "pressure": [0.95, 1.00, 0.25],
                        "water_load": 0.16 if polarity == "dark" else 0.10,
                        "concentration": 0.90 if polarity == "dark" else 0.94,
                        "depletion": round(float(0.32 * max(0.25, grain_factor)), 2),
                        "edge_darkening": 0.08,
                    }
                    probe = {
                        "kind": "micro_dab",
                        "layer": 6,
                        "subkind": f"chiaroscuro_{polarity}",
                        "points": pts,
                        "width": round(wv, 2),
                        "bristles": 2,
                        "wetness": phys["water_load"],
                        **phys,
                        "alpha": 255,
                        "rgb": [128, 128, 128],
                        "blend": "normal",
                    }
                else:
                    probe = {
                        "kind": "micro_dab",
                        "layer": 6,
                        "subkind": f"chiaroscuro_{polarity}",
                        "points": pts,
                        "width": round(wv, 2),
                        "bristles": 2,
                        "wetness": 0.18,
                        "depletion": round(float(0.45 * max(0.25, grain_factor)), 2),
                        "edge_darkening": 0.10,
                        "alpha": 255,
                        "rgb": [128, 128, 128],
                        "blend": "normal",
                    }
                box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
                l, t, r, b = box
                if r <= l or b <= t:
                    continue
                blends_c = ("multiply", "normal") if polarity == "dark" else ("screen", "normal")
                sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
                    work[t:b, l:r],
                    t_f32[t:b, l:r],
                    u,
                    blends=blends_c,
                    alpha_grid=(72, 128, 188, 240),
                    weight_sub=detail_wm[t:b, l:r],
                    target_grad_sub=_slice_g(box),
                    lambda_hf=0.40,
                )
                if sc > best_sc:
                    best_sc = sc
                    best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                    best_pack = (box, u)
            if best_op is not None and best_pack is not None:
                composite_hybrid_op_inplace(work, best_pack[0], best_pack[1], None, best_op)
                ref_ops.append(best_op)

    return work, ref_ops, rois


def run_depth_layered_hybrid(
    src_path: Path,
    out_dir: Path,
    *,
    total_ops: int = 520,
    seam_ops_budget: int = 42,
    use_physical_brush_v25: bool = True,
    rich_granulation: bool = False,
    tex_refit_weight: float = 1.5,
    refine_pass: bool = True,
    refine_ops_budget: int = 120,
    seed: int = 7,
) -> dict:
    """Run 3-layer Depth Anything V2 landscape stratification (Far -> Mid -> Near) + Seam Pass."""
    t0 = perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    full_im = Image.open(src_path).convert("RGB")
    full_rgb = np.asarray(full_im, dtype=np.uint8)
    h_full, w_full = full_rgb.shape[:2]

    border_crop, border_rgb = detect_conservative_border(full_rgb)
    bl, bt, br, bb = border_crop
    if any(v > 0 for v in border_crop):
        src_rgb = full_rgb[bt : h_full - bb, bl : w_full - br].copy()
    else:
        src_rgb = full_rgb
    h, w = src_rgb.shape[:2]

    depth_01, depth_stats = estimate_depth_v2(src_rgb)
    dmasks = build_depth_stratified_masks(depth_01, feather_sigma=2.0, bg_dilate_px=5)
    save_depth_preview(src_rgb, depth_01, dmasks, out_dir / "depth_preview.png")

    paint_pool = max(180, total_ops - seam_ops_budget)
    # Allocate budget weighted toward detail-rich Mid & Near strata
    far_b = max(70, int(round(paint_pool * 0.24)))
    mid_b = max(100, int(round(paint_pool * 0.36)))
    near_b = max(100, paint_pool - far_b - mid_b)

    # Layer 1 (Far Sky/Distant): inpaint hidden deep Mid+Near interior so sky washes stay clean
    far_hide = (dmasks["far_paint_mask"] < 0.5).astype(np.uint8) * 255
    far_target = cv.inpaint(src_rgb, far_hide, inpaintRadius=7, flags=cv.INPAINT_TELEA)
    far_src = out_dir / "_far_target.png"
    Image.fromarray(far_target).save(far_src)
    far_rep = run_arch_b_hybrid(
        far_src,
        out_dir / "layer_far",
        target_max_ops=far_b,
        paint_mask=dmasks["far_paint_mask"],
        regrow_rounds=0,
        use_physical_brush_v25=use_physical_brush_v25,
        rich_granulation=rich_granulation,
        tex_refit_weight=tex_refit_weight,
        seed=seed,
    )
    far_np = np.asarray(Image.open(out_dir / "layer_far" / "final_preview.png").convert("RGB"), dtype=np.float32)

    # Layer 2 (Mid Mountains/Lake): paint on tight bbox of mid_paint_mask
    mid_src = out_dir / "_mid_target.png"
    Image.fromarray(src_rgb).save(mid_src)
    mid_rep = run_arch_b_hybrid(
        mid_src,
        out_dir / "layer_mid",
        target_max_ops=mid_b,
        paint_mask=dmasks["mid_paint_mask"],
        regrow_rounds=0,
        use_physical_brush_v25=use_physical_brush_v25,
        rich_granulation=rich_granulation,
        tex_refit_weight=tex_refit_weight,
        seed=seed + 53,
    )
    mid_np = np.asarray(Image.open(out_dir / "layer_mid" / "final_preview.png").convert("RGB"), dtype=np.float32)

    # Layer 3 (Near Shore/Figures): tight crop + focused high-density budget + regrow!
    ys, xs = np.nonzero(dmasks["near_paint_mask"] > 0.1)
    pad = 6
    nx0 = max(0, int(xs.min()) - pad)
    ny0 = max(0, int(ys.min()) - pad)
    nx1 = min(w, int(xs.max()) + pad + 1)
    ny1 = min(h, int(ys.max()) + pad + 1)
    near_crop_rgb = src_rgb[ny0:ny1, nx0:nx1].copy()
    near_src = out_dir / "_near_target_crop.png"
    Image.fromarray(near_crop_rgb).save(near_src)
    near_rep = run_arch_b_hybrid(
        near_src,
        out_dir / "layer_near",
        target_max_ops=near_b,
        paint_mask=dmasks["near_paint_mask"][ny0:ny1, nx0:nx1],
        regrow_rounds=1,
        use_physical_brush_v25=use_physical_brush_v25,
        rich_granulation=rich_granulation,
        tex_refit_weight=tex_refit_weight,
        seed=seed + 109,
    )
    near_crop_pred = np.asarray(Image.open(out_dir / "layer_near" / "final_preview.png").convert("RGB"), dtype=np.float32)

    # Composite Far -> Mid -> Near with soft depth mattes
    m_mid = dmasks["mid_matte"][:, :, None]
    comp = far_np * (1.0 - m_mid) + mid_np * m_mid
    near_full = comp.copy()
    near_full[ny0:ny1, nx0:nx1] = near_crop_pred
    m_near = dmasks["near_matte"][:, :, None]
    comp_before = comp * (1.0 - m_near) + near_full * m_near

    t_f32 = src_rgb.astype(np.float32)
    seam_bool = dmasks["seam_band"] > 0.5
    before_in_mae = float(np.abs(t_f32 - comp_before).mean())
    before_seam_mae = float(np.abs(t_f32[seam_bool] - comp_before[seam_bool]).mean()) if seam_bool.any() else 0.0

    comp_after, seam_ops = _seam_repair_pass(
        comp_before, src_rgb, dmasks["seam_band"], budget=seam_ops_budget, seed=seed + 211
    )
    after_in_mae = float(np.abs(t_f32 - comp_after).mean())
    after_seam_mae = float(np.abs(t_f32[seam_bool] - comp_after[seam_bool]).mean()) if seam_bool.any() else 0.0

    ref_ops: list[dict] = []
    ref_rois: list[tuple[int, int, int, int]] = []
    if refine_pass and refine_ops_budget > 0:
        comp_after, ref_ops, ref_rois = _layered_refine_pass(
            comp_after,
            src_rgb,
            budget=refine_ops_budget,
            use_physical_brush_v25=use_physical_brush_v25,
            seed=seed + 313,
        )
        after_in_mae = float(np.abs(t_f32 - comp_after).mean())

    inner_u8 = np.clip(np.rint(comp_after), 0, 255).astype(np.uint8)
    inner_im = Image.fromarray(inner_u8)
    if any(v > 0 for v in border_crop):
        full_out = Image.new("RGB", (w_full, h_full), tuple(int(c) for c in border_rgb))
        full_out.paste(inner_im, (bl, bt))
    else:
        full_out = inner_im

    full_np = np.asarray(full_out, dtype=np.float32)
    full_diff = full_rgb.astype(np.float32) - full_np
    full_mae = float(np.abs(full_diff).mean())
    full_rmse = float(np.sqrt((full_diff * full_diff).mean()))
    hf_in = compute_hf_metrics(src_rgb, inner_u8)
    from wet_wash_d import compute_zone_maes
    zones_mae = compute_zone_maes(full_rgb, full_np)

    full_out.save(out_dir / "final_preview.png")
    (out_dir / "seam_ops.json").write_text(json.dumps(seam_ops, indent=2), encoding="utf-8")
    if ref_ops:
        (out_dir / "refine_ops.json").write_text(json.dumps(ref_ops, indent=2), encoding="utf-8")

    total_used = (
        int(far_rep["final_ops"])
        + int(mid_rep["final_ops"])
        + int(near_rep["final_ops"])
        + len(seam_ops)
        + len(ref_ops)
    )
    report = {
        "source": str(src_path),
        "arch": "B_hybrid_depth3_layered",
        "use_physical_brush_v25": bool(use_physical_brush_v25),
        "refine_pass": bool(refine_pass),
        "refine_rois": [list(r) for r in ref_rois],
        "size": [w_full, h_full],
        "border_crop": [int(bl), int(bt), int(br), int(bb)],
        "depth": depth_stats,
        "depth_thresholds": [round(float(v), 3) for v in dmasks["thresholds"].tolist()],
        "ops_used": {
            "far": int(far_rep["final_ops"]),
            "mid": int(mid_rep["final_ops"]),
            "near": int(near_rep["final_ops"]),
            "seam": len(seam_ops),
            "refine": len(ref_ops),
            "total": total_used,
        },
        "before_seam_in_mae": round(before_in_mae, 3),
        "after_seam_in_mae": round(after_in_mae, 3),
        "before_seam_band_mae": round(before_seam_mae, 3),
        "after_seam_band_mae": round(after_seam_mae, 3),
        "final_mae": round(full_mae, 3),
        "final_rmse": round(full_rmse, 3),
        "zones": zones_mae,
        "hf_metrics_interior": hf_in,
        "seconds": round(perf_counter() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
