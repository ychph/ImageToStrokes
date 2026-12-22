"""Arch B-Hybrid 5-layer mixed-media watercolor pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from PIL import Image

from canvas_analysis import compute_detail_weight_map, scan_canvas_texture
from dry_flow_pipeline import compute_tangent_flow
from paper import sheet_from_scan
from wet_hybrid_b.brushes_v2 import sample_physical_brush_params
from wet_hybrid_b.metrics import compute_hf_metrics, full_grad_mag, patch_grad_mag
from wet_hybrid_b.primitives import (
    composite_hybrid_op_inplace,
    render_hybrid_op_masks,
    render_wash_mesh_with_paper,
    replay_wet_hybrid,
)
from wet_hybrid_b.refit import (
    compact_hybrid_ops_by_gain,
    prune_low_value_ops,
    refit_wet_hybrid_ops,
)
from wet_hybrid_b.solver import (
    build_broad_scumble_strokes,
    build_hatch_cluster_candidates,
    extract_bezier_line_candidates,
    solve_dual_hatch_antiblur,
    solve_single_op_antiblur,
    solve_two_tone_granulation,
)
from wet_wash_d import (
    _allocate_grid_quotas,
    _extract_contour_polygons,
    _make_soft_sheet,
    _trace_flow_points,
    build_wash_mesh,
    compute_local_granulation_map,
    compute_soft_edge_gate,
    compute_zone_maes,
    detect_conservative_border,
)


def _slice_grad(grad_full: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    l, t, r, b = box
    if r - l < 2 or b - t < 2:
        return None
    return grad_full[t : b - 1, l : r - 1]


def _compute_adaptive_config(
    src_rgb: np.ndarray,
    target_grad_hw: np.ndarray,
    edge_soft_gate: np.ndarray,
    grain_sigma: float,
    total_paint_ops: int,
) -> dict:
    """Derive layer budgets and granulation strength purely from input image statistics."""
    tg = cv.cvtColor(src_rgb, cv.COLOR_RGB2GRAY).astype(np.float32)
    dark_v = np.maximum(0.0, cv.GaussianBlur(tg, (0, 0), 2.4) - tg)
    bright_r = np.maximum(0.0, tg - cv.GaussianBlur(tg, (0, 0), 2.8))

    grain_factor = float(np.clip((grain_sigma - 1.2) / 6.0, 0.0, 1.0))
    hf_level = float(np.clip(float(target_grad_hw.mean()) / 12.0, 0.30, 1.45))
    smooth_frac = float(np.clip(float(edge_soft_gate.mean()), 0.15, 0.85))
    dark_ridge_frac = float((dark_v > max(6.0, float(dark_v.mean()) + 1.8 * float(dark_v.std()))).mean())
    bright_ridge_frac = float((bright_r > max(6.0, float(bright_r.mean()) + 1.8 * float(bright_r.std()))).mean())

    # Relative unnormalized weights across the 6 painting layers
    w_gran = 0.11 + 0.08 * smooth_frac
    w_hatch = 0.16 + 0.12 * hf_level
    w_sable = float(np.clip(0.05 + 1.2 * dark_ridge_frac, 0.05, 0.13))
    w_scratch = float(np.clip(0.03 + 1.0 * bright_ridge_frac, 0.03, 0.09))
    w_fine = 0.18 + 0.08 * (1.0 - smooth_frac)
    w_micro = 0.18 + 0.09 * hf_level

    w_sum = w_gran + w_hatch + w_sable + w_scratch + w_fine + w_micro
    gran_b = max(24, int(round(total_paint_ops * w_gran / w_sum)))
    hatch_b = max(36, int(round(total_paint_ops * w_hatch / w_sum)))
    sable_b = max(16, int(round(total_paint_ops * w_sable / w_sum)))
    scratch_b = max(10, int(round(total_paint_ops * w_scratch / w_sum)))
    fine_b = max(40, int(round(total_paint_ops * w_fine / w_sum)))
    micro_b = max(36, total_paint_ops - gran_b - hatch_b - sable_b - scratch_b - fine_b)

    return {
        "grain_sigma": round(float(grain_sigma), 3),
        "grain_factor": round(grain_factor, 3),
        "hf_level": round(hf_level, 3),
        "smooth_frac": round(smooth_frac, 3),
        "budgets": {
            "gran": gran_b,
            "hatch": hatch_b,
            "sable": sable_b,
            "scratch": scratch_b,
            "fine": fine_b,
            "micro": micro_b,
        },
    }


def run_arch_b_hybrid(
    src_path: Path,
    out_dir: Path,
    *,
    gran_budget: int | None = None,
    hatch_budget: int | None = None,
    sable_budget: int | None = None,
    scratch_budget: int | None = None,
    fine_budget: int | None = None,
    micro_budget: int | None = None,
    target_max_ops: int = 465,
    refit_steps: int = 45,
    hf_refit_weight: float = 0.08,
    tex_refit_weight: float = 1.5,
    regrow_rounds: int = 1,
    regrow_frac: float = 0.14,
    use_grad_wash: bool = True,
    use_edge_pooling: bool = True,
    use_broad_scumble: bool = False,
    use_hatch_cluster: bool = True,
    use_bezier_lines: bool = True,
    use_physical_brush_v25: bool = True,
    use_ribbon_lines: bool = False,
    rich_granulation: bool = False,
    paint_mask: np.ndarray | None = None,
    seed: int = 7,
) -> dict:
    """Run Arch B-Hybrid: wash_mesh + two_tone_granulation + hatch_cluster + bezier lines + fine + micro + HF refit."""
    t0 = perf_counter()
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
    side = min(w, h)
    side_scale = max(0.55, min(2.5, side / 380.0))
    t_f32 = src_rgb.astype(np.float32)
    rng = np.random.default_rng(seed)

    tex_scan = scan_canvas_texture(src_rgb, extract_tile=True)
    grain_sigma = float(tex_scan["grain_sigma"])
    sheet = sheet_from_scan(tex_scan, (w, h), seed=seed)
    if sheet is None:
        sheet = _make_soft_sheet((w, h), tone=tex_scan["estimated_profile"]["tone"], seed=seed)

    edge_soft_gate = compute_soft_edge_gate(src_rgb)
    detail_wm = compute_detail_weight_map(src_rgb, grain_sigma=grain_sigma)
    pm_f32: np.ndarray | None = None
    if paint_mask is not None:
        pm_f32 = np.clip(paint_mask.astype(np.float32), 0.0, 1.0)
        if pm_f32.shape != (h, w):
            pm_f32 = cv.resize(pm_f32, (w, h), interpolation=cv.INTER_LINEAR)
        # Focus detail weights strictly inside the irregular layer mask
        detail_wm = (detail_wm * (0.02 + 0.98 * pm_f32)).astype(np.float32)
    local_gran_map = compute_local_granulation_map(src_rgb)
    tx, ty, _coherence, _edge_norm = compute_tangent_flow(src_rgb, smooth_sigma=1.6, tensor_sigma=4.0)

    target_grad_patch = patch_grad_mag(t_f32)
    target_grad_hw = full_grad_mag(t_f32)

    adaptive_cfg = _compute_adaptive_config(
        src_rgb, target_grad_hw, edge_soft_gate, grain_sigma, max(120, target_max_ops - 1)
    )
    grain_factor = float(adaptive_cfg["grain_factor"])
    ab = adaptive_cfg["budgets"]
    gran_budget = ab["gran"] if gran_budget is None else gran_budget
    hatch_budget = ab["hatch"] if hatch_budget is None else hatch_budget
    sable_budget = ab["sable"] if sable_budget is None else sable_budget
    scratch_budget = ab["scratch"] if scratch_budget is None else scratch_budget
    fine_budget = ab["fine"] if fine_budget is None else fine_budget
    micro_budget = ab["micro"] if micro_budget is None else micro_budget

    wm_norm = detail_wm / max(1e-3, float(detail_wm.mean()))
    wm_soft = (0.70 + 0.55 * np.clip(wm_norm, 0.0, 2.2)).astype(np.float32)

    def _gran_from_box(x0: int, y0: int, x1: int, y1: int, scale_fac: float = 1.0) -> float:
        gx0 = int(np.clip(x0, 0, w - 1))
        gy0 = int(np.clip(y0, 0, h - 1))
        gx1 = int(np.clip(x1, gx0 + 1, w))
        gy1 = int(np.clip(y1, gy0 + 1, h))
        return round(float(np.clip(local_gran_map[gy0:gy1, gx0:gx1].mean() * scale_fac, 0.0, 0.72)), 3)

    def _gran_from_pts(pts_seq, scale_fac: float = 1.0) -> float:
        arr = np.asarray(pts_seq, dtype=np.float32)
        return _gran_from_box(
            int(np.floor(arr[:, 0].min())),
            int(np.floor(arr[:, 1].min())),
            int(np.ceil(arr[:, 0].max())) + 1,
            int(np.ceil(arr[:, 1].max())) + 1,
            scale_fac=scale_fac,
        )

    # --- Layer 1: Seamless wet-on-wet wash_mesh with subtle physical paper relief (1 op) ---
    _raw_base_im, mesh_op = build_wash_mesh(src_rgb, grid_w=22, grid_h=14)
    relief_coeff = 0.78 if rich_granulation else 0.45
    paper_relief = round(relief_coeff * grain_factor, 3)
    if paper_relief > 0.01:
        mesh_op = {**mesh_op, "paper_relief": paper_relief}
    base_im = render_wash_mesh_with_paper((w, h), mesh_op, sheet=sheet)
    ops: list[dict] = [mesh_op]
    canvas = np.asarray(base_im, dtype=np.float32)
    base_mae = float(np.abs(t_f32 - canvas).mean())

    # --- Layer 2A: Two-Tone Granulation Washes + Mid-Scale Bridge ---
    gran_scales = [
        max(14.0, side * 0.075),
        max(9.0, side * 0.042),
        max(5.5, side * 0.022),
        max(3.2, side * 0.010),
    ]
    gran_added = 0
    for step_i in range(gran_budget):
        scale = gran_scales[min(len(gran_scales) - 1, (step_i * len(gran_scales)) // max(1, gran_budget))]
        err = t_f32 - canvas
        if pm_f32 is not None:
            err = err * pm_f32[:, :, None]
        polys = _extract_contour_polygons(err, scale=scale, percentiles=(80, 90), max_polys=16, min_area=6.0)
        if not polys:
            continue
        best_op = None
        best_score = 1e-2
        best_pack = None
        for pts in polys:
            s_t = 0.52 if scale <= 6.0 * side_scale else (0.65 if scale <= 12.0 * side_scale else 0.95)
            s_w = min(6.0 * side_scale, max(1.6, scale * 0.22))
            g_loc = _gran_from_pts(pts, grain_factor)
            arr_p = np.asarray(pts, dtype=np.int32)
            px0 = int(np.clip(arr_p[:, 0].min(), 0, w - 1))
            py0 = int(np.clip(arr_p[:, 1].min(), 0, h - 1))
            px1 = int(np.clip(arr_p[:, 0].max() + 1, px0 + 1, w))
            py1 = int(np.clip(arr_p[:, 1].max() + 1, py0 + 1, h))
            sg_loc = float(edge_soft_gate[py0:py1, px0:px1].mean())
            edge_pool = (
                round(float(np.clip(0.32 * (1.0 - 0.65 * sg_loc), 0.08, 0.34)), 3)
                if use_edge_pooling
                else 0.0
            )
            probe = {
                "kind": "two_tone_granulation",
                "layer": 2,
                "points": pts,
                "sigma_tight": round(s_t, 2),
                "sigma_wide": round(s_w, 2),
                "edge_pooling": edge_pool,
                "tooth_mix": round((0.36 if rich_granulation else 0.18) * grain_factor, 3),
                "granulation": min(0.85, round(g_loc * (1.28 if rich_granulation else 1.0), 3)),
                "gran_contrast": round((1.05 if rich_granulation else 0.90) * grain_factor, 3),
                "alpha": 255,
                "rgb_valley": [128, 128, 128],
                "rgb_peak": [128, 128, 128],
                "blend": "normal",
            }
            box, u_v, u_p = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
            l, t, r, b = box
            if r <= l or b <= t or u_p is None:
                continue
            gran_mult = 1.30 if rich_granulation else 1.0
            sc, opt_bl, opt_rv, opt_rp, opt_ga, opt_rg, opt_a = solve_two_tone_granulation(
                canvas[t:b, l:r],
                t_f32[t:b, l:r],
                u_v,
                u_p,
                box=(box if use_grad_wash else None),
                gran_strength=(0.55 + 0.55 * g_loc) * grain_factor * gran_mult,
                blends=("normal", "multiply", "screen"),
                alpha_grid=(64, 112, 164, 218),
                target_grad_sub=_slice_grad(target_grad_patch, box),
                lambda_hf=0.28,
            )
            if sc > best_score:
                best_score = sc
                cand_op = {
                    **probe,
                    "blend": opt_bl,
                    "rgb_valley": opt_rv,
                    "rgb_peak": opt_rp,
                    "alpha": opt_a,
                }
                if opt_ga is not None and any(abs(v) >= 2 for v in opt_rg):
                    cand_op["grad_angle"] = opt_ga
                    cand_op["rgb_grad"] = opt_rg
                best_op = cand_op
                best_pack = (box, u_v, u_p)
        if best_op is not None and best_pack is not None:
            composite_hybrid_op_inplace(canvas, best_pack[0], best_pack[1], best_pack[2], best_op)
            ops.append(best_op)
            gran_added += 1

    # --- Layer 2B/3A: Unified Mid-Detail Competition (broad_scumble vs hatch_cluster vs fine_shape) ---
    p85_wm = float(np.percentile(detail_wm, 85))
    hi_mask = (detail_wm >= p85_wm).astype(np.float32)
    canvas_grad_hw = full_grad_mag(canvas)
    missing_hf = np.maximum(0.0, target_grad_hw - canvas_grad_hw)
    unified_budget = hatch_budget + fine_budget
    err_uni_energy = (
        0.60 * np.abs(t_f32 - canvas).mean(axis=2) * (0.65 + 0.95 * hi_mask)
        + 1.15 * missing_hf
    )
    if pm_f32 is not None:
        err_uni_energy = err_uni_energy * pm_f32
    uni_floor = 0.44 if rich_granulation else 0.30
    uni_plan = _allocate_grid_quotas(err_uni_energy, 3, 4, unified_budget, floor_frac=uni_floor, power=1.22 if rich_granulation else 1.30)

    broad_added = 0
    hatch_added = 0
    stipple_added = 0
    fine_added = 0
    hatch_seed_counter = seed * 1000 + 17

    for gr, gc, x0, y0, x1, y1, quota in uni_plan:
        cw = x1 - x0
        for step_u in range(quota):
            res_rgb = t_f32 - canvas
            res_lum = res_rgb.mean(axis=2)
            c_grad_cell = full_grad_mag(canvas[y0:y1, x0:x1])
            miss_cell = np.maximum(0.0, target_grad_hw[y0:y1, x0:x1] - c_grad_cell)
            cell_energy = (
                0.60 * np.abs(res_rgb[y0:y1, x0:x1]).mean(axis=2) * (0.65 + 0.95 * hi_mask[y0:y1, x0:x1])
                + 1.15 * miss_cell
            )
            if pm_f32 is not None:
                cell_energy = cell_energy * pm_f32[y0:y1, x0:x1]
            sm_e = cv.GaussianBlur(cell_energy, (0, 0), 1.8)
            flat_e = sm_e.ravel()
            p85 = float(np.percentile(flat_e, 85))
            hot = np.flatnonzero(flat_e >= max(0.8, p85))
            if len(hot) == 0:
                break
            chosen = rng.choice(hot, size=min(4, len(hot)), replace=False)

            best_op = None
            best_score = 1e-2
            best_pack = None

            # 1) Broad mid-scale dry-wet scumble CLUSTER candidates (fast: top 1 hotspot x dominant sign)
            if use_broad_scumble:
                for idx_px in chosen[:1]:
                    cy = y0 + int(idx_px // cw)
                    cx = x0 + int(idx_px % cw)
                    sg = float(edge_soft_gate[cy, cx])
                    dom_sign = 1.0 if float(res_lum[cy, cx]) >= 0.0 else -1.0
                    for sign in (dom_sign,):
                        strokes = build_broad_scumble_strokes(
                            cx, cy, res_lum, tx, ty, edge_soft_gate, sign=sign, rng=rng
                        )
                        if len(strokes) < 2:
                            continue
                        hatch_seed_counter += 1
                        wv = float(rng.uniform(3.8 + 1.8 * sg, 6.8 + 2.8 * sg)) * side_scale
                        brist = int(rng.integers(4, 8))
                        wet_loc = round(float(np.clip(0.14 + 0.62 * sg, 0.10, 0.78)), 2)
                        dep_loc = round(float(np.clip(0.78 - 0.45 * sg, 0.22, 0.85)) * max(0.35, grain_factor), 2)
                        probe = {
                            "kind": "broad_scumble",
                            "layer": 2,
                            "grid_cell": [gr, gc],
                            "strokes": strokes,
                            "seed": hatch_seed_counter & 0xFFFF,
                            "width": round(wv, 2),
                            "bristles": brist,
                            "wetness": wet_loc,
                            "depletion": dep_loc,
                            "edge_darkening": round(0.45 * wet_loc, 2),
                            "alpha": 255,
                            "rgb": [128, 128, 128],
                            "blend": "normal",
                        }
                        box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
                        l, t, r, b = box
                        if r <= l or b <= t:
                            continue
                        sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
                            canvas[t:b, l:r],
                            t_f32[t:b, l:r],
                            u,
                            blends=("normal", "multiply", "screen", "km_glaze"),
                            alpha_grid=(52, 92, 138, 186),
                            weight_sub=detail_wm[t:b, l:r],
                            target_grad_sub=_slice_grad(target_grad_patch, box),
                            lambda_hf=0.48,
                        )
                        area_norm = max(1.0, float(u.sum())) ** 0.08
                        if sc / area_norm > best_score:
                            best_score = sc / area_norm
                            best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                            best_pack = (box, u, None)

            # 2) Residual-aligned dual-tone hatch vs stipple cluster candidates
            if use_hatch_cluster:
                for idx_px in chosen[:3]:
                    cy = y0 + int(idx_px // cw)
                    cx = x0 + int(idx_px % cw)
                    for sign in (-1.0, 1.0):
                        cand_pairs = build_hatch_cluster_candidates(
                            cx,
                            cy,
                            res_lum,
                            tx,
                            ty,
                            edge_soft_gate,
                            sign=sign,
                            rng=rng,
                            target_rgb=t_f32,
                        )
                        for mode, items, groups in cand_pairs:
                            if len(items) < 6:
                                continue
                            hatch_seed_counter += 1
                            probe = {
                                "kind": "hatch_cluster",
                                "layer": 2,
                                "grid_cell": [gr, gc],
                                "mode": mode,
                                "items": items,
                                "groups": groups,
                                "seed": hatch_seed_counter & 0xFFFF,
                                "tooth_mix": round(0.40 * max(0.25, grain_factor), 3),
                                "granulation": _gran_from_box(
                                    cx - 18, cy - 18, cx + 18, cy + 18, 0.85 * grain_factor
                                ),
                                "alpha": 255,
                                "rgb": [128, 128, 128],
                                "rgb2": [128, 128, 128],
                                "blend": "normal",
                            }
                            box, u0, u1 = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
                            l, t, r, b = box
                            if r <= l or b <= t or u1 is None:
                                continue
                            sc, opt_bl, opt_c0, opt_c1, opt_a = solve_dual_hatch_antiblur(
                                canvas[t:b, l:r],
                                t_f32[t:b, l:r],
                                u0,
                                u1,
                                blends=("normal", "multiply", "screen"),
                                alpha_grid=(26, 56, 98, 148),
                                weight_sub=detail_wm[t:b, l:r],
                                target_grad_sub=_slice_grad(target_grad_patch, box),
                                lambda_hf=0.50,
                            )
                            area_norm = max(1.0, float((u0 + u1).sum())) ** 0.08
                            if sc / area_norm > best_score:
                                best_score = sc / area_norm
                                best_op = {
                                    **probe,
                                    "blend": opt_bl,
                                    "rgb": opt_c0,
                                    "rgb2": opt_c1,
                                    "alpha": opt_a,
                                }
                                best_pack = (box, u0, u1)

            # 3) Crisp fine_shape polygon candidates around top cell hotspot
            ly, lx = map(int, np.unravel_index(int(np.argmax(sm_e)), sm_e.shape))
            fcy, fcx = y0 + ly, x0 + lx
            half = int(round((34 if step_u < quota // 2 else 22) * side_scale))
            roi = (max(0, fcx - half), max(0, fcy - half), min(w, fcx + half), min(h, fcy + half))
            polys = _extract_contour_polygons(
                res_rgb,
                scale=(2.4 if step_u < quota // 2 else 1.35) * side_scale,
                percentiles=(78, 88),
                roi=roi,
                max_polys=8,
                min_area=2.0,
            )
            for pts in polys:
                probe = {
                    "kind": "fine_shape",
                    "layer": 3,
                    "grid_cell": [gr, gc],
                    "points": pts,
                    "sigma_tight": 0.35,
                    "sigma_wide": 0.35,
                    "tooth_mix": round(0.08 * grain_factor, 3),
                    "granulation": _gran_from_pts(pts, 0.35 * grain_factor),
                    "alpha": 255,
                    "rgb": [128, 128, 128],
                    "blend": "normal",
                }
                box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
                l, t, r, b = box
                if r <= l or b <= t:
                    continue
                sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
                    canvas[t:b, l:r],
                    t_f32[t:b, l:r],
                    u,
                    blends=("normal", "multiply", "screen"),
                    alpha_grid=(96, 152, 208, 250),
                    weight_sub=detail_wm[t:b, l:r],
                    target_grad_sub=_slice_grad(target_grad_patch, box),
                    lambda_hf=0.25,
                )
                area_norm = max(1.0, float(u.sum())) ** 0.08
                if sc / area_norm > best_score:
                    best_score = sc / area_norm
                    best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                    best_pack = (box, u, None)

            if best_op is not None and best_pack is not None:
                composite_hybrid_op_inplace(canvas, best_pack[0], best_pack[1], best_pack[2], best_op)
                ops.append(best_op)
                k = best_op["kind"]
                if k == "broad_scumble":
                    broad_added += 1
                elif k == "fine_shape":
                    fine_added += 1
                elif best_op.get("mode") == "hatch":
                    hatch_added += 1
                else:
                    stipple_added += 1

    # --- Layer 3B: Detail-Weighted Variable-Width Bezier Sable & Scratch Lines ---
    sable_added = 0
    scratch_added = 0
    if use_bezier_lines:
        sable_cands = extract_bezier_line_candidates(
            src_rgb, canvas, polarity="dark", detail_wm=detail_wm, paint_mask=pm_f32, max_candidates=130
        )
        for st in sable_cands:
            if sable_added >= sable_budget:
                break
            probe = {
                "kind": "sable_line",
                "layer": 3,
                "arcs": st["arcs"],
                "tooth_mix": 0.12,
                "granulation": 0.15,
                "alpha": 255,
                "rgb": st["rgb"],
                "blend": "multiply",
            }
            if use_ribbon_lines and use_physical_brush_v25 and st["arcs"]:
                a0 = st["arcs"][0]
                p_mid = a0["points"][1]
                mx_a = int(np.clip(round(p_mid[0]), 0, w - 1))
                my_a = int(np.clip(round(p_mid[1]), 0, h - 1))
                phys_s = sample_physical_brush_params(
                    float(edge_soft_gate[my_a, mx_a]),
                    float(wm_norm[my_a, mx_a]),
                    grain_factor,
                    rng,
                    role="sable_line",
                )
                probe.update({"ribbon": True, "seed": (seed * 97 + sable_added * 31) & 0xFFFF, **phys_s})
            box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
            l, t, r, b = box
            if r <= l or b <= t:
                continue
            sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
                canvas[t:b, l:r],
                t_f32[t:b, l:r],
                u,
                blends=("multiply", "normal"),
                alpha_grid=(64, 116, 172, 224),
                weight_sub=detail_wm[t:b, l:r],
                target_grad_sub=_slice_grad(target_grad_patch, box),
                lambda_hf=0.45,
            )
            if sc > 1e-2:
                op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                composite_hybrid_op_inplace(canvas, box, u, None, op)
                ops.append(op)
                sable_added += 1

        scratch_cands = extract_bezier_line_candidates(
            src_rgb, canvas, polarity="bright", detail_wm=detail_wm, paint_mask=pm_f32, max_candidates=110
        )
        for st in scratch_cands:
            if scratch_added >= scratch_budget:
                break
            probe = {
                "kind": "scratch_line",
                "layer": 3,
                "arcs": st["arcs"],
                "tooth_mix": 0.10,
                "granulation": 0.10,
                "alpha": 255,
                "rgb": st["rgb"],
                "blend": "screen",
            }
            if use_ribbon_lines and use_physical_brush_v25 and st["arcs"]:
                a0 = st["arcs"][0]
                p_mid = a0["points"][1]
                mx_a = int(np.clip(round(p_mid[0]), 0, w - 1))
                my_a = int(np.clip(round(p_mid[1]), 0, h - 1))
                phys_sc = sample_physical_brush_params(
                    float(edge_soft_gate[my_a, mx_a]),
                    float(wm_norm[my_a, mx_a]),
                    grain_factor,
                    rng,
                    role="scratch_line",
                )
                probe.update({"ribbon": True, "seed": (seed * 131 + scratch_added * 37) & 0xFFFF, **phys_sc})
            box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
            l, t, r, b = box
            if r <= l or b <= t:
                continue
            sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
                canvas[t:b, l:r],
                t_f32[t:b, l:r],
                u,
                blends=("screen", "normal"),
                alpha_grid=(56, 104, 156, 212),
                weight_sub=detail_wm[t:b, l:r],
                target_grad_sub=_slice_grad(target_grad_patch, box),
                lambda_hf=0.45,
            )
            if sc > 1e-2:
                op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                composite_hybrid_op_inplace(canvas, box, u, None, op)
                ops.append(op)
                scratch_added += 1

    # --- Layer 4: Crisp Dry Micro-Dabs along Tangent Flow (~110 ops) ---
    canvas_grad_hw = full_grad_mag(canvas)
    missing_hf = np.maximum(0.0, target_grad_hw - canvas_grad_hw)
    err_micro_map = 0.65 * np.abs(t_f32 - canvas).mean(axis=2) * wm_soft + 0.90 * missing_hf
    if pm_f32 is not None:
        err_micro_map = err_micro_map * pm_f32
    micro_plan = _allocate_grid_quotas(err_micro_map, 3, 4, micro_budget, floor_frac=0.30, power=1.35)
    micro_added = 0
    for mr, mc, mx0, my0, mx1, my1, quota in micro_plan:
        mcw = mx1 - mx0
        for _ in range(quota):
            err_m = np.abs(t_f32[my0:my1, mx0:mx1] - canvas[my0:my1, mx0:mx1]).mean(axis=2) * wm_soft[my0:my1, mx0:mx1]
            if pm_f32 is not None:
                err_m = err_m * pm_f32[my0:my1, mx0:mx1]
            sm_m = cv.GaussianBlur(err_m, (0, 0), 1.0)
            flat_m = sm_m.ravel()
            p88 = float(np.percentile(flat_m, 88))
            hot_m = np.flatnonzero(flat_m >= max(0.9, p88))
            if len(hot_m) == 0:
                break
            chosen = rng.choice(hot_m, size=min(8, len(hot_m)), replace=False)
            # Two-stage coarse-to-fine candidate pre-screen: pick Top-2 polylines before UV ribbon render
            pre_cands = []
            for idx_px in chosen:
                cy = my0 + int(idx_px // mcw)
                cx = mx0 + int(idx_px % mcw)
                hsteps = int(rng.integers(2, 4))
                slen = float(rng.uniform(1.8, 3.2)) * side_scale
                pts = _trace_flow_points(cx, cy, tx, ty, half_steps=hsteps, step_len=slen, horiz_bias=0.0)
                if len(pts) < 2:
                    continue
                pxs = np.clip(np.rint([p[0] for p in pts]).astype(int), 0, w - 1)
                pys = np.clip(np.rint([p[1] for p in pts]).astype(int), 0, h - 1)
                coarse_e = float(np.abs(t_f32[pys, pxs] - canvas[pys, pxs]).mean())
                pre_cands.append((coarse_e, cx, cy, pts))
            pre_cands.sort(key=lambda x: -x[0])

            best_op = None
            best_score = 1e-2
            best_pack = None
            for _ce, cx, cy, pts in pre_cands[:2]:
                wv = float(rng.uniform(1.4, 3.0)) * side_scale
                brist = int(rng.integers(2, 5))
                sg_m = float(edge_soft_gate[cy, cx])
                dw_m = float(wm_norm[cy, cx])
                if use_physical_brush_v25:
                    phys_m = sample_physical_brush_params(sg_m, dw_m, grain_factor, rng, role="micro_dab")
                    probe = {
                        "kind": "micro_dab",
                        "layer": 4,
                        "grid_cell": [mr, mc],
                        "points": pts,
                        "width": round(wv, 2),
                        "bristles": brist,
                        "wetness": phys_m["water_load"],
                        **phys_m,
                        "alpha": 255,
                        "rgb": [128, 128, 128],
                        "blend": "normal",
                    }
                    # High-water/low-conc washes prefer km_glaze; crisp gouache prefers normal/multiply/screen
                    m_blends = (
                        ("km_glaze", "normal", "multiply", "screen")
                        if phys_m["water_load"] >= 0.45
                        else ("normal", "multiply", "screen", "km_glaze")
                    )
                else:
                    probe = {
                        "kind": "micro_dab",
                        "layer": 4,
                        "grid_cell": [mr, mc],
                        "points": pts,
                        "width": round(wv, 2),
                        "bristles": brist,
                        "wetness": round(float(np.clip(0.18 + 0.45 * sg_m, 0.14, 0.65)), 2),
                        "depletion": round(float(0.60 * max(0.30, grain_factor)), 2),
                        "edge_darkening": round(0.25 * sg_m, 2),
                        "alpha": 255,
                        "rgb": [128, 128, 128],
                        "blend": "normal",
                    }
                    m_blends = ("normal", "multiply", "screen", "km_glaze")
                box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
                l, t, r, b = box
                if r <= l or b <= t:
                    continue
                sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
                    canvas[t:b, l:r],
                    t_f32[t:b, l:r],
                    u,
                    blends=m_blends,
                    alpha_grid=(36, 82, 138, 204),
                    target_grad_sub=_slice_grad(target_grad_patch, box),
                    lambda_hf=0.45,
                )
                if sc > best_score:
                    best_score = sc
                    best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                    best_pack = (box, u)
            if best_op is not None and best_pack is not None:
                composite_hybrid_op_inplace(canvas, best_pack[0], best_pack[1], None, best_op)
                ops.append(best_op)
                micro_added += 1

    raw_im = replay_wet_hybrid((w, h), ops, sheet=sheet, edge_soft_gate=edge_soft_gate)
    raw_diff = t_f32 - np.asarray(raw_im, dtype=np.float32)
    raw_mae = float(np.abs(raw_diff).mean())
    raw_rmse = float(np.sqrt((raw_diff * raw_diff).mean()))
    raw_ops = len(ops)

    # Compaction if above budget
    ops_compact, pruned_cnt = compact_hybrid_ops_by_gain(
        (w, h), ops, src_rgb, sheet=sheet, edge_soft_gate=edge_soft_gate, max_ops=target_max_ops
    )

    # HF-aware + statistical-texture-aware exact analytic Global Refit (on interior canvas)
    ops_final, refit_stats = refit_wet_hybrid_ops(
        (w, h),
        ops_compact,
        src_rgb,
        sheet=sheet,
        edge_soft_gate=edge_soft_gate,
        weight_map=detail_wm,
        steps=refit_steps,
        hf_weight=hf_refit_weight,
        tex_weight=tex_refit_weight,
    )

    # --- Prune-and-Regrow Closed Loop: recycle low-value ops into worst residual hotspots ---
    regrow_stats = {"rounds": 0, "accepted": False, "pruned": 0, "regrown": 0}
    for _rr in range(max(0, int(regrow_rounds))):
        cur_im = replay_wet_hybrid((w, h), ops_final, sheet=sheet, edge_soft_gate=edge_soft_gate)
        cur_diff = t_f32 - np.asarray(cur_im, dtype=np.float32)
        cur_mae = float(np.abs(cur_diff).mean())
        cur_rmse = float(np.sqrt((cur_diff * cur_diff).mean()))

        pruned_ops, n_drop = prune_low_value_ops(
            (w, h), ops_final, src_rgb, sheet=sheet, edge_soft_gate=edge_soft_gate, prune_frac=regrow_frac
        )
        if n_drop < 8:
            break

        rg_canvas = np.asarray(
            replay_wet_hybrid((w, h), pruned_ops, sheet=sheet, edge_soft_gate=edge_soft_gate),
            dtype=np.float32,
        )
        n_fine_rg = max(4, int(round(n_drop * 0.50)))
        n_micro_rg = n_drop - n_fine_rg
        rg_added = 0

        # 1) Targeted crisp fine_shape with +-1px micro-geometry snap on worst residual hotspots
        for _ in range(n_fine_rg):
            err_rg = np.abs(t_f32 - rg_canvas).mean(axis=2) * (0.45 + 1.15 * wm_soft)
            if pm_f32 is not None:
                err_rg = err_rg * pm_f32
            sm_rg = cv.GaussianBlur(err_rg, (0, 0), 1.6)
            cy, cx = map(int, np.unravel_index(int(np.argmax(sm_rg)), sm_rg.shape))
            half = int(round(20 * side_scale))
            roi = (max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half))
            polys = _extract_contour_polygons(
                t_f32 - rg_canvas,
                scale=1.35 * side_scale,
                percentiles=(78, 88),
                roi=roi,
                max_polys=8,
                min_area=2.0,
            )
            best_op = None
            best_score = 1e-2
            best_pack = None
            for pts in polys:
                # Try original + +-1px micro-snap on top contour
                base_arr = np.asarray(pts, dtype=np.int32)
                shifts = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)) if best_op is None else ((0, 0),)
                for dx_s, dy_s in shifts:
                    s_arr = base_arr.copy()
                    s_arr[:, 0] = np.clip(s_arr[:, 0] + dx_s, 0, w - 1)
                    s_arr[:, 1] = np.clip(s_arr[:, 1] + dy_s, 0, h - 1)
                    s_pts = s_arr.tolist()
                    probe = {
                        "kind": "fine_shape",
                        "layer": 4,
                        "subkind": "regrow_fine",
                        "points": s_pts,
                        "sigma_tight": 0.30,
                        "sigma_wide": 0.30,
                        "tooth_mix": round(0.06 * grain_factor, 3),
                        "granulation": _gran_from_pts(s_pts, 0.25 * grain_factor),
                        "alpha": 255,
                        "rgb": [128, 128, 128],
                        "blend": "normal",
                    }
                    box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
                    l, t, r, b = box
                    if r <= l or b <= t:
                        continue
                    sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
                        rg_canvas[t:b, l:r],
                        t_f32[t:b, l:r],
                        u,
                        blends=("normal", "multiply", "screen"),
                        alpha_grid=(96, 152, 208, 250),
                        weight_sub=detail_wm[t:b, l:r],
                        target_grad_sub=_slice_grad(target_grad_patch, box),
                        lambda_hf=0.30,
                    )
                    if sc > best_score:
                        best_score = sc
                        best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                        best_pack = (box, u)
            if best_op is not None and best_pack is not None:
                composite_hybrid_op_inplace(rg_canvas, best_pack[0], best_pack[1], None, best_op)
                pruned_ops.append(best_op)
                rg_added += 1

        # 2) Targeted crisp micro_dab accents on remaining worst residual peaks
        for _ in range(n_micro_rg):
            err_rg = np.abs(t_f32 - rg_canvas).mean(axis=2) * (0.45 + 1.15 * wm_soft)
            if pm_f32 is not None:
                err_rg = err_rg * pm_f32
            sm_rg = cv.GaussianBlur(err_rg, (0, 0), 1.0)
            flat_rg = sm_rg.ravel()
            p96 = float(np.percentile(flat_rg, 96))
            hot_rg = np.flatnonzero(flat_rg >= max(3.5, p96))
            if len(hot_rg) == 0:
                break
            chosen = rng.choice(hot_rg, size=min(8, len(hot_rg)), replace=False)
            pre_rg = []
            for idx_px in chosen:
                cy, cx = int(idx_px // w), int(idx_px % w)
                hsteps = int(rng.integers(2, 4))
                slen = float(rng.uniform(1.6, 2.8)) * side_scale
                pts = _trace_flow_points(cx, cy, tx, ty, half_steps=hsteps, step_len=slen, horiz_bias=0.0)
                if len(pts) < 2:
                    continue
                pxs = np.clip(np.rint([p[0] for p in pts]).astype(int), 0, w - 1)
                pys = np.clip(np.rint([p[1] for p in pts]).astype(int), 0, h - 1)
                ce = float(np.abs(t_f32[pys, pxs] - rg_canvas[pys, pxs]).mean())
                pre_rg.append((ce, cx, cy, pts))
            pre_rg.sort(key=lambda x: -x[0])

            best_op = None
            best_score = 1e-2
            best_pack = None
            for _ce, cx, cy, pts in pre_rg[:2]:
                wv = float(rng.uniform(1.0, 2.2)) * side_scale
                probe = {
                    "kind": "micro_dab",
                    "layer": 4,
                    "subkind": "regrow_micro",
                    "points": pts,
                    "width": round(wv, 2),
                    "bristles": int(rng.integers(2, 4)),
                    "wetness": 0.24,
                    "depletion": round(float(0.50 * max(0.30, grain_factor)), 2),
                    "edge_darkening": 0.18,
                    "alpha": 255,
                    "rgb": [128, 128, 128],
                    "blend": "normal",
                }
                box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
                l, t, r, b = box
                if r <= l or b <= t:
                    continue
                sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
                    rg_canvas[t:b, l:r],
                    t_f32[t:b, l:r],
                    u,
                    blends=("normal", "multiply", "screen", "km_glaze"),
                    alpha_grid=(96, 152, 208, 250),
                    weight_sub=detail_wm[t:b, l:r],
                    target_grad_sub=_slice_grad(target_grad_patch, box),
                    lambda_hf=0.40,
                )
                if sc > best_score:
                    best_score = sc
                    best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                    best_pack = (box, u)
            if best_op is not None and best_pack is not None:
                composite_hybrid_op_inplace(rg_canvas, best_pack[0], best_pack[1], None, best_op)
                pruned_ops.append(best_op)
                rg_added += 1

        # Second fast Global Refit + strict non-regression guard
        cand_final, rg_refit = refit_wet_hybrid_ops(
            (w, h),
            pruned_ops,
            src_rgb,
            sheet=sheet,
            edge_soft_gate=edge_soft_gate,
            weight_map=detail_wm,
            steps=max(25, refit_steps - 10),
            hf_weight=hf_refit_weight,
        )
        cand_im = replay_wet_hybrid((w, h), cand_final, sheet=sheet, edge_soft_gate=edge_soft_gate)
        cand_diff = t_f32 - np.asarray(cand_im, dtype=np.float32)
        cand_mae = float(np.abs(cand_diff).mean())
        cand_rmse = float(np.sqrt((cand_diff * cand_diff).mean()))
        accepted_rg = (cand_mae < cur_mae - 1e-3) and (cand_rmse <= cur_rmse + 0.05)
        regrow_stats = {
            "rounds": _rr + 1,
            "accepted": accepted_rg,
            "pruned": n_drop,
            "regrown": rg_added,
            "before_mae": round(cur_mae, 3),
            "after_mae": round(cand_mae if accepted_rg else cur_mae, 3),
            "before_rmse": round(cur_rmse, 3),
            "after_rmse": round(cand_rmse if accepted_rg else cur_rmse, 3),
            "refit_s": rg_refit.get("elapsed_s", 0.0),
        }
        if accepted_rg:
            ops_final = cand_final

    inner_final_im = replay_wet_hybrid((w, h), ops_final, sheet=sheet, edge_soft_gate=edge_soft_gate)
    inner_final_np = np.asarray(inner_final_im, dtype=np.float32)
    in_diff = t_f32 - inner_final_np
    interior_mae = float(np.abs(in_diff).mean())
    interior_rmse = float(np.sqrt((in_diff * in_diff).mean()))
    hf_metrics_in = compute_hf_metrics(src_rgb, np.asarray(inner_final_im, dtype=np.uint8))

    # Re-attach conservative border matte into wash_mesh op
    if any(v > 0 for v in border_crop):
        ops_final[0] = {
            **ops_final[0],
            "border_crop": [int(bl), int(bt), int(br), int(bb)],
            "border_rgb": [int(c) for c in border_rgb],
        }

    final_im = replay_wet_hybrid((w_full, h_full), ops_final, sheet=sheet, edge_soft_gate=edge_soft_gate)
    final_np = np.asarray(final_im, dtype=np.float32)
    f_diff = full_rgb.astype(np.float32) - final_np
    final_mae = float(np.abs(f_diff).mean())
    final_rmse = float(np.sqrt((f_diff * f_diff).mean()))
    zones_mae = compute_zone_maes(full_rgb, final_np)

    visible_marks = sum(
        len(op["items"])
        if op["kind"] == "hatch_cluster"
        else (len(op["strokes"]) if (op["kind"] == "broad_scumble" and "strokes" in op) else 1)
        for op in ops_final[1:]
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    base_im.save(out_dir / "wash_mesh_base.png")
    raw_im.save(out_dir / "raw_preview.png")
    final_im.save(out_dir / "final_preview.png")
    (out_dir / "operations.json").write_text(json.dumps(ops_final, indent=2), encoding="utf-8")

    # Verify exact replay determinism from JSON round-trip
    verify_im = replay_wet_hybrid(
        (w_full, h_full),
        json.loads((out_dir / "operations.json").read_text(encoding="utf-8")),
        sheet=sheet,
        edge_soft_gate=edge_soft_gate,
    )
    replay_max_diff = int(
        np.abs(np.asarray(verify_im, dtype=np.int16) - np.asarray(final_im, dtype=np.int16)).max()
    )

    tex_save = {k: v for k, v in tex_scan.items() if k != "tile_f32"}
    report = {
        "source": str(src_path),
        "arch": "B_hybrid_mixed_watercolor",
        "size": [w_full, h_full],
        "interior_size": [w, h],
        "border_crop": [int(bl), int(bt), int(br), int(bb)],
        "border_rgb": [int(c) for c in border_rgb],
        "base_mae": round(base_mae, 3),
        "adaptive_config": adaptive_cfg,
        "layer_counts": {
            "wash_mesh": 1,
            "two_tone_granulation": gran_added,
            "broad_scumble": broad_added,
            "hatch_cluster_hatch": hatch_added,
            "hatch_cluster_stipple": stipple_added,
            "sable_line": sable_added,
            "scratch_line": scratch_added,
            "fine_shape": fine_added,
            "micro_dab": micro_added,
        },
        "visible_mark_count": int(visible_marks),
        "raw_ops": raw_ops,
        "raw_mae_interior": round(raw_mae, 3),
        "raw_rmse_interior": round(raw_rmse, 3),
        "pruned_ops": pruned_cnt,
        "final_ops": len(ops_final),
        "interior_mae": round(interior_mae, 3),
        "interior_rmse": round(interior_rmse, 3),
        "final_mae": round(final_mae, 3),
        "final_rmse": round(final_rmse, 3),
        "zones": zones_mae,
        "hf_metrics_interior": hf_metrics_in,
        "refit": refit_stats,
        "regrow": regrow_stats,
        "replay_max_diff": replay_max_diff,
        "paper_scan": tex_save,
        "seconds": round(perf_counter() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
