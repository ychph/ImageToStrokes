"""Progressive Resume-and-Refine Pass for Arch B-Hybrid.

Loads an existing ``operations.json`` without restarting from scratch, then runs:
1. Auto-discovered residual hotspot ROI zoom-in refinement (crisp micro polygons + fine Ribbon Brush v2).
2. Chiaroscuro finishing pass (darkest 2% structural valleys + brightest 2% highlights).
3. Focal-weighted analytic Global Refit + strict discrete replay verification (``replay_max_diff == 0``).
"""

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
from wet_hybrid_b.metrics import compute_hf_metrics, patch_grad_mag
from wet_hybrid_b.primitives import (
    composite_hybrid_op_inplace,
    render_hybrid_op_masks,
    replay_wet_hybrid,
)
from wet_hybrid_b.refit import refit_wet_hybrid_ops
from wet_hybrid_b.solver import extract_bezier_line_candidates, solve_single_op_antiblur
from wet_wash_d import (
    _extract_contour_polygons,
    _make_soft_sheet,
    _trace_flow_points,
    compute_local_granulation_map,
    compute_soft_edge_gate,
    compute_zone_maes,
)


def _find_hotspot_rois(
    err_map: np.ndarray,
    *,
    n_rois: int = 4,
    roi_half_w: int = 44,
    roi_half_h: int = 36,
    min_dist: float = 62.0,
) -> list[tuple[int, int, int, int]]:
    """Greedily pick top non-overlapping residual hotspot ROI boxes."""
    h, w = err_map.shape
    work = cv.GaussianBlur(err_map.astype(np.float32), (0, 0), 8.0)
    rois: list[tuple[int, int, int, int]] = []
    centers: list[tuple[int, int]] = []
    min_d2 = min_dist * min_dist

    for _ in range(n_rois * 4):
        if len(rois) >= n_rois:
            break
        cy, cx = map(int, np.unravel_index(int(np.argmax(work)), work.shape))
        if float(work[cy, cx]) < 2.0:
            break
        # Suppress neighborhood regardless
        y0s, y1s = max(0, cy - int(min_dist * 0.7)), min(h, cy + int(min_dist * 0.7))
        x0s, x1s = max(0, cx - int(min_dist * 0.7)), min(w, cx + int(min_dist * 0.7))
        work[y0s:y1s, x0s:x1s] = 0.0
        if any((cx - px) ** 2 + (cy - py) ** 2 < min_d2 for px, py in centers):
            continue
        centers.append((cx, cy))
        rois.append((max(0, cx - roi_half_w), max(0, cy - roi_half_h), min(w, cx + roi_half_w), min(h, cy + roi_half_h)))
    return rois


def refine_existing_painting(
    src_path: Path,
    ops_path: Path,
    out_dir: Path,
    *,
    add_roi_ops: int = 95,
    add_dark_ops: int = 30,
    add_bright_ops: int = 25,
    n_rois: int = 4,
    refit_steps: int = 40,
    hf_refit_weight: float = 0.08,
    seed: int = 7,
) -> dict:
    """Resume from saved ``operations.json`` and run targeted progressive refinement."""
    t0 = perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    full_im = Image.open(src_path).convert("RGB")
    full_rgb = np.asarray(full_im, dtype=np.uint8)
    h_full, w_full = full_rgb.shape[:2]

    orig_ops = json.loads(ops_path.read_text(encoding="utf-8"))
    if not orig_ops or orig_ops[0].get("kind") != "wash_mesh":
        raise ValueError("operations.json must start with wash_mesh")

    border_crop = tuple(int(v) for v in orig_ops[0].get("border_crop", [0, 0, 0, 0]))
    border_rgb = [int(c) for c in orig_ops[0].get("border_rgb", [248, 245, 236])]
    bl, bt, br, bb = border_crop
    if any(v > 0 for v in border_crop):
        src_rgb = full_rgb[bt : h_full - bb, bl : w_full - br].copy()
    else:
        src_rgb = full_rgb

    h, w = src_rgb.shape[:2]
    side_scale = max(0.55, min(2.5, min(w, h) / 380.0))
    t_f32 = src_rgb.astype(np.float32)
    rng = np.random.default_rng(seed + 777)

    # Reconstruct exact deterministic sheet & maps matching Pass 1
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

    # Strip border_crop for interior refinement
    ops = [dict(op) for op in orig_ops]
    ops[0].pop("border_crop", None)
    ops[0].pop("border_rgb", None)

    before_inner_im = replay_wet_hybrid((w, h), ops, sheet=sheet, edge_soft_gate=edge_soft_gate)
    canvas = np.asarray(before_inner_im, dtype=np.float32)
    b_diff = t_f32 - canvas
    before_in_mae = float(np.abs(b_diff).mean())
    before_in_rmse = float(np.sqrt((b_diff * b_diff).mean()))
    before_hf = compute_hf_metrics(src_rgb, np.asarray(before_inner_im, dtype=np.uint8))

    # --- Stage R1: Auto-Discovered Hotspot ROI Zoom-In Refinement ---
    err_init = np.abs(t_f32 - canvas).mean(axis=2) * (0.45 + 1.15 * np.clip(wm_norm, 0.0, 2.5))
    rois = _find_hotspot_rois(
        err_init,
        n_rois=n_rois,
        roi_half_w=int(round(46 * side_scale)),
        roi_half_h=int(round(36 * side_scale)),
        min_dist=58.0 * side_scale,
    )
    roi_fine_added = 0
    roi_micro_added = 0
    if rois and add_roi_ops > 0:
        per_roi = max(8, add_roi_ops // len(rois))
        n_fine_r = int(round(per_roi * 0.45))
        n_micro_r = per_roi - n_fine_r

        for rl, rt, rr, rb in rois:
            # Fine micro polygons with +-1px snap inside hotspot ROI
            for _ in range(n_fine_r):
                err_sub = np.abs(t_f32[rt:rb, rl:rr] - canvas[rt:rb, rl:rr]).mean(axis=2) * (
                    0.5 + 1.0 * np.clip(wm_norm[rt:rb, rl:rr], 0.0, 2.5)
                )
                sm_s = cv.GaussianBlur(err_sub, (0, 0), 1.3)
                ly, lx = map(int, np.unravel_index(int(np.argmax(sm_s)), sm_s.shape))
                cy, cx = rt + ly, rl + lx
                half = int(round(16 * side_scale))
                sub_roi = (max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half))
                polys = _extract_contour_polygons(
                    t_f32 - canvas,
                    scale=1.15 * side_scale,
                    percentiles=(78, 88),
                    roi=sub_roi,
                    max_polys=8,
                    min_area=1.8,
                )
                best_op = None
                best_score = 1e-2
                best_pack = None
                for pts in polys:
                    base_arr = np.asarray(pts, dtype=np.int32)
                    shifts = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)) if best_op is None else ((0, 0),)
                    for dx_s, dy_s in shifts:
                        s_arr = base_arr.copy()
                        s_arr[:, 0] = np.clip(s_arr[:, 0] + dx_s, 0, w - 1)
                        s_arr[:, 1] = np.clip(s_arr[:, 1] + dy_s, 0, h - 1)
                        s_pts = s_arr.tolist()
                        probe = {
                            "kind": "fine_shape",
                            "layer": 5,
                            "subkind": "refine_roi_fine",
                            "points": s_pts,
                            "sigma_tight": 0.25,
                            "sigma_wide": 0.25,
                            "tooth_mix": round(0.05 * grain_factor, 3),
                            "granulation": round(float(local_gran[cy, cx] * 0.25 * grain_factor), 3),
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
                            target_grad_sub=_slice_g(box),
                            lambda_hf=0.32,
                        )
                        if sc > best_score:
                            best_score = sc
                            best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                            best_pack = (box, u)
                if best_op is not None and best_pack is not None:
                    composite_hybrid_op_inplace(canvas, best_pack[0], best_pack[1], None, best_op)
                    ops.append(best_op)
                    roi_fine_added += 1

            # Ultra-fine Ribbon Brush v2 accents inside hotspot ROI
            rw = rr - rl
            for _ in range(n_micro_r):
                err_sub = np.abs(t_f32[rt:rb, rl:rr] - canvas[rt:rb, rl:rr]).mean(axis=2)
                sm_s = cv.GaussianBlur(err_sub, (0, 0), 0.9)
                flat_s = sm_s.ravel()
                p90 = float(np.percentile(flat_s, 90))
                hot = np.flatnonzero(flat_s >= max(3.0, p90))
                if len(hot) == 0:
                    break
                chosen = rng.choice(hot, size=min(8, len(hot)), replace=False)
                best_op = None
                best_score = 1e-2
                best_pack = None
                for idx_px in chosen:
                    cy = rt + int(idx_px // rw)
                    cx = rl + int(idx_px % rw)
                    hsteps = int(rng.integers(2, 4))
                    slen = float(rng.uniform(1.3, 2.4)) * side_scale
                    pts = _trace_flow_points(cx, cy, tx, ty, half_steps=hsteps, step_len=slen, horiz_bias=0.0)
                    if len(pts) < 2:
                        continue
                    wv = float(rng.uniform(1.0, 2.1)) * side_scale
                    sg_m = float(edge_soft_gate[cy, cx])
                    probe = {
                        "kind": "micro_dab",
                        "layer": 5,
                        "subkind": "refine_roi_ribbon",
                        "points": pts,
                        "width": round(wv, 2),
                        "bristles": int(rng.integers(2, 4)),
                        "wetness": round(float(np.clip(0.20 + 0.35 * sg_m, 0.16, 0.55)), 2),
                        "depletion": round(float(0.48 * max(0.30, grain_factor)), 2),
                        "edge_darkening": round(0.20 * sg_m, 2),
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
                        target_grad_sub=_slice_g(box),
                        lambda_hf=0.40,
                    )
                    if sc > best_score:
                        best_score = sc
                        best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                        best_pack = (box, u)
                if best_op is not None and best_pack is not None:
                    composite_hybrid_op_inplace(canvas, best_pack[0], best_pack[1], None, best_op)
                    ops.append(best_op)
                    roi_micro_added += 1

    # --- Stage R2: Chiaroscuro Finishing Pass (Darkest Valleys + Brightest Highlights) ---
    dark_added = 0
    if add_dark_ops > 0:
        dark_cands = extract_bezier_line_candidates(
            src_rgb, canvas, polarity="dark", detail_wm=detail_wm, max_candidates=90
        )
        for st in dark_cands:
            if dark_added >= add_dark_ops:
                break
            probe = {
                "kind": "sable_line",
                "layer": 5,
                "subkind": "refine_dark_accent",
                "arcs": st["arcs"],
                "tooth_mix": 0.10,
                "granulation": 0.10,
                "alpha": 255,
                "rgb": st["rgb"],
                "blend": "multiply",
            }
            box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
            l, t, r, b = box
            if r <= l or b <= t:
                continue
            sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
                canvas[t:b, l:r],
                t_f32[t:b, l:r],
                u,
                blends=("multiply", "normal"),
                alpha_grid=(76, 132, 188, 238),
                weight_sub=detail_wm[t:b, l:r],
                target_grad_sub=_slice_g(box),
                lambda_hf=0.45,
            )
            if sc > 1e-2:
                op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                composite_hybrid_op_inplace(canvas, box, u, None, op)
                ops.append(op)
                dark_added += 1

    bright_added = 0
    if add_bright_ops > 0:
        bright_cands = extract_bezier_line_candidates(
            src_rgb, canvas, polarity="bright", detail_wm=detail_wm, max_candidates=80
        )
        for st in bright_cands:
            if bright_added >= add_bright_ops:
                break
            probe = {
                "kind": "scratch_line",
                "layer": 5,
                "subkind": "refine_bright_spark",
                "arcs": st["arcs"],
                "tooth_mix": 0.08,
                "granulation": 0.08,
                "alpha": 255,
                "rgb": st["rgb"],
                "blend": "screen",
            }
            box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
            l, t, r, b = box
            if r <= l or b <= t:
                continue
            sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
                canvas[t:b, l:r],
                t_f32[t:b, l:r],
                u,
                blends=("screen", "normal"),
                alpha_grid=(68, 120, 176, 228),
                weight_sub=detail_wm[t:b, l:r],
                target_grad_sub=_slice_g(box),
                lambda_hf=0.45,
            )
            if sc > 1e-2:
                op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                composite_hybrid_op_inplace(canvas, box, u, None, op)
                ops.append(op)
                bright_added += 1

    # --- Stage R3: Focal-Weighted Analytic Global Refit ---
    cur_err = np.abs(t_f32 - canvas).mean(axis=2)
    focal_wm = (detail_wm * (1.0 + 0.55 * np.sqrt(np.clip(cur_err / 12.0, 0.0, 9.0)))).astype(np.float32)
    ops_final, refit_stats = refit_wet_hybrid_ops(
        (w, h),
        ops,
        src_rgb,
        sheet=sheet,
        edge_soft_gate=edge_soft_gate,
        weight_map=focal_wm,
        steps=refit_steps,
        hf_weight=hf_refit_weight,
    )

    after_inner_im = replay_wet_hybrid((w, h), ops_final, sheet=sheet, edge_soft_gate=edge_soft_gate)
    after_in_np = np.asarray(after_inner_im, dtype=np.float32)
    a_diff = t_f32 - after_in_np
    after_in_mae = float(np.abs(a_diff).mean())
    after_in_rmse = float(np.sqrt((a_diff * a_diff).mean()))
    after_hf = compute_hf_metrics(src_rgb, np.asarray(after_inner_im, dtype=np.uint8))

    if any(v > 0 for v in border_crop):
        ops_final[0] = {
            **ops_final[0],
            "border_crop": [int(bl), int(bt), int(br), int(bb)],
            "border_rgb": border_rgb,
        }

    final_im = replay_wet_hybrid((w_full, h_full), ops_final, sheet=sheet, edge_soft_gate=edge_soft_gate)
    final_np = np.asarray(final_im, dtype=np.float32)
    f_diff = full_rgb.astype(np.float32) - final_np
    final_mae = float(np.abs(f_diff).mean())
    final_rmse = float(np.sqrt((f_diff * f_diff).mean()))
    zones_mae = compute_zone_maes(full_rgb, final_np)

    out_ops_path = out_dir / "operations_refined.json"
    out_ops_path.write_text(json.dumps(ops_final, indent=2), encoding="utf-8")
    final_im.save(out_dir / "refined_preview.png")

    verify_im = replay_wet_hybrid(
        (w_full, h_full),
        json.loads(out_ops_path.read_text(encoding="utf-8")),
        sheet=sheet,
        edge_soft_gate=edge_soft_gate,
    )
    replay_max_diff = int(
        np.abs(np.asarray(verify_im, dtype=np.int16) - np.asarray(final_im, dtype=np.int16)).max()
    )

    report = {
        "source": str(src_path),
        "base_ops_path": str(ops_path),
        "base_ops": len(orig_ops),
        "added_ops": {
            "roi_fine": roi_fine_added,
            "roi_ribbon": roi_micro_added,
            "dark_accent": dark_added,
            "bright_spark": bright_added,
            "total_added": roi_fine_added + roi_micro_added + dark_added + bright_added,
        },
        "hotspot_rois": [list(r) for r in rois],
        "final_ops": len(ops_final),
        "before_interior_mae": round(before_in_mae, 3),
        "after_interior_mae": round(after_in_mae, 3),
        "before_interior_rmse": round(before_in_rmse, 3),
        "after_interior_rmse": round(after_in_rmse, 3),
        "final_mae": round(final_mae, 3),
        "final_rmse": round(final_rmse, 3),
        "zones": zones_mae,
        "before_hf": before_hf,
        "after_hf": after_hf,
        "refit": refit_stats,
        "replay_max_diff": replay_max_diff,
        "seconds": round(perf_counter() - t0, 2),
    }
    (out_dir / "refine_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
