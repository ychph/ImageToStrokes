"""Architecture C v4: Impasto Oil & Dry-Media Pastel Flow Engine.

Upgrades Arch C v3 by transferring every proven Arch B-Hybrid win tailored to
dry-media (pastel/chalk) and opaque impasto (oil/gouache) artworks:
1. Conservative museum-border crop & re-attach (zero ops wasted on borders).
2. Seamless 22x14 underpainting wash_mesh with canvas/paper relief.
3. Coarse opaque impasto/pastel UV-ribbon strokes (Physical Brush v2.5:
   explicit pressure curve + low water_load + high concentration).
4. Dual-tone curved directional stroke clusters (``hatch_cluster``) for
   high-density pastel cross-hatching & oil light/shadow ridges.
5. Mid & fine dry-flow UV-ribbon strokes with image-adaptive pressure &
   chalk/impasto tooth interaction + anti-blur scoring.
6. High-coherence structural dark/bright Bezier accents (``sable_line`` / ``scratch_line``).
7. Exact analytic-gradient Global Refit with HF + Phase-Invariant Statistical
   Texture Loss + Prune-and-Regrow closed loop (strict ``replay_max_diff == 0``).
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from PIL import Image

from canvas_analysis import _gauss_blur_f32, compute_detail_weight_map, scan_canvas_texture
from dry_flow_pipeline import _trace_flow_points, compute_tangent_flow
from paper import sheet_from_scan
from wet_hybrid_b.metrics import compute_hf_metrics, full_grad_mag, local_texture_std, patch_grad_mag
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
    build_hatch_cluster_candidates,
    extract_bezier_line_candidates,
    solve_dual_hatch_antiblur,
    solve_single_op_antiblur,
)
from wet_wash_d import (
    _allocate_grid_quotas,
    _extract_contour_polygons,
    _make_soft_sheet,
    build_wash_mesh,
    compute_local_granulation_map,
    compute_soft_edge_gate,
    detect_conservative_border,
)


def _slice_grad(grad_patch: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    l, t, r, b = box
    if r - l < 2 or b - t < 2:
        return None
    return grad_patch[t : b - 1, l : r - 1]


def _sample_dry_impasto_profile(
    stage: str,
    grain_factor: float,
    coherence_val: float,
    rng: np.random.Generator,
) -> dict:
    """Image-adaptive Physical Brush v2.5 profile for dry pastel vs opaque impasto oil."""
    gf = float(np.clip(grain_factor, 0.0, 1.0))
    coh = float(np.clip(coherence_val, 0.0, 1.0))
    # High grain_factor leans chalk/pastel (more dry tooth skip); low-mid leans opaque impasto
    is_chalky = gf > 0.58

    if stage == "coarse":
        p0 = float(rng.uniform(0.90, 1.18))
        p1 = float(rng.uniform(0.95, 1.22))
        p2 = float(rng.uniform(0.45, 0.78))
        water = float(rng.uniform(0.06, 0.16))
        conc = float(np.clip((0.76 if is_chalky else 0.90) + rng.uniform(-0.08, 0.08), 0.55, 0.98))
        dep = float(np.clip((0.42 if is_chalky else 0.25) * max(0.30, gf), 0.08, 0.55))
    elif stage == "mid":
        p0 = float(rng.uniform(0.72, 1.10))
        p1 = float(rng.uniform(0.82, 1.15))
        p2 = float(rng.uniform(0.22, 0.52))
        water = float(rng.uniform(0.05, 0.14))
        conc = float(np.clip((0.62 if is_chalky else 0.86) + rng.uniform(-0.10, 0.10), 0.38, 0.98))
        dep = float(np.clip((0.68 if is_chalky else 0.38) * max(0.30, gf), 0.12, 0.78))
    else:  # fine / regrow
        # High coherence -> crisp press-in & flick; low coherence -> short stipple-like drag
        if coh > 0.45:
            p0, p1, p2 = float(rng.uniform(0.85, 1.15)), float(rng.uniform(0.80, 1.05)), float(rng.uniform(0.18, 0.38))
        else:
            p0, p1, p2 = float(rng.uniform(0.55, 0.90)), float(rng.uniform(0.88, 1.12)), float(rng.uniform(0.25, 0.50))
        water = float(rng.uniform(0.04, 0.12))
        conc = float(np.clip((0.58 if is_chalky else 0.88) + rng.uniform(-0.12, 0.10), 0.35, 0.98))
        dep = float(np.clip((0.72 if is_chalky else 0.40) * max(0.30, gf), 0.15, 0.82))

    return {
        "pressure": [round(p0, 2), round(p1, 2), round(p2, 2)],
        "water_load": round(water, 2),
        "wetness": round(water, 2),
        "concentration": round(conc, 2),
        "depletion": round(dep, 2),
        "edge_darkening": 0.04,
    }


def run_dry_flow_v4(
    src_path: Path,
    out_dir: Path,
    *,
    budget: int = 460,
    refit_steps: int = 42,
    hf_refit_weight: float = 0.08,
    tex_refit_weight: float = 1.5,
    regrow_rounds: int = 1,
    regrow_frac: float = 0.14,
    seed: int = 7,
) -> dict:
    """Run Architecture C v4 (Impasto Oil & Dry-Media Pastel Flow Engine)."""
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
    side = min(w, h)
    side_scale = max(0.55, min(2.5, side / 380.0))
    t_f32 = src_rgb.astype(np.float32)
    rng = np.random.default_rng(seed + 42)

    tex_scan = scan_canvas_texture(src_rgb, extract_tile=True)
    grain_sigma = float(tex_scan["grain_sigma"])
    grain_factor = float(np.clip((grain_sigma - 1.2) / 6.0, 0.0, 1.0))
    sheet = sheet_from_scan(tex_scan, (w, h), seed=seed)
    if sheet is None:
        sheet = _make_soft_sheet((w, h), tone=tex_scan["estimated_profile"]["tone"], seed=seed)

    smooth_s = float(np.clip(1.2 + grain_sigma / 8.0, 1.3, 2.8))
    target_smooth = np.stack([_gauss_blur_f32(t_f32[:, :, ch], smooth_s) for ch in range(3)], axis=2)

    edge_soft_gate = compute_soft_edge_gate(src_rgb)
    detail_wm = compute_detail_weight_map(src_rgb, grain_sigma=grain_sigma)
    wm_norm = detail_wm / max(1e-3, float(detail_wm.mean()))
    wm_soft = (0.68 + 0.55 * np.clip(wm_norm, 0.0, 2.2)).astype(np.float32)
    local_gran = compute_local_granulation_map(src_rgb)
    tx, ty, coherence, edge_norm = compute_tangent_flow(src_rgb, smooth_sigma=smooth_s, tensor_sigma=4.6)

    target_grad_patch = patch_grad_mag(t_f32)
    target_grad_hw = full_grad_mag(t_f32)

    # --- Stage 0: Seamless 22x14 Underpainting Wash Mesh + Adaptive Canvas/Chalk Relief (1 op) ---
    _raw_base, mesh_op = build_wash_mesh(src_rgb, grid_w=22, grid_h=14)
    chalk_boost = 0.40 * float(np.clip((grain_sigma - 10.0) / 14.0, 0.0, 1.0))
    paper_relief = round(min(1.15, 0.55 * grain_factor + chalk_boost), 3)
    if paper_relief > 0.01:
        mesh_op = {**mesh_op, "paper_relief": paper_relief}
    base_im = render_wash_mesh_with_paper((w, h), mesh_op, sheet=sheet)
    ops: list[dict] = [mesh_op]
    canvas = np.asarray(base_im, dtype=np.float32)
    base_mae = float(np.abs(t_f32 - canvas).mean())

    # Budget allocation across impasto/dry-media stages
    paint_pool = max(120, budget - 1)
    n_coarse = max(22, int(round(paint_pool * 0.16)))
    n_block = max(32, int(round(paint_pool * 0.18)))
    n_cluster = max(36, int(round(paint_pool * 0.26)))
    n_mid = max(28, int(round(paint_pool * 0.16)))
    n_sable = max(12, int(round(paint_pool * 0.06)))
    n_scratch = max(10, int(round(paint_pool * 0.05)))
    n_fine = max(22, paint_pool - n_coarse - n_block - n_cluster - n_mid - n_sable - n_scratch)

    def _run_ribbon_stage(
        st_name: str,
        st_budget: int,
        base_w: float,
        half_steps: int,
        step_len: float,
        col_stop: float,
        bristles_range: tuple[int, int],
        alpha_grid: tuple[int, ...],
        lambda_hf: float,
    ) -> int:
        added = 0
        c_grad = full_grad_mag(canvas)
        miss_hf = np.maximum(0.0, target_grad_hw - c_grad)
        energy = 0.72 * np.abs(t_f32 - canvas).mean(axis=2) * wm_soft + (0.65 if st_name == "coarse" else 0.95) * miss_hf
        plan = _allocate_grid_quotas(energy, 3, 4, st_budget, floor_frac=0.30, power=1.28)
        for gr, gc, x0, y0, x1, y1, quota in plan:
            cw = x1 - x0
            for _ in range(quota):
                err_c = np.abs(target_smooth[y0:y1, x0:x1] - canvas[y0:y1, x0:x1]).mean(axis=2) * wm_soft[y0:y1, x0:x1]
                flat = err_c.ravel()
                p86 = float(np.percentile(flat, 86))
                hot = np.flatnonzero(flat >= max(1.5, p86))
                if len(hot) == 0:
                    break
                chosen = rng.choice(hot, size=min(8, len(hot)), replace=False)
                pre = []
                for idx_px in chosen:
                    cy = y0 + int(idx_px // cw)
                    cx = x0 + int(idx_px % cw)
                    pts = _trace_flow_points(
                        cx, cy, tx, ty, target_smooth,
                        half_steps=half_steps, step_len=step_len, color_stop_thresh=col_stop,
                    )
                    if len(pts) < 2:
                        continue
                    pxs = np.clip(np.rint([p[0] for p in pts]).astype(int), 0, w - 1)
                    pys = np.clip(np.rint([p[1] for p in pts]).astype(int), 0, h - 1)
                    ce = float(np.abs(t_f32[pys, pxs] - canvas[pys, pxs]).mean())
                    pre.append((ce, cx, cy, pts))
                pre.sort(key=lambda x: -x[0])

                best_op = None
                best_sc = 1e-2
                best_pack = None
                for _ce, cx, cy, pts in pre[:3]:
                    wv = base_w * float(rng.uniform(0.78, 1.24))
                    brist = int(rng.integers(bristles_range[0], bristles_range[1] + 1))
                    phys = _sample_dry_impasto_profile(st_name, grain_factor, float(coherence[cy, cx]), rng)
                    probe = {
                        "kind": "micro_dab",
                        "layer": 2 if st_name == "coarse" else (3 if st_name == "mid" else 4),
                        "stage": st_name,
                        "grid_cell": [gr, gc],
                        "points": pts,
                        "width": round(wv, 2),
                        "bristles": brist,
                        **phys,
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
                        alpha_grid=alpha_grid,
                        weight_sub=detail_wm[t:b, l:r],
                        target_grad_sub=_slice_grad(target_grad_patch, box),
                        lambda_hf=lambda_hf,
                    )
                    if sc > best_sc:
                        best_sc = sc
                        best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                        best_pack = (box, u)
                if best_op is not None and best_pack is not None:
                    composite_hybrid_op_inplace(canvas, best_pack[0], best_pack[1], None, best_op)
                    ops.append(best_op)
                    added += 1
        return added

    # --- Stage 1: Coarse Directional Impasto / Pastel Ribbons ---
    coarse_added = _run_ribbon_stage(
        "coarse", n_coarse,
        base_w=max(11.0, side * 0.036), half_steps=4, step_len=max(4.0, side * 0.014),
        col_stop=54.0, bristles_range=(5, 8), alpha_grid=(110, 168, 222, 255), lambda_hf=0.35,
    )

    # --- Stage 1B: Mid-Scale Crisp Impasto / Chalk Mass Block-In (fine_shape) ---
    block_added = 0
    block_energy = 0.75 * np.abs(t_f32 - canvas).mean(axis=2) * wm_soft + 0.70 * np.maximum(
        0.0, target_grad_hw - full_grad_mag(canvas)
    )
    block_plan = _allocate_grid_quotas(block_energy, 3, 4, n_block, floor_frac=0.30, power=1.25)
    for gr, gc, x0, y0, x1, y1, quota in block_plan:
        for step_b in range(quota):
            res_rgb = t_f32 - canvas
            cell_e = np.abs(res_rgb[y0:y1, x0:x1]).mean(axis=2) * wm_soft[y0:y1, x0:x1]
            sm_e = cv.GaussianBlur(cell_e, (0, 0), 2.0)
            ly, lx = map(int, np.unravel_index(int(np.argmax(sm_e)), sm_e.shape))
            fcy, fcx = y0 + ly, x0 + lx
            half = int(round((44 if step_b < quota // 2 else 28) * side_scale))
            roi = (max(0, fcx - half), max(0, fcy - half), min(w, fcx + half), min(h, fcy + half))
            polys = _extract_contour_polygons(
                res_rgb,
                scale=(3.2 if step_b < quota // 2 else 1.75) * side_scale,
                percentiles=(78, 88),
                roi=roi,
                max_polys=8,
                min_area=3.0,
            )
            best_op = None
            best_sc = 1e-2
            best_pack = None
            for pts in polys:
                arr_p = np.asarray(pts, dtype=np.int32)
                px0, py0 = int(np.clip(arr_p[:, 0].min(), 0, w - 1)), int(np.clip(arr_p[:, 1].min(), 0, h - 1))
                px1, py1 = int(np.clip(arr_p[:, 0].max() + 1, px0 + 1, w)), int(np.clip(arr_p[:, 1].max() + 1, py0 + 1, h))
                g_loc = round(float(np.clip(local_gran[py0:py1, px0:px1].mean() * 0.55 * grain_factor, 0.0, 0.65)), 3)
                probe = {
                    "kind": "fine_shape",
                    "layer": 2,
                    "stage": "impasto_block",
                    "grid_cell": [gr, gc],
                    "points": pts,
                    "sigma_tight": 0.42,
                    "sigma_wide": 0.42,
                    "tooth_mix": round(0.18 * max(0.25, grain_factor), 3),
                    "granulation": g_loc,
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
                    alpha_grid=(96, 156, 212, 252),
                    weight_sub=detail_wm[t:b, l:r],
                    target_grad_sub=_slice_grad(target_grad_patch, box),
                    lambda_hf=0.35,
                )
                area_norm = max(1.0, float(u.sum())) ** 0.07
                if sc / area_norm > best_sc:
                    best_sc = sc / area_norm
                    best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                    best_pack = (box, u)
            if best_op is not None and best_pack is not None:
                composite_hybrid_op_inplace(canvas, best_pack[0], best_pack[1], None, best_op)
                ops.append(best_op)
                block_added += 1

    # --- Stage 2: Dual-Tone Curved Directional Stroke Clusters (Impasto Ridges / Pastel Hatch) ---
    cluster_added = 0
    c_grad = full_grad_mag(canvas)
    miss_hf = np.maximum(0.0, target_grad_hw - c_grad)
    cluster_energy = 0.65 * np.abs(t_f32 - canvas).mean(axis=2) * wm_soft + 1.15 * miss_hf
    cluster_plan = _allocate_grid_quotas(cluster_energy, 3, 4, n_cluster, floor_frac=0.30, power=1.28)
    seed_ctr = seed * 1000 + 31
    for gr, gc, x0, y0, x1, y1, quota in cluster_plan:
        cw = x1 - x0
        for _ in range(quota):
            res_rgb = t_f32 - canvas
            res_lum = res_rgb.mean(axis=2)
            cell_e = np.abs(res_rgb[y0:y1, x0:x1]).mean(axis=2) * wm_soft[y0:y1, x0:x1]
            flat = cell_e.ravel()
            p85 = float(np.percentile(flat, 85))
            hot = np.flatnonzero(flat >= max(2.0, p85))
            if len(hot) == 0:
                break
            chosen = rng.choice(hot, size=min(4, len(hot)), replace=False)
            best_op = None
            best_sc = 1e-2
            best_pack = None
            for idx_px in chosen:
                cy = y0 + int(idx_px // cw)
                cx = x0 + int(idx_px % cw)
                for sign in (-1.0, 1.0):
                    cands = build_hatch_cluster_candidates(
                        cx, cy, res_lum, tx, ty, edge_soft_gate, sign=sign, rng=rng, target_rgb=t_f32
                    )
                    for mode, items_c, groups in cands:
                        if len(items_c) < 6:
                            continue
                        seed_ctr += 1
                        gx0, gy0 = max(0, cx - 18), max(0, cy - 18)
                        gx1, gy1 = min(w, cx + 18), min(h, cy + 18)
                        g_loc = round(float(np.clip(local_gran[gy0:gy1, gx0:gx1].mean() * 0.8 * grain_factor, 0.0, 0.7)), 3)
                        probe = {
                            "kind": "hatch_cluster",
                            "layer": 2,
                            "grid_cell": [gr, gc],
                            "mode": mode,
                            "items": items_c,
                            "groups": groups,
                            "seed": seed_ctr & 0xFFFF,
                            "tooth_mix": round(0.42 * max(0.30, grain_factor), 3),
                            "granulation": g_loc,
                            "alpha": 255,
                            "rgb": [128, 128, 128],
                            "rgb2": [128, 128, 128],
                            "blend": "normal",
                        }
                        box, u0, u1 = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
                        l, t, r, b = box
                        if r <= l or b <= t or u1 is None:
                            continue
                        sc, opt_bl, c0, c1, opt_a = solve_dual_hatch_antiblur(
                            canvas[t:b, l:r],
                            t_f32[t:b, l:r],
                            u0,
                            u1,
                            blends=("normal", "multiply", "screen"),
                            alpha_grid=(64, 118, 176, 232),
                            weight_sub=detail_wm[t:b, l:r],
                            target_grad_sub=_slice_grad(target_grad_patch, box),
                            lambda_hf=0.50,
                        )
                        area_norm = max(1.0, float((u0 + u1).sum())) ** 0.08
                        if sc / area_norm > best_sc:
                            best_sc = sc / area_norm
                            best_op = {**probe, "blend": opt_bl, "rgb": c0, "rgb2": c1, "alpha": opt_a}
                            best_pack = (box, u0, u1)
            if best_op is not None and best_pack is not None:
                composite_hybrid_op_inplace(canvas, best_pack[0], best_pack[1], best_pack[2], best_op)
                ops.append(best_op)
                cluster_added += 1

    # --- Stage 3: Mid Dry-Flow Ribbons ---
    mid_added = _run_ribbon_stage(
        "mid", n_mid,
        base_w=max(5.2, side * 0.017), half_steps=3, step_len=max(2.6, side * 0.0085),
        col_stop=42.0, bristles_range=(4, 6), alpha_grid=(86, 148, 204, 248), lambda_hf=0.45,
    )

    # --- Stage 4: Structural Dark/Bright Bezier Contour Accents (2x Supersampled) ---
    sable_added = 0
    for st in extract_bezier_line_candidates(src_rgb, canvas, polarity="dark", detail_wm=detail_wm, max_candidates=90):
        if sable_added >= n_sable:
            break
        probe = {
            "kind": "sable_line", "layer": 3, "arcs": st["arcs"],
            "tooth_mix": 0.14, "granulation": 0.12, "alpha": 255, "rgb": st["rgb"], "blend": "multiply",
        }
        box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
        l, t, r, b = box
        if r <= l or b <= t:
            continue
        sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
            canvas[t:b, l:r], t_f32[t:b, l:r], u,
            blends=("multiply", "normal"), alpha_grid=(72, 132, 192, 240),
            weight_sub=detail_wm[t:b, l:r], target_grad_sub=_slice_grad(target_grad_patch, box), lambda_hf=0.45,
        )
        if sc > 1e-2:
            op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
            composite_hybrid_op_inplace(canvas, box, u, None, op)
            ops.append(op)
            sable_added += 1

    scratch_added = 0
    for st in extract_bezier_line_candidates(src_rgb, canvas, polarity="bright", detail_wm=detail_wm, max_candidates=80):
        if scratch_added >= n_scratch:
            break
        probe = {
            "kind": "scratch_line", "layer": 3, "arcs": st["arcs"],
            "tooth_mix": 0.12, "granulation": 0.10, "alpha": 255, "rgb": st["rgb"], "blend": "screen",
        }
        box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
        l, t, r, b = box
        if r <= l or b <= t:
            continue
        sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
            canvas[t:b, l:r], t_f32[t:b, l:r], u,
            blends=("screen", "normal"), alpha_grid=(72, 132, 192, 240),
            weight_sub=detail_wm[t:b, l:r], target_grad_sub=_slice_grad(target_grad_patch, box), lambda_hf=0.45,
        )
        if sc > 1e-2:
            op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
            composite_hybrid_op_inplace(canvas, box, u, None, op)
            ops.append(op)
            scratch_added += 1

    # --- Stage 5: Fine Impasto / Chalk Ribbons ---
    fine_added = _run_ribbon_stage(
        "fine", n_fine,
        base_w=max(2.4, side * 0.008), half_steps=3, step_len=max(1.8, side * 0.0055),
        col_stop=34.0, bristles_range=(2, 4), alpha_grid=(64, 128, 192, 245), lambda_hf=0.48,
    )

    # Compact to budget + HF & Phase-Invariant Statistical Texture Global Refit
    ops_compact, pruned_cnt = compact_hybrid_ops_by_gain(
        (w, h), ops, src_rgb, sheet=sheet, edge_soft_gate=edge_soft_gate, max_ops=budget
    )
    ops_final, refit_stats = refit_wet_hybrid_ops(
        (w, h), ops_compact, src_rgb,
        sheet=sheet, edge_soft_gate=edge_soft_gate, weight_map=detail_wm,
        steps=refit_steps, hf_weight=hf_refit_weight, tex_weight=tex_refit_weight,
    )

    # --- Stage 6: Prune-and-Regrow Closed Loop ---
    regrow_added_total = 0
    for r_i in range(max(0, int(regrow_rounds))):
        ops_kept, n_dropped = prune_low_value_ops(
            (w, h), ops_final, src_rgb, sheet=sheet, edge_soft_gate=edge_soft_gate, prune_frac=regrow_frac
        )
        if n_dropped < 4:
            break
        cur_im = replay_wet_hybrid((w, h), ops_kept, sheet=sheet, edge_soft_gate=edge_soft_gate)
        cur_canvas = np.asarray(cur_im, dtype=np.float32)
        added_r = 0
        for _ in range(n_dropped):
            err_r = np.abs(t_f32 - cur_canvas).mean(axis=2) * wm_soft
            flat = err_r.ravel()
            p92 = float(np.percentile(flat, 92))
            hot = np.flatnonzero(flat >= max(2.5, p92))
            if len(hot) == 0:
                break
            chosen = rng.choice(hot, size=min(8, len(hot)), replace=False)
            best_op = None
            best_sc = 1e-2
            best_pack = None
            for idx_px in chosen:
                cy, cx = int(idx_px // w), int(idx_px % w)
                pts = _trace_flow_points(
                    cx, cy, tx, ty, target_smooth,
                    half_steps=int(rng.integers(2, 4)), step_len=float(rng.uniform(1.8, 3.2)) * side_scale,
                    color_stop_thresh=34.0,
                )
                if len(pts) < 2:
                    continue
                wv = float(rng.uniform(1.8, 4.2)) * side_scale
                phys = _sample_dry_impasto_profile("fine", grain_factor, float(coherence[cy, cx]), rng)
                probe = {
                    "kind": "micro_dab", "layer": 4, "stage": f"regrow_{r_i + 1}",
                    "points": pts, "width": round(wv, 2), "bristles": int(rng.integers(2, 5)),
                    **phys, "alpha": 255, "rgb": [128, 128, 128], "blend": "normal",
                }
                box, u, _ = render_hybrid_op_masks((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
                l, t, r, b = box
                if r <= l or b <= t:
                    continue
                sc, opt_bl, opt_rgb, opt_a = solve_single_op_antiblur(
                    cur_canvas[t:b, l:r], t_f32[t:b, l:r], u,
                    blends=("normal", "multiply", "screen"), alpha_grid=(72, 136, 198, 248),
                    weight_sub=detail_wm[t:b, l:r], target_grad_sub=_slice_grad(target_grad_patch, box), lambda_hf=0.45,
                )
                if sc > best_sc:
                    best_sc = sc
                    best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                    best_pack = (box, u)
            if best_op is not None and best_pack is not None:
                composite_hybrid_op_inplace(cur_canvas, best_pack[0], best_pack[1], None, best_op)
                ops_kept.append(best_op)
                added_r += 1
        if added_r > 0:
            ops_cand, refit_r = refit_wet_hybrid_ops(
                (w, h), ops_kept, src_rgb,
                sheet=sheet, edge_soft_gate=edge_soft_gate, weight_map=detail_wm,
                steps=max(24, refit_steps - 10), hf_weight=hf_refit_weight, tex_weight=tex_refit_weight,
            )
            ops_final = ops_cand
            refit_stats = refit_r
            regrow_added_total += added_r

    # Attach conservative border metadata for exact full-canvas deterministic replay
    ops_save = [dict(op) for op in ops_final]
    if any(v > 0 for v in border_crop):
        ops_save[0] = {**ops_save[0], "border_crop": [int(bl), int(bt), int(br), int(bb)], "border_rgb": [int(c) for c in border_rgb]}

    final_im = replay_wet_hybrid((w_full, h_full), ops_save, sheet=sheet, edge_soft_gate=edge_soft_gate)
    (out_dir / "operations.json").write_text(json.dumps(ops_save, indent=2), encoding="utf-8")
    ops_rt = json.loads((out_dir / "operations.json").read_text(encoding="utf-8"))
    replay_im = replay_wet_hybrid((w_full, h_full), ops_rt, sheet=sheet, edge_soft_gate=edge_soft_gate)
    replay_max_diff = int(np.abs(np.asarray(final_im, dtype=np.int16) - np.asarray(replay_im, dtype=np.int16)).max())

    final_np = np.asarray(final_im, dtype=np.float32)
    diff = full_rgb.astype(np.float32) - final_np
    full_mae = float(np.abs(diff).mean())
    full_rmse = float(np.sqrt((diff * diff).mean()))
    in_u8 = np.asarray(final_im, dtype=np.uint8)[bt : h_full - bb, bl : w_full - br] if any(v > 0 for v in border_crop) else np.asarray(final_im, dtype=np.uint8)
    in_mae = float(np.abs(t_f32 - in_u8.astype(np.float32)).mean())
    hf_in = compute_hf_metrics(src_rgb, in_u8)
    tgt_tex = local_texture_std(t_f32 / 255.0)
    pred_tex = local_texture_std(in_u8.astype(np.float32) / 255.0)
    tex_rmse = float(np.sqrt(((pred_tex - tgt_tex) ** 2).mean())) * 255.0

    final_im.save(out_dir / "preview.png")
    base_im.save(out_dir / "paper_base.png")
    report = {
        "source": str(src_path),
        "arch": "C_dry_flow_v4",
        "size": [w_full, h_full],
        "border_crop": [int(bl), int(bt), int(br), int(bb)],
        "ops": len(ops_save),
        "stages": {
            "coarse": coarse_added,
            "impasto_block": block_added,
            "cluster": cluster_added,
            "mid": mid_added,
            "sable": sable_added,
            "scratch": scratch_added,
            "fine": fine_added,
            "regrow_added": regrow_added_total,
            "pruned": pruned_cnt,
        },
        "base_mae": round(base_mae, 3),
        "final_mae": round(full_mae, 3),
        "interior_mae": round(in_mae, 3),
        "final_rmse": round(full_rmse, 3),
        "tex_std_rmse": round(tex_rmse, 3),
        "hf_metrics_interior": hf_in,
        "refit": refit_stats,
        "replay_max_diff": replay_max_diff,
        "seconds": round(perf_counter() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
