"""Closed-form solvers and candidate generators for Arch B-Hybrid layers."""

from __future__ import annotations

import math

import cv2 as cv
import numpy as np
from PIL import Image

from vector_lineart import trace_variable_bezier_strokes
from wet_hybrid_b.metrics import anti_blur_score, patch_grad_mag
from wet_hybrid_b.primitives import spatial_grad_weights
from wet_wash_d import _trace_flow_points


def solve_single_op_antiblur(
    canvas_sub: np.ndarray,
    target_sub: np.ndarray,
    unit_a: np.ndarray,
    *,
    blends: tuple[str, ...] = ("normal", "multiply", "screen"),
    alpha_grid: tuple[int, ...] = (56, 96, 144, 196),
    weight_sub: np.ndarray | None = None,
    target_grad_sub: np.ndarray | None = None,
    lambda_hf: float = 0.0,
) -> tuple[float, str, list[int], int]:
    """Closed-form optimal (blend, rgb, alpha) scored with anti-blur HF term."""
    m = unit_a
    if float((m * m).sum()) < 0.45:
        return 0.0, blends[0], [128, 128, 128], alpha_grid[0]
    delta = target_sub - canvas_sub
    w_pix = weight_sub[:, :, None] if weight_sub is not None else 1.0
    old_grad = patch_grad_mag(canvas_sub) if (lambda_hf > 0.0 and target_grad_sub is not None) else None

    best_score = 0.0
    best_blend = blends[0]
    best_rgb = [128, 128, 128]
    best_a = alpha_grid[0]

    for blend in blends:
        for a_int in alpha_grid:
            k = a_int / 255.0
            a = np.clip(m * k, 0.0, 1.0)
            a3 = a[:, :, None]
            if blend == "km_glaze":
                sub_s = np.maximum(1.0, canvas_sub)
                tgt_s = np.maximum(1.0, target_sub)
                log_sub = np.log(sub_s)
                log_tgt = np.log(tgt_s)
                den = float((w_pix * a3 * a3).sum())
                if den < 0.25:
                    continue
                num = (w_pix * a3 * (log_tgt - (1.0 - a3) * log_sub)).sum(axis=(0, 1))
                c = np.clip(np.rint(np.exp(np.clip(num / den, 0.0, math.log(255.0)))), 1.0, 255.0)
                new_sub = np.clip(
                    np.exp((1.0 - a3) * log_sub + a3 * np.log(c[None, None, :])), 0.0, 255.0
                )
                eff = new_sub - canvas_sub
            elif blend == "multiply":
                base_u = a3 * (canvas_sub / 255.0)
                den = (w_pix * base_u * base_u).sum(axis=(0, 1))
                if float(den.max()) < 0.25:
                    continue
                du = (w_pix * delta * base_u).sum(axis=(0, 1))
                c = np.clip(np.rint(255.0 + du / np.maximum(1e-3, den)), 0.0, 255.0)
                eff = base_u * (c[None, None, :] - 255.0)
            elif blend == "screen":
                base_u = a3 * (1.0 - canvas_sub / 255.0)
                den = (w_pix * base_u * base_u).sum(axis=(0, 1))
                if float(den.max()) < 0.25:
                    continue
                du = (w_pix * delta * base_u).sum(axis=(0, 1))
                c = np.clip(np.rint(du / np.maximum(1e-3, den)), 0.0, 255.0)
                eff = base_u * c[None, None, :]
            else:
                den = float((w_pix * a3 * a3).sum())
                if den < 0.25:
                    continue
                num = (w_pix * a3 * (delta + a3 * canvas_sub)).sum(axis=(0, 1))
                c = np.clip(np.rint(num / den), 0.0, 255.0)
                eff = a3 * (c[None, None, :] - canvas_sub)

            pix_gain = float((w_pix * eff * (2.0 * delta - eff)).sum())
            score = anti_blur_score(
                pix_gain,
                canvas_sub,
                canvas_sub + eff,
                target_grad_sub,
                lambda_hf=lambda_hf,
                old_grad_sub=old_grad,
            )
            if score > best_score:
                best_score = score
                best_blend = blend
                best_rgb = c.astype(int).tolist()
                best_a = int(a_int)
    return best_score, best_blend, best_rgb, best_a


def solve_two_tone_granulation(
    canvas_sub: np.ndarray,
    target_sub: np.ndarray,
    u_v: np.ndarray,
    u_p: np.ndarray,
    *,
    box: tuple[int, int, int, int] | None = None,
    gran_strength: float = 0.45,
    blends: tuple[str, ...] = ("normal", "multiply", "screen"),
    alpha_grid: tuple[int, ...] = (56, 100, 148, 204),
    target_grad_sub: np.ndarray | None = None,
    lambda_hf: float = 0.30,
) -> tuple[float, str, list[int], list[int], float | None, list[int], int]:
    """Closed-form 3x3 least-squares for (rgb_valley, rgb_peak, rgb_grad) + HF split."""
    u_tot = u_v + u_p
    if float((u_tot * u_tot).sum()) < 0.5:
        return 0.0, blends[0], [128, 128, 128], [128, 128, 128], None, [0, 0, 0], alpha_grid[0]

    delta = target_sub - canvas_sub
    old_grad = patch_grad_mag(canvas_sub) if (lambda_hf > 0.0 and target_grad_sub is not None) else None

    # Estimate dominant spatial residual gradient angle inside mask
    grad_angle: float | None = None
    u_g: np.ndarray | None = None
    if box is not None and u_tot.shape[0] >= 4 and u_tot.shape[1] >= 4:
        res_l = delta.mean(axis=2)
        gy, gx = np.gradient(cv.GaussianBlur(res_l, (0, 0), 1.5))
        mx = float((u_tot * gx).sum())
        my = float((u_tot * gy).sum())
        if math.hypot(mx, my) > 1e-2:
            grad_angle = round(math.atan2(my, mx), 3)
            u_g = spatial_grad_weights(u_tot, box, grad_angle)

    # Local target HF spread inside active mask for mean-preserving granulation separation
    active = u_tot > 0.25
    local_spread = np.zeros(3, dtype=np.float32)
    if int(active.sum()) >= 16 and gran_strength > 0.05:
        t_sm = cv.GaussianBlur(target_sub, (0, 0), 2.2)
        hp = target_sub[active] - t_sm[active]
        q75 = np.percentile(hp, 78, axis=0)
        q25 = np.percentile(hp, 22, axis=0)
        local_spread = np.clip(0.5 * (q75 - q25) * float(gran_strength), 0.0, 20.0).astype(np.float32)

    sv_sum = float(u_v.sum())
    sp_sum = float(u_p.sum())
    w_v_mean = sv_sum / max(1e-5, sv_sum + sp_sum)
    w_p_mean = 1.0 - w_v_mean

    best_score = 0.0
    best_blend = blends[0]
    best_rv = [128, 128, 128]
    best_rp = [128, 128, 128]
    best_rg = [0, 0, 0]
    best_a = alpha_grid[0]

    for blend in blends:
        for a_int in alpha_grid:
            k = a_int / 255.0
            av = (u_v * k)[:, :, None]
            ap = (u_p * k)[:, :, None]
            a = av + ap
            ag = (u_g * k)[:, :, None] if u_g is not None else None

            if blend == "km_glaze":
                sub_s = np.maximum(1.0, canvas_sub)
                tgt_s = np.maximum(1.0, target_sub)
                log_sub = np.log(sub_s)
                log_tgt = np.log(tgt_s)
                den = float((w_pix * a3 * a3).sum())
                if den < 0.25:
                    continue
                num = (w_pix * a3 * (log_tgt - (1.0 - a3) * log_sub)).sum(axis=(0, 1))
                c = np.clip(np.rint(np.exp(np.clip(num / den, 0.0, math.log(255.0)))), 1.0, 255.0)
                new_sub = np.clip(
                    np.exp((1.0 - a3) * log_sub + a3 * np.log(c[None, None, :])), 0.0, 255.0
                )
                eff = new_sub - canvas_sub
            elif blend == "multiply":
                scale_i = canvas_sub / 255.0
                x1, x2 = av * scale_i, ap * scale_i
                x3 = ag * scale_i if ag is not None else None
                y = delta + a * canvas_sub
            elif blend == "screen":
                scale_i = 1.0 - canvas_sub / 255.0
                x1, x2 = av * scale_i, ap * scale_i
                x3 = ag * scale_i if ag is not None else None
                y = delta
            else:
                x1, x2 = av, ap
                x3 = ag
                y = delta + a * canvas_sub

            a11 = (x1 * x1).sum(axis=(0, 1)) + 1e-2
            a12 = (x1 * x2).sum(axis=(0, 1))
            a22 = (x2 * x2).sum(axis=(0, 1)) + 1e-2
            b1 = (x1 * y).sum(axis=(0, 1))
            b2 = (x2 * y).sum(axis=(0, 1))

            cg_f = np.zeros(3, dtype=np.float32)
            if x3 is not None:
                a13 = (x1 * x3).sum(axis=(0, 1))
                a23 = (x2 * x3).sum(axis=(0, 1))
                a33 = (x3 * x3).sum(axis=(0, 1)) + 2.5e-1
                b3 = (x3 * y).sum(axis=(0, 1))
                a11_3 = np.broadcast_to(a11, (3,))
                a12_3 = np.broadcast_to(a12, (3,))
                a22_3 = np.broadcast_to(a22, (3,))
                a13_3 = np.broadcast_to(a13, (3,))
                a23_3 = np.broadcast_to(a23, (3,))
                a33_3 = np.broadcast_to(a33, (3,))
                cv_f = np.zeros(3, dtype=np.float32)
                cp_f = np.zeros(3, dtype=np.float32)
                ok = True
                for ch in range(3):
                    mat = np.array(
                        [
                            [a11_3[ch], a12_3[ch], a13_3[ch]],
                            [a12_3[ch], a22_3[ch], a23_3[ch]],
                            [a13_3[ch], a23_3[ch], a33_3[ch]],
                        ],
                        dtype=np.float64,
                    )
                    rhs = np.array([b1[ch], b2[ch], b3[ch]], dtype=np.float64)
                    try:
                        sol = np.linalg.solve(mat, rhs)
                    except np.linalg.LinAlgError:
                        ok = False
                        break
                    cv_f[ch], cp_f[ch], cg_f[ch] = sol[0], sol[1], sol[2]
                if not ok:
                    continue
            else:
                det = a11 * a22 - a12 * a12
                if float(det.min()) < 1e-3:
                    continue
                cv_f = (a22 * b1 - a12 * b2) / det
                cp_f = (-a12 * b1 + a11 * b2) / det

            if float(local_spread.max()) > 0.8:
                c_mean = w_v_mean * cv_f + w_p_mean * cp_f
                cur_sep = np.abs(cp_f - cv_f)
                need = np.maximum(0.0, 2.0 * local_spread - cur_sep)
                if float(need.max()) > 0.5:
                    d_v = -w_p_mean * need
                    d_p = +w_v_mean * need
                    cv_f = c_mean + (cv_f - c_mean) + d_v
                    cp_f = c_mean + (cp_f - c_mean) + d_p

            cv_q = np.clip(np.rint(cv_f), 0.0, 255.0)
            cp_q = np.clip(np.rint(cp_f), 0.0, 255.0)
            cg_q = np.clip(np.rint(cg_f), -64.0, 64.0)

            c_mix = av * cv_q[None, None, :] + ap * cp_q[None, None, :]
            if ag is not None:
                c_mix = c_mix + ag * cg_q[None, None, :]
            if blend == "km_glaze":
                sub_s = np.maximum(1.0, canvas_sub)
                tgt_s = np.maximum(1.0, target_sub)
                log_sub = np.log(sub_s)
                log_tgt = np.log(tgt_s)
                den = float((w_pix * a3 * a3).sum())
                if den < 0.25:
                    continue
                num = (w_pix * a3 * (log_tgt - (1.0 - a3) * log_sub)).sum(axis=(0, 1))
                c = np.clip(np.rint(np.exp(np.clip(num / den, 0.0, math.log(255.0)))), 1.0, 255.0)
                new_sub = np.clip(
                    np.exp((1.0 - a3) * log_sub + a3 * np.log(c[None, None, :])), 0.0, 255.0
                )
                eff = new_sub - canvas_sub
            elif blend == "multiply":
                new_sub = np.clip(canvas_sub * (1.0 - a) + canvas_sub * (c_mix / 255.0), 0.0, 255.0)
            elif blend == "screen":
                new_sub = np.clip(canvas_sub + (1.0 - canvas_sub / 255.0) * c_mix, 0.0, 255.0)
            else:
                new_sub = np.clip(canvas_sub * (1.0 - a) + c_mix, 0.0, 255.0)

            eff = new_sub - canvas_sub
            pix_gain = float((eff * (2.0 * delta - eff)).sum())
            score = anti_blur_score(
                pix_gain,
                canvas_sub,
                new_sub,
                target_grad_sub,
                lambda_hf=lambda_hf,
                old_grad_sub=old_grad,
            )
            if score > best_score:
                best_score = score
                best_blend = blend
                best_rv = cv_q.astype(int).tolist()
                best_rp = cp_q.astype(int).tolist()
                best_rg = cg_q.astype(int).tolist()
                best_a = int(a_int)

    return best_score, best_blend, best_rv, best_rp, grad_angle, best_rg, best_a


def solve_dual_hatch_antiblur(
    canvas_sub: np.ndarray,
    target_sub: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
    *,
    blends: tuple[str, ...] = ("normal", "multiply", "screen"),
    alpha_grid: tuple[int, ...] = (48, 86, 128, 172),
    weight_sub: np.ndarray | None = None,
    target_grad_sub: np.ndarray | None = None,
    lambda_hf: float = 0.50,
) -> tuple[float, str, list[int], list[int], int]:
    """Closed-form 2x2 least-squares for dual-tone hatch_cluster (rgb, rgb2, alpha)."""
    u_tot = u0 + u1
    if float((u_tot * u_tot).sum()) < 0.45:
        return 0.0, blends[0], [128, 128, 128], [128, 128, 128], alpha_grid[0]
    delta = target_sub - canvas_sub
    w_pix = weight_sub[:, :, None] if weight_sub is not None else 1.0
    old_grad = patch_grad_mag(canvas_sub) if (lambda_hf > 0.0 and target_grad_sub is not None) else None

    best_score = 0.0
    best_blend = blends[0]
    best_c0 = [128, 128, 128]
    best_c1 = [128, 128, 128]
    best_a = alpha_grid[0]

    for blend in blends:
        for a_int in alpha_grid:
            k = a_int / 255.0
            a0 = (u0 * k)[:, :, None]
            a1 = (u1 * k)[:, :, None]
            a = np.clip(a0 + a1, 0.0, 1.0)
            if blend == "multiply":
                sc = canvas_sub / 255.0
                x1, x2 = a0 * sc, a1 * sc
                y = delta + a * canvas_sub
            elif blend == "screen":
                sc = 1.0 - canvas_sub / 255.0
                x1, x2 = a0 * sc, a1 * sc
                y = delta
            else:
                x1, x2 = a0, a1
                y = delta + a * canvas_sub

            a11 = (w_pix * x1 * x1).sum(axis=(0, 1)) + 1e-2
            a12 = (w_pix * x1 * x2).sum(axis=(0, 1))
            a22 = (w_pix * x2 * x2).sum(axis=(0, 1)) + 1e-2
            b1 = (w_pix * x1 * y).sum(axis=(0, 1))
            b2 = (w_pix * x2 * y).sum(axis=(0, 1))
            det = a11 * a22 - a12 * a12
            if float(det.min()) < 1e-3:
                continue
            c0 = np.clip(np.rint((a22 * b1 - a12 * b2) / det), 0.0, 255.0)
            c1 = np.clip(np.rint((-a12 * b1 + a11 * b2) / det), 0.0, 255.0)

            c_mix = a0 * c0[None, None, :] + a1 * c1[None, None, :]
            if blend == "multiply":
                new_sub = np.clip(canvas_sub * (1.0 - a) + canvas_sub * (c_mix / 255.0), 0.0, 255.0)
            elif blend == "screen":
                new_sub = np.clip(canvas_sub + (1.0 - canvas_sub / 255.0) * c_mix, 0.0, 255.0)
            else:
                new_sub = np.clip(canvas_sub * (1.0 - a) + c_mix, 0.0, 255.0)

            eff = new_sub - canvas_sub
            pix_gain = float((w_pix * eff * (2.0 * delta - eff)).sum())
            score = anti_blur_score(
                pix_gain,
                canvas_sub,
                new_sub,
                target_grad_sub,
                lambda_hf=lambda_hf,
                old_grad_sub=old_grad,
            )
            if score > best_score:
                best_score = score
                best_blend = blend
                best_c0 = c0.astype(int).tolist()
                best_c1 = c1.astype(int).tolist()
                best_a = int(a_int)
    return best_score, best_blend, best_c0, best_c1, best_a


def build_hatch_cluster_candidates(
    cx: int,
    cy: int,
    res_lum: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    edge_soft_gate: np.ndarray,
    *,
    sign: float,
    rng: np.random.Generator,
    target_rgb: np.ndarray | None = None,
) -> list[tuple[str, list[list[float]], list[int]]]:
    """Build BOTH residual-aligned ``hatch`` and ``stipple`` candidates for zero-threshold competition.

    All spatial dimensions scale with ``side = min(w, h)`` for resolution invariance.
    """
    h, w = res_lum.shape
    side_scale = max(0.55, min(2.5, min(w, h) / 380.0))
    sg = float(edge_soft_gate[cy, cx])
    radius = max(8, int(round((14.0 + 18.0 * sg) * side_scale)))
    x0, x1 = max(2, cx - radius), min(w - 2, cx + radius + 1)
    y0, y1 = max(2, cy - radius), min(h - 2, cy + radius + 1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return []

    roi_res = res_lum[y0:y1, x0:x1] * float(sign)
    # Adaptive low-contrast floor so subtle sky clouds, distant ridges, and lake ripples are not dropped
    roi_floor = max(0.75, min(2.0, float(np.percentile(np.abs(roi_res), 60)) * 0.45))
    pos_vals = roi_res[roi_res > roi_floor]
    if pos_vals.size < 12:
        return []

    thr = max(roi_floor, float(np.percentile(pos_vals, 52)))
    ys, xs = np.nonzero(roi_res >= thr)
    if len(xs) < 6:
        return []

    scores = roi_res[ys, xs]
    order = np.argsort(-scores)
    target_k = int(rng.integers(12, 23))
    min_sp = (3.2 + 1.6 * sg) * side_scale
    min_sp2 = min_sp * min_sp

    chosen_pts: list[tuple[int, int]] = []
    for idx in order[:220]:
        sx = x0 + int(xs[idx])
        sy = y0 + int(ys[idx])
        ok = True
        for px, py in chosen_pts:
            if (sx - px) ** 2 + (sy - py) ** 2 < min_sp2:
                ok = False
                break
        if ok:
            chosen_pts.append((sx, sy))
            if len(chosen_pts) >= target_k:
                break

    if len(chosen_pts) < 6:
        return []

    base_len = (4.2 + 4.4 * sg) * side_scale
    w_base = max(1, int(round(side_scale)))
    hatch_items: list[list[float]] = []
    stipple_items: list[list[float]] = []

    for idx_i, (sx, sy) in enumerate(chosen_pts):
        dx, dy = float(tx[sy, sx]), float(ty[sy, sx])
        base_ang = math.atan2(dy, dx)

        # Painterly rhythm: ~25% longer structural lead strokes + ~75% short lively accent strokes
        is_lead = (idx_i % 4 == 0)
        len_fac = float(rng.uniform(1.20, 1.72)) if is_lead else float(rng.uniform(0.46, 0.96))

        # Subtle cross-hatching (~28%) in dark shadow strokes (sign < 0)
        cross_off = 0.0
        if sign < 0.0 and not is_lead and rng.random() < 0.28:
            cross_off = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.52))

        ang = base_ang + cross_off + float(rng.uniform(-0.16, 0.16))
        ca, sa = math.cos(ang), math.sin(ang)
        half_l = 0.5 * base_len * len_fac
        px0 = float(np.clip(sx - ca * half_l, 0, w - 1))
        py0 = float(np.clip(sy - sa * half_l, 0, h - 1))
        px1 = float(np.clip(sx + ca * half_l, 0, w - 1))
        py1 = float(np.clip(sy + sa * half_l, 0, h - 1))

        # 3-point wrist-curved midpoint bowed perpendicular to stroke
        bow = (2.0 * half_l) * float(rng.uniform(-0.16, 0.16))
        xm = float(np.clip(0.5 * (px0 + px1) - sa * bow, 0, w - 1))
        ym = float(np.clip(0.5 * (py0 + py1) + ca * bow, 0, h - 1))
        w_px = (w_base + 1) if (is_lead and sg >= 0.45 and rng.random() < 0.45) else w_base
        hatch_items.append(
            [round(px0, 1), round(py0, 1), round(xm, 1), round(ym, 1), round(px1, 1), round(py1, 1), w_px]
        )

        # Stipple dab aligned to local tangent (area-matched to hatch stroke footprint)
        ang_deg = math.degrees(base_ang)
        ax = float(rng.uniform(1.8, 3.0 + 0.6 * sg)) * side_scale
        ay = float(rng.uniform(1.1, 2.0)) * side_scale
        stipple_items.append(
            [round(float(sx), 1), round(float(sy), 1), round(ax, 1), round(ay, 1), round(ang_deg, 1)]
        )

    # Split cluster strokes into 2 color groups along principal target color axis (dual-tone!)
    if target_rgb is not None and len(chosen_pts) >= 4:
        cols = np.array([target_rgb[sy, sx] for sx, sy in chosen_pts], dtype=np.float32)
        centered = cols - cols.mean(axis=0, keepdims=True)
        # Project onto strongest color variance direction (or luminance fallback)
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        proj = centered @ eigvecs[:, -1]
        med = float(np.median(proj))
        groups = [1 if float(p) > med else 0 for p in proj]
    else:
        groups = [idx_i % 2 for idx_i in range(len(chosen_pts))]

    return [("hatch", hatch_items, groups), ("stipple", stipple_items, groups)]


def build_broad_scumble_strokes(
    cx: int,
    cy: int,
    res_lum: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    edge_soft_gate: np.ndarray,
    *,
    sign: float,
    rng: np.random.Generator,
) -> list[list[list[float]]]:
    """Build a cluster of 3-6 residual-aligned broad dry-wet strokes along tangent flow."""
    h, w = res_lum.shape
    side_scale = max(0.55, min(2.5, min(w, h) / 380.0))
    sg = float(edge_soft_gate[cy, cx])
    radius = max(12, int(round((20.0 + 22.0 * sg) * side_scale)))
    x0, x1 = max(2, cx - radius), min(w - 2, cx + radius + 1)
    y0, y1 = max(2, cy - radius), min(h - 2, cy + radius + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []

    roi_res = res_lum[y0:y1, x0:x1] * float(sign)
    pos_vals = roi_res[roi_res > 2.2]
    if pos_vals.size < 16:
        return []

    thr = max(2.2, float(np.percentile(pos_vals, 58)))
    ys, xs = np.nonzero(roi_res >= thr)
    if len(xs) < 4:
        return []

    order = np.argsort(-roi_res[ys, xs])
    target_k = int(rng.integers(3, 7))
    min_sp = (7.0 + 4.5 * sg) * side_scale
    min_sp2 = min_sp * min_sp

    seeds: list[tuple[int, int]] = []
    for idx in order[:160]:
        sx = x0 + int(xs[idx])
        sy = y0 + int(ys[idx])
        if all((sx - px) ** 2 + (sy - py) ** 2 >= min_sp2 for px, py in seeds):
            seeds.append((sx, sy))
            if len(seeds) >= target_k:
                break

    if len(seeds) < 2:
        return []

    hsteps = int(rng.integers(3, 6))
    slen = float(rng.uniform(2.6, 4.2)) * side_scale
    strokes: list[list[list[float]]] = []
    for sx, sy in seeds:
        pts = _trace_flow_points(sx, sy, tx, ty, half_steps=hsteps, step_len=slen, horiz_bias=0.0)
        if len(pts) >= 2:
            strokes.append(pts)
    return strokes


def extract_bezier_line_candidates(
    src_rgb: np.ndarray,
    canvas: np.ndarray,
    *,
    polarity: str,
    detail_wm: np.ndarray | None = None,
    paint_mask: np.ndarray | None = None,
    max_candidates: int = 130,
) -> list[dict]:
    """Extract thin dark-valley (``sable``) or bright-ridge (``scratch``) Bezier chains.

    Uses distribution-adaptive ``mean + k*std`` thresholding weighted by ``detail_wm``
    and optional ``paint_mask`` so faint far-mountain ridges and sky sunbeams survive.
    """
    t_f32 = src_rgb.astype(np.float32)
    tg = cv.cvtColor(src_rgb, cv.COLOR_RGB2GRAY).astype(np.float32)

    if polarity == "dark":
        res = np.maximum(0.0, -(t_f32 - canvas).mean(axis=2))
        ridge = np.maximum(0.0, cv.GaussianBlur(tg, (0, 0), 2.4) - tg)
        k_std = 1.75
    else:
        res = np.maximum(0.0, (t_f32 - canvas).mean(axis=2))
        ridge = np.maximum(0.0, tg - cv.GaussianBlur(tg, (0, 0), 2.8))
        k_std = 1.80

    r90 = max(2.0, float(np.percentile(ridge, 90)))
    score_map = res * (0.40 + 0.60 * np.clip(ridge / r90, 0.0, 2.2))
    if detail_wm is not None:
        wm_n = detail_wm / max(1e-3, float(detail_wm.mean()))
        score_map = score_map * (0.60 + 0.65 * np.clip(wm_n, 0.0, 2.2))
    if paint_mask is not None:
        score_map = score_map * paint_mask

    nz = score_map[score_map > 0.35]
    if nz.size < 24:
        return []
    stat_thr = float(nz.mean()) + k_std * float(nz.std())
    cap_thr = float(np.percentile(score_map, 93.0))
    floor_thr = max(1.8, float(nz.mean()) * 0.85)
    thr = max(floor_thr, min(stat_thr, max(cap_thr, floor_thr)))
    raw_mask = (score_map >= thr).astype(np.uint8)
    if int(raw_mask.sum()) < 24:
        return []

    # Remove thick blobs (dist > 4.5px) so skeletonization stays fast and extracts genuine lines
    dt = cv.distanceTransform(raw_mask, cv.DIST_L2, 5)
    thin_mask = (raw_mask > 0) & (dt <= 4.5)
    if int(thin_mask.sum()) < 20:
        return []

    alpha_u8 = np.zeros(score_map.shape, dtype=np.uint8)
    alpha_u8[thin_mask] = np.clip(
        np.rint((score_map[thin_mask] / max(1e-3, thr)) * 175.0), 56, 255
    ).astype(np.uint8)

    rgba = np.dstack([src_rgb, alpha_u8])
    strokes = trace_variable_bezier_strokes(
        Image.fromarray(rgba, mode="RGBA"),
        ink_thresh=0.16,
        fit_tol=1.05,
        max_gap=6.5,
        join_cos=-0.62,
        min_length=4.5,
    )
    if not strokes:
        return []

    # Rank by length * local score_map energy
    h, w = score_map.shape
    scored = []
    for st in strokes:
        pts = [arc["points"][0] for arc in st["arcs"]] + [st["arcs"][-1]["points"][2]]
        xs = np.clip(np.rint([p[0] for p in pts]).astype(int), 0, w - 1)
        ys = np.clip(np.rint([p[1] for p in pts]).astype(int), 0, h - 1)
        energy = float(score_map[ys, xs].mean()) * float(st["length"])
        scored.append((energy, st))
    scored.sort(key=lambda x: -x[0])
    return [st for _e, st in scored[:max_candidates]]
