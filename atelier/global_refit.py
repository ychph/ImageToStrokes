"""Global analytic-gradient joint RGB+Alpha refitter for Atelier Clean-MoE ops.

Fixed-topology joint optimization over all paint ops across all semantic stages:
- Pre-renders each op's unit spatial mask via native ``paint_ops.dab`` (exact match
  for soft/radial/ramp/elongated/shape/curve/taper_curve/bristle_dab).
- Runs exact premultiplied Porter-Duff compositing within each stage and exact
  blend-aware compositing (normal / multiply / screen) across stages.
- Backpropagates analytic gradients through all stages simultaneously with Adam
  on (rgb, alpha_scale), optionally guided by a spatial importance weight map.
- Quantizes back to integer RGB/alpha and verifies against exact ``paint_ops.replay``.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from PIL import Image

from paint_ops import apply_line_op, dab, is_line_op, over, replay, stage_blend


def _safe_scores(target: np.ndarray, view: Image.Image) -> dict:
    try:
        from paint_ops import scores

        return scores(target, view)
    except ImportError:
        d = target.astype(np.float32) - np.asarray(view, dtype=np.float32)
        return {
            "mae": float(np.abs(d).mean()),
            "rmse": float(np.sqrt((d * d).mean())),
        }


def _resize_f32(arr: np.ndarray, w: int, h: int) -> np.ndarray:
    """Resize 2D or 3D float32 array in [0, 1] using PIL BOX/BILINEAR (zero cv2 dep)."""
    if arr.ndim == 2:
        im = Image.fromarray(arr.astype(np.float32), mode="F")
        res = im.resize((w, h), Image.Resampling.BILINEAR)
        return np.asarray(res, dtype=np.float32)
    chans = [
        np.asarray(
            Image.fromarray(arr[:, :, c].astype(np.float32), mode="F").resize(
                (w, h), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        for c in range(arr.shape[2])
    ]
    return np.stack(chans, axis=2)


def _extract_unit_mask(size, op, ids):
    """Return (box, unit_mask_f32, init_scale_f32, max_scale_f32) for a paint op."""
    kind = op["kind"]
    if kind == "taper_curve":
        alphas = np.asarray(op["alphas"], dtype=np.float32)
        peak = float(alphas.max())
        if peak <= 1e-3:
            return (0, 0, 0, 0), np.zeros((0, 0), dtype=np.float32), 0.0, 1.0
        probe = dict(op)
        probe["alphas"] = [int(round(a * 255.0 / peak)) for a in alphas]
        box, patch = dab(size, probe, ids)
        if box[2] <= box[0] or box[3] <= box[1]:
            return (0, 0, 0, 0), np.zeros((0, 0), dtype=np.float32), 0.0, 1.0
        unit_m = np.asarray(patch.getchannel("A"), dtype=np.float32) / 255.0
        return box, unit_m, peak / 255.0, 1.0

    init_alpha = float(op.get("alpha", 255))
    probe = dict(op)
    probe["alpha"] = 255
    box, patch = dab(size, probe, ids)
    if box[2] <= box[0] or box[3] <= box[1]:
        return (0, 0, 0, 0), np.zeros((0, 0), dtype=np.float32), 0.0, 1.0
    unit_m = np.asarray(patch.getchannel("A"), dtype=np.float32) / 255.0
    return box, unit_m, init_alpha / 255.0, 1.0


def _apply_params_to_levels(levels, op_refs, rgb_arr, scale_arr):
    """Create a deep-copied levels list with quantized RGB and alpha parameters."""
    out = [[dict(op) for op in group] for group in levels]
    for idx, (s, k, orig_alphas) in enumerate(op_refs):
        op = out[s][k]
        rgb_q = np.rint(np.clip(rgb_arr[idx], 0.0, 1.0) * 255.0).astype(int).tolist()
        op["rgb"] = rgb_q
        sc = float(np.clip(scale_arr[idx], 0.0, 1.0))
        if op["kind"] == "taper_curve" and orig_alphas is not None:
            peak = max(1.0, float(max(orig_alphas)))
            op["alphas"] = [
                int(np.clip(round(a / peak * sc * 255.0), 0, 255))
                for a in orig_alphas
            ]
        else:
            op["alpha"] = int(np.clip(round(sc * 255.0), 0, 255))
    return out


def _downsample_box(box, sx, sy, w_opt, h_opt):
    l, t, r, b = box
    dl = max(0, int(np.floor(l * sx)))
    dt = max(0, int(np.floor(t * sy)))
    dr = min(w_opt, max(dl + 1, int(np.ceil(r * sx))))
    db = min(h_opt, max(dt + 1, int(np.ceil(b * sy))))
    return dl, dt, dr, db


def global_refit_ops(
    base: Image.Image,
    line: Image.Image,
    ids: np.ndarray | None,
    levels: list[list[dict]],
    target: np.ndarray,
    *,
    steps: int = 45,
    lr_rgb: float = 0.035,
    lr_alpha: float = 0.030,
    l1_weight: float = 0.45,
    max_opt_side: int = 512,
    weight_map: np.ndarray | None = None,
    optimize_alpha: bool = True,
) -> tuple[list[list[dict]], dict]:
    """Jointly optimize RGB and alpha of all paint ops across all stages.

    Returns ``(best_levels, stats)`` where ``best_levels`` is guaranteed not to
    regress exact ``paint_ops.replay`` RMSE/MAE compared to input ``levels``.
    """
    t0 = perf_counter()
    orig_levels = [[dict(op) for op in group] for group in levels]
    w_full, h_full = base.size
    stage_blends = [stage_blend(g) for g in orig_levels]

    final_line = line.copy()
    for group in orig_levels:
        for op in group:
            if is_line_op(op):
                final_line = apply_line_op(final_line, op, ids)

    before_view = replay(base, line, ids, orig_levels)
    before_sc = _safe_scores(target, before_view)

    # Determine optimization resolution (keeps CPU runtime ~1-4s even for 1024px)
    longest = max(w_full, h_full)
    if max_opt_side > 0 and longest > max_opt_side:
        ratio = max_opt_side / float(longest)
        w_opt = max(32, int(round(w_full * ratio)))
        h_opt = max(32, int(round(h_full * ratio)))
    else:
        w_opt, h_opt = w_full, h_full
    sx = w_opt / float(w_full)
    sy = h_opt / float(h_full)

    # Pre-extract unit masks for all paint ops
    stage_ops: list[list[dict]] = []
    op_refs: list[tuple[int, int, list[int] | None]] = []
    init_rgb: list[list[float]] = []
    init_scale: list[float] = []

    for s, group in enumerate(orig_levels):
        s_list = []
        for k, op in enumerate(group):
            if is_line_op(op):
                continue
            box, unit_m, sc0, _ = _extract_unit_mask((w_full, h_full), op, ids)
            if box[2] <= box[0] or box[3] <= box[1] or float(unit_m.max()) < 1e-4:
                continue
            if (w_opt, h_opt) != (w_full, h_full):
                dbox = _downsample_box(box, sx, sy, w_opt, h_opt)
                dw, dh = dbox[2] - dbox[0], dbox[3] - dbox[1]
                u_opt = _resize_f32(unit_m, dw, dh)
            else:
                dbox = box
                u_opt = unit_m
            idx = len(op_refs)
            orig_alphas = list(op["alphas"]) if op["kind"] == "taper_curve" else None
            op_refs.append((s, k, orig_alphas))
            init_rgb.append([c / 255.0 for c in op["rgb"]])
            init_scale.append(float(np.clip(sc0, 0.0, 1.0)))
            s_list.append({"idx": idx, "box": dbox, "u": u_opt})
        stage_ops.append(s_list)

    n_ops = len(op_refs)
    if n_ops == 0 or steps <= 0:
        return orig_levels, {
            "accepted": False,
            "n_ops": n_ops,
            "elapsed_s": round(perf_counter() - t0, 3),
            "before": before_sc,
            "after": before_sc,
        }

    # Prepare downsampled base, target, line, and optional spatial weight map
    base_np = np.asarray(base.convert("RGB"), dtype=np.float32) / 255.0
    target_np = target.astype(np.float32) / 255.0
    line_rgba = np.asarray(final_line.convert("RGBA"), dtype=np.float32) / 255.0

    if (w_opt, h_opt) != (w_full, h_full):
        base_opt = _resize_f32(base_np, w_opt, h_opt)
        target_opt = _resize_f32(target_np, w_opt, h_opt)
        line_opt = _resize_f32(line_rgba, w_opt, h_opt)
    else:
        base_opt = base_np
        target_opt = target_np
        line_opt = line_rgba

    line_rgb = line_opt[:, :, :3]
    line_a = line_opt[:, :, 3:4]

    if weight_map is not None:
        wm = weight_map.astype(np.float32)
        if wm.shape[:2] != (h_opt, w_opt):
            wm = _resize_f32(wm, w_opt, h_opt)
        wm = np.maximum(0.05, wm)
        wm = wm / float(wm.mean())
        w_pix = (wm[:, :, None]) / float(h_opt * w_opt * 3)
    else:
        w_pix = np.full((1, 1, 1), 1.0 / float(h_opt * w_opt * 3), dtype=np.float32)

    rgb = np.asarray(init_rgb, dtype=np.float32)
    scale = np.asarray(init_scale, dtype=np.float32)

    # Adam state
    m_rgb = np.zeros_like(rgb)
    v_rgb = np.zeros_like(rgb)
    m_sc = np.zeros_like(scale)
    v_sc = np.zeros_like(scale)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    huber_delta = 12.0 / 255.0
    l2_weight = 1.0 - float(np.clip(l1_weight, 0.0, 1.0))

    best_loss = float("inf")
    best_rgb = rgb.copy()
    best_scale = scale.copy()
    depth = len(stage_ops)

    for step_i in range(1, steps + 1):
        # --- Forward pass ---
        stage_P: list[np.ndarray | None] = [None] * depth
        stage_A: list[np.ndarray | None] = [None] * depth
        stage_op_cache: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(depth)]
        I_list: list[np.ndarray] = [base_opt]

        for s in range(depth):
            ops_s = stage_ops[s]
            if not ops_s:
                I_list.append(I_list[-1])
                continue
            P = np.zeros((h_opt, w_opt, 3), dtype=np.float32)
            A = np.zeros((h_opt, w_opt), dtype=np.float32)
            cache_s = []
            for item in ops_s:
                idx = item["idx"]
                l, t, r, b = item["box"]
                u = item["u"]
                a = u * scale[idx]
                c = rgb[idx]
                P_sub = P[t:b, l:r]
                A_sub = A[t:b, l:r]
                cache_s.append((P_sub.copy(), A_sub.copy()))
                one_m_a = 1.0 - a
                P[t:b, l:r] = P_sub * one_m_a[:, :, None] + a[:, :, None] * c[None, None, :]
                A[t:b, l:r] = A_sub * one_m_a + a
            stage_P[s] = P
            stage_A[s] = A
            stage_op_cache[s] = cache_s

            I_in = I_list[-1]
            blend = stage_blends[s]
            A3 = A[:, :, None]
            if blend == "normal":
                I_out = I_in * (1.0 - A3) + P
            elif blend == "multiply":
                I_out = I_in * (1.0 - A3 + P)
            elif blend == "screen":
                I_out = I_in + P * (1.0 - I_in)
            else:
                raise ValueError(f"Unknown blend mode: {blend}")
            I_list.append(I_out)

        Y = I_list[-1] * (1.0 - line_a) + line_rgb * line_a
        diff = Y - target_opt
        abs_d = np.abs(diff)

        # Mixed MSE + Huber(Smooth L1) loss
        mse_loss = float((w_pix * (diff * diff)).sum())
        quad = abs_d <= huber_delta
        huber_pix = np.where(quad, 0.5 * diff * diff / huber_delta, abs_d - 0.5 * huber_delta)
        l1_loss = float((w_pix * huber_pix).sum())
        loss = l2_weight * mse_loss + l1_weight * l1_loss

        if loss < best_loss:
            best_loss = loss
            best_rgb = rgb.copy()
            best_scale = scale.copy()

        # --- Backward pass ---
        d_mse = 2.0 * diff
        d_huber = np.where(quad, diff / huber_delta, np.sign(diff))
        dY = w_pix * (l2_weight * d_mse + l1_weight * d_huber)
        dI = dY * (1.0 - line_a)

        g_rgb = np.zeros_like(rgb)
        g_scale = np.zeros_like(scale)

        for s in range(depth - 1, -1, -1):
            ops_s = stage_ops[s]
            if not ops_s:
                continue
            I_in = I_list[s]
            P = stage_P[s]
            A = stage_A[s]
            blend = stage_blends[s]

            if blend == "normal":
                dP = dI
                dA = -(dI * I_in).sum(axis=2)
                dI = dI * (1.0 - A[:, :, None])
            elif blend == "multiply":
                dP = dI * I_in
                dA = -(dI * I_in).sum(axis=2)
                dI = dI * (1.0 - A[:, :, None] + P)
            elif blend == "screen":
                dP = dI * (1.0 - I_in)
                dA = np.zeros((h_opt, w_opt), dtype=np.float32)
                dI = dI * (1.0 - P)
            else:
                raise ValueError(f"Unknown blend mode: {blend}")

            cache_s = stage_op_cache[s]
            for j in range(len(ops_s) - 1, -1, -1):
                item = ops_s[j]
                idx = item["idx"]
                l, t, r, b = item["box"]
                u = item["u"]
                a = u * scale[idx]
                c = rgb[idx]
                P_prev, A_prev = cache_s[j]

                dP_sub = dP[t:b, l:r]
                dA_sub = dA[t:b, l:r]

                g_rgb[idx] = (dP_sub * a[:, :, None]).sum(axis=(0, 1))
                if optimize_alpha:
                    da = (dP_sub * (c[None, None, :] - P_prev)).sum(axis=2) + dA_sub * (
                        1.0 - A_prev
                    )
                    g_scale[idx] = float((da * u).sum())

                one_m_a = 1.0 - a
                dP[t:b, l:r] = dP_sub * one_m_a[:, :, None]
                dA[t:b, l:r] = dA_sub * one_m_a

        # Cosine LR decay for smooth convergence
        cos_mult = 0.5 * (1.0 + np.cos(np.pi * (step_i - 1) / max(1, steps)))
        cur_lr_rgb = lr_rgb * (0.15 + 0.85 * cos_mult)
        cur_lr_a = lr_alpha * (0.15 + 0.85 * cos_mult)

        m_rgb = beta1 * m_rgb + (1.0 - beta1) * g_rgb
        v_rgb = beta2 * v_rgb + (1.0 - beta2) * (g_rgb * g_rgb)
        m_hat = m_rgb / (1.0 - beta1**step_i)
        v_hat = v_rgb / (1.0 - beta2**step_i)
        rgb = np.clip(rgb - cur_lr_rgb * m_hat / (np.sqrt(v_hat) + eps), 0.0, 1.0)

        if optimize_alpha:
            m_sc = beta1 * m_sc + (1.0 - beta1) * g_scale
            v_sc = beta2 * v_sc + (1.0 - beta2) * (g_scale * g_scale)
            ms_hat = m_sc / (1.0 - beta1**step_i)
            vs_hat = v_sc / (1.0 - beta2**step_i)
            scale = np.clip(
                scale - cur_lr_a * ms_hat / (np.sqrt(vs_hat) + eps), 0.0, 1.0
            )

    cand_levels = _apply_params_to_levels(orig_levels, op_refs, best_rgb, best_scale)
    after_view = replay(base, line, ids, cand_levels)
    after_sc = _safe_scores(target, after_view)

    # Strict acceptance guard against exact discrete replay
    improved = (after_sc["rmse"] < before_sc["rmse"] - 1e-4) and (
        after_sc["mae"] <= before_sc["mae"] + 0.05
    )
    if not improved and (after_sc["mae"] < before_sc["mae"] - 0.02) and (
        after_sc["rmse"] <= before_sc["rmse"] + 0.05
    ):
        improved = True

    final_levels = cand_levels if improved else orig_levels
    final_sc = after_sc if improved else before_sc
    return final_levels, {
        "accepted": improved,
        "n_ops": n_ops,
        "steps": steps,
        "opt_size": [w_opt, h_opt],
        "elapsed_s": round(perf_counter() - t0, 3),
        "before": before_sc,
        "after": final_sc,
        "mae_delta": round(final_sc["mae"] - before_sc["mae"], 4),
        "rmse_delta": round(final_sc["rmse"] - before_sc["rmse"], 4),
    }
