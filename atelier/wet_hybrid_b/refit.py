"""Compaction and HF-aware exact analytic Global Refit for Arch B-Hybrid."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from paper import Sheet
from wet_hybrid_b.metrics import hf_grad_loss_and_grad, local_texture_std, patch_grad_mag, stat_texture_loss_and_grad
from wet_hybrid_b.primitives import (
    composite_hybrid_op_inplace,
    render_hybrid_op_masks,
    render_wash_mesh_with_paper,
    replay_wet_hybrid,
    spatial_grad_weights,
)


def compact_hybrid_ops_by_gain(
    size: tuple[int, int],
    ops: list[dict],
    target_rgb: np.ndarray,
    *,
    sheet: Sheet | None = None,
    edge_soft_gate: np.ndarray | None = None,
    max_ops: int = 465,
) -> tuple[list[dict], int]:
    """Prune lowest-gain Layer 2-4 ops if total ops exceed ``max_ops``."""
    if len(ops) <= max_ops:
        return ops, 0
    base_im = render_wash_mesh_with_paper(size, ops[0], sheet=sheet)
    canvas = np.asarray(base_im, dtype=np.float32)
    t_f32 = target_rgb.astype(np.float32)
    gains = []
    for idx, op in enumerate(ops[1:], start=1):
        box, u1, u2 = render_hybrid_op_masks(size, op, sheet=sheet, edge_soft_gate=edge_soft_gate)
        l, t, r, b = box
        if r <= l or b <= t:
            gains.append((0.0, idx))
            continue
        old_sub = canvas[t:b, l:r].copy()
        composite_hybrid_op_inplace(canvas, box, u1, u2, op)
        new_sub = canvas[t:b, l:r]
        old_e = float(((t_f32[t:b, l:r] - old_sub) ** 2).sum())
        new_e = float(((t_f32[t:b, l:r] - new_sub) ** 2).sum())
        gains.append((old_e - new_e, idx))

    keep_paint = max(1, max_ops - 1)
    gains.sort(key=lambda x: x[0], reverse=True)
    keep_idxs = {0} | {idx for _g, idx in gains[:keep_paint]}
    kept = [op for i, op in enumerate(ops) if i in keep_idxs]
    return kept, len(ops) - len(kept)


def prune_low_value_ops(
    size: tuple[int, int],
    ops: list[dict],
    target_rgb: np.ndarray,
    *,
    sheet: Sheet | None = None,
    edge_soft_gate: np.ndarray | None = None,
    prune_frac: float = 0.14,
) -> tuple[list[dict], int]:
    """Prune lowest-contribution post-refit ops to free budget for targeted residual regrow."""
    n_paint = len(ops) - 1
    n_drop = int(round(n_paint * float(np.clip(prune_frac, 0.0, 0.35))))
    if n_drop <= 0 or n_paint <= 20:
        return ops, 0

    base_im = render_wash_mesh_with_paper(size, ops[0], sheet=sheet)
    canvas = np.asarray(base_im, dtype=np.float32)
    t_f32 = target_rgb.astype(np.float32)

    scored = []
    for idx, op in enumerate(ops[1:], start=1):
        box, u1, u2 = render_hybrid_op_masks(size, op, sheet=sheet, edge_soft_gate=edge_soft_gate)
        l, t, r, b = box
        if r <= l or b <= t:
            scored.append((-1e9, idx))
            continue
        old_sub = canvas[t:b, l:r].copy()
        composite_hybrid_op_inplace(canvas, box, u1, u2, op)
        new_sub = canvas[t:b, l:r]
        old_e = float(((t_f32[t:b, l:r] - old_sub) ** 2).sum())
        new_e = float(((t_f32[t:b, l:r] - new_sub) ** 2).sum())
        gain = old_e - new_e
        # Strongly prefer dropping near-invisible ops whose refit alpha collapsed
        if int(op.get("alpha", 255)) <= 10:
            gain -= 1e4
        scored.append((gain, idx))

    scored.sort(key=lambda x: x[0])
    drop_idxs = {idx for _g, idx in scored[:n_drop]}
    kept = [op for i, op in enumerate(ops) if i not in drop_idxs]
    return kept, len(drop_idxs)


def refit_wet_hybrid_ops(
    size: tuple[int, int],
    ops: list[dict],
    target_rgb: np.ndarray,
    *,
    sheet: Sheet | None = None,
    edge_soft_gate: np.ndarray | None = None,
    weight_map: np.ndarray | None = None,
    steps: int = 45,
    lr_rgb: float = 0.036,
    lr_alpha: float = 0.030,
    l1_weight: float = 0.45,
    hf_weight: float = 0.18,
    tex_weight: float = 0.0,
) -> tuple[list[dict], dict]:
    """Exact sequential analytic-gradient refit for single-color & two-tone ops with HF loss."""
    if len(ops) <= 1 or steps <= 0:
        return ops, {"accepted": False}
    t0 = perf_counter()
    w, h = size
    orig_ops = [dict(op) for op in ops]
    before_im = replay_wet_hybrid(size, orig_ops, sheet=sheet, edge_soft_gate=edge_soft_gate)
    t_f32 = target_rgb.astype(np.float32)
    b_diff = t_f32 - np.asarray(before_im, dtype=np.float32)
    before_mae = float(np.abs(b_diff).mean())
    before_rmse = float(np.sqrt((b_diff * b_diff).mean()))

    base_01 = np.asarray(render_wash_mesh_with_paper(size, orig_ops[0], sheet=sheet), dtype=np.float32) / 255.0
    target_01 = t_f32 / 255.0
    target_mag_01 = patch_grad_mag(target_01) if hf_weight > 0.0 else None
    target_tex_std_01 = local_texture_std(target_01) if tex_weight > 0.0 else None
    before_tex_loss = (
        float(((local_texture_std(np.asarray(before_im, dtype=np.float32) / 255.0) - target_tex_std_01) ** 2).mean())
        if target_tex_std_01 is not None
        else 0.0
    )

    # Unified item storage: each op has (oi, box, u1, u2_or_None, u3_or_None, blend, dual_kind)
    # dual_kind: 0=single, 1=two_tone_granulation, 2=dual_hatch
    items = []
    init_rgb1 = []
    init_rgb2 = []
    init_rgb3 = []
    init_sc = []
    for i in range(1, len(orig_ops)):
        op = orig_ops[i]
        box, u1, u2 = render_hybrid_op_masks(size, op, sheet=sheet, edge_soft_gate=edge_soft_gate)
        l, t, r, b = box
        if r <= l or b <= t:
            continue
        if op["kind"] == "two_tone_granulation" and u2 is not None:
            dual_kind = 1
        elif op["kind"] == "hatch_cluster" and u2 is not None and "rgb2" in op:
            dual_kind = 2
        else:
            dual_kind = 0
        peak = float((u1 + u2).max()) if dual_kind > 0 else float(u1.max())
        if peak < 1e-4:
            continue
        u3 = (
            spatial_grad_weights(u1 + u2, box, float(op["grad_angle"]))
            if (dual_kind == 1 and "grad_angle" in op and "rgb_grad" in op)
            else None
        )
        items.append((i, box, u1, u2, u3, op.get("blend", "normal"), dual_kind))
        if dual_kind == 1:
            init_rgb1.append([c / 255.0 for c in op["rgb_valley"]])
            init_rgb2.append([c / 255.0 for c in op["rgb_peak"]])
            init_rgb3.append([c / 255.0 for c in op.get("rgb_grad", [0, 0, 0])])
        elif dual_kind == 2:
            init_rgb1.append([c / 255.0 for c in op["rgb"]])
            init_rgb2.append([c / 255.0 for c in op["rgb2"]])
            init_rgb3.append([0.0, 0.0, 0.0])
        else:
            init_rgb1.append([c / 255.0 for c in op["rgb"]])
            init_rgb2.append([0.0, 0.0, 0.0])
            init_rgb3.append([0.0, 0.0, 0.0])
        init_sc.append(float(np.clip(op["alpha"] / 255.0, 1.0 / 255.0, 1.0)))

    if not items:
        return orig_ops, {"accepted": False}

    if weight_map is not None:
        wm = np.maximum(0.25, weight_map.astype(np.float32))
        wm = wm / float(wm.mean())
        w_pix = (wm[:, :, None]) / float(h * w * 3)
    else:
        w_pix = np.full((1, 1, 1), 1.0 / float(h * w * 3), dtype=np.float32)

    huber_d = 10.0 / 255.0
    l2_w = 1.0 - l1_weight

    rgb1 = np.asarray(init_rgb1, dtype=np.float32)
    rgb2 = np.asarray(init_rgb2, dtype=np.float32)
    rgb3 = np.asarray(init_rgb3, dtype=np.float32)
    scale = np.asarray(init_sc, dtype=np.float32)

    m_r1, v_r1 = np.zeros_like(rgb1), np.zeros_like(rgb1)
    m_r2, v_r2 = np.zeros_like(rgb2), np.zeros_like(rgb2)
    m_r3, v_r3 = np.zeros_like(rgb3), np.zeros_like(rgb3)
    m_s, v_s = np.zeros_like(scale), np.zeros_like(scale)
    b1, b2, eps = 0.9, 0.999, 1e-8

    best_loss = float("inf")
    best_r1, best_r2, best_r3, best_sc = rgb1.copy(), rgb2.copy(), rgb3.copy(), scale.copy()

    for step_i in range(1, steps + 1):
        img = base_01.copy()
        cache = []
        eps_k = 1.0 / 255.0
        for idx, (_oi, (l, t, r, b), u1, u2, u3, blend, dual_kind) in enumerate(items):
            sub = img[t:b, l:r]
            cache.append(sub.copy())
            sc = scale[idx]
            if dual_kind > 0:
                av = (u1 * sc)[:, :, None]
                ap = (u2 * sc)[:, :, None]
                a3 = np.minimum(1.0, av + ap)
                c_mix = av * rgb1[idx][None, None, :] + ap * rgb2[idx][None, None, :]
                if u3 is not None:
                    c_mix = c_mix + (u3 * sc)[:, :, None] * rgb3[idx][None, None, :]
                if blend == "multiply":
                    img[t:b, l:r] = sub * (1.0 - a3) + sub * c_mix
                elif blend == "screen":
                    img[t:b, l:r] = sub + (1.0 - sub) * c_mix
                else:
                    img[t:b, l:r] = sub * (1.0 - a3) + c_mix
            else:
                a3 = (u1 * sc)[:, :, None]
                c = rgb1[idx][None, None, :]
                if blend == "km_glaze":
                    sub_s = np.maximum(eps_k, sub)
                    c_s = np.maximum(eps_k, c)
                    img[t:b, l:r] = np.exp((1.0 - a3) * np.log(sub_s) + a3 * np.log(c_s))
                elif blend == "multiply":
                    img[t:b, l:r] = sub * (1.0 - a3) + a3 * (sub * c)
                elif blend == "screen":
                    img[t:b, l:r] = sub + a3 * (1.0 - sub) * c
                else:
                    img[t:b, l:r] = sub * (1.0 - a3) + a3 * c

        diff = img - target_01
        abs_d = np.abs(diff)
        quad = abs_d <= huber_d
        mse = float((w_pix * diff * diff).sum())
        hub = float(
            (w_pix * np.where(quad, 0.5 * diff * diff / huber_d, abs_d - 0.5 * huber_d)).sum()
        )
        loss = l2_w * mse + l1_weight * hub

        d_mse = 2.0 * diff
        d_hub = np.where(quad, diff / huber_d, np.sign(diff))
        d_img = w_pix * (l2_w * d_mse + l1_weight * d_hub)

        if hf_weight > 0.0 and target_mag_01 is not None:
            hf_l, d_hf = hf_grad_loss_and_grad(img, target_mag_01)
            loss += hf_weight * hf_l
            d_img = d_img + hf_weight * d_hf

        if tex_weight > 0.0 and target_tex_std_01 is not None:
            tex_l, d_tex = stat_texture_loss_and_grad(img, target_tex_std_01)
            loss += tex_weight * tex_l
            d_img = d_img + tex_weight * d_tex

        if loss < best_loss:
            best_loss = loss
            best_r1, best_r2, best_r3, best_sc = rgb1.copy(), rgb2.copy(), rgb3.copy(), scale.copy()

        g_r1 = np.zeros_like(rgb1)
        g_r2 = np.zeros_like(rgb2)
        g_r3 = np.zeros_like(rgb3)
        g_s = np.zeros_like(scale)

        for idx in range(len(items) - 1, -1, -1):
            _oi, (l, t, r, b), u1, u2, u3, blend, dual_kind = items[idx]
            prev = cache[idx]
            d_sub = d_img[t:b, l:r]
            sc = scale[idx]
            if dual_kind > 0:
                av = (u1 * sc)[:, :, None]
                ap = (u2 * sc)[:, :, None]
                a3 = np.minimum(1.0, av + ap)
                rv = rgb1[idx][None, None, :]
                rp = rgb2[idx][None, None, :]
                rg = rgb3[idx][None, None, :]
                c_mix = av * rv + ap * rp
                u1_3 = u1[:, :, None]
                u2_3 = u2[:, :, None]
                ag = (u3 * sc)[:, :, None] if u3 is not None else None
                u3_3 = u3[:, :, None] if u3 is not None else None
                if ag is not None:
                    c_mix = c_mix + ag * rg
                if blend == "multiply":
                    g_r1[idx] = (d_sub * av * prev).sum(axis=(0, 1))
                    g_r2[idx] = (d_sub * ap * prev).sum(axis=(0, 1))
                    s_term = u1_3 * (rv - 1.0) + u2_3 * (rp - 1.0)
                    if ag is not None and u3_3 is not None:
                        g_r3[idx] = (d_sub * ag * prev).sum(axis=(0, 1))
                        s_term = s_term + u3_3 * rg
                    g_s[idx] = float((d_sub * prev * s_term).sum())
                    d_img[t:b, l:r] = d_sub * (1.0 - a3 + c_mix)
                elif blend == "screen":
                    om = 1.0 - prev
                    g_r1[idx] = (d_sub * av * om).sum(axis=(0, 1))
                    g_r2[idx] = (d_sub * ap * om).sum(axis=(0, 1))
                    s_term = u1_3 * rv + u2_3 * rp
                    if ag is not None and u3_3 is not None:
                        g_r3[idx] = (d_sub * ag * om).sum(axis=(0, 1))
                        s_term = s_term + u3_3 * rg
                    g_s[idx] = float((d_sub * om * s_term).sum())
                    d_img[t:b, l:r] = d_sub * (1.0 - c_mix)
                else:
                    g_r1[idx] = (d_sub * av).sum(axis=(0, 1))
                    g_r2[idx] = (d_sub * ap).sum(axis=(0, 1))
                    s_term = u1_3 * (rv - prev) + u2_3 * (rp - prev)
                    if ag is not None and u3_3 is not None:
                        g_r3[idx] = (d_sub * ag).sum(axis=(0, 1))
                        s_term = s_term + u3_3 * rg
                    g_s[idx] = float((d_sub * s_term).sum())
                    d_img[t:b, l:r] = d_sub * (1.0 - a3)
            else:
                a3 = (u1 * sc)[:, :, None]
                c = rgb1[idx][None, None, :]
                if blend == "km_glaze":
                    prev_s = np.maximum(eps_k, prev)
                    c_s = np.maximum(eps_k, c)
                    log_p = np.log(prev_s)
                    log_c = np.log(c_s)
                    out_k = np.exp((1.0 - a3) * log_p + a3 * log_c)
                    g_r1[idx] = (d_sub * out_k * (a3 / c_s) * (c >= eps_k)).sum(axis=(0, 1))
                    da = (d_sub * out_k * (log_c - log_p)).sum(axis=2)
                    g_s[idx] = float((da * u1).sum())
                    d_img[t:b, l:r] = d_sub * out_k * ((1.0 - a3) / prev_s) * (prev >= eps_k)
                elif blend == "multiply":
                    g_r1[idx] = (d_sub * a3 * prev).sum(axis=(0, 1))
                    da = (d_sub * prev * (c - 1.0)).sum(axis=2)
                    g_s[idx] = float((da * u1).sum())
                    d_img[t:b, l:r] = d_sub * (1.0 - a3 + a3 * c)
                elif blend == "screen":
                    om = 1.0 - prev
                    g_r1[idx] = (d_sub * a3 * om).sum(axis=(0, 1))
                    da = (d_sub * om * c).sum(axis=2)
                    g_s[idx] = float((da * u1).sum())
                    d_img[t:b, l:r] = d_sub * (1.0 - a3 * c)
                else:
                    g_r1[idx] = (d_sub * a3).sum(axis=(0, 1))
                    da = (d_sub * (c - prev)).sum(axis=2)
                    g_s[idx] = float((da * u1).sum())
                    d_img[t:b, l:r] = d_sub * (1.0 - a3)

        cos_m = 0.5 * (1.0 + np.cos(np.pi * (step_i - 1) / max(1, steps)))
        lr_r = lr_rgb * (0.15 + 0.85 * cos_m)
        lr_a = lr_alpha * (0.15 + 0.85 * cos_m)

        m_r1 = b1 * m_r1 + (1.0 - b1) * g_r1
        v_r1 = b2 * v_r1 + (1.0 - b2) * (g_r1 * g_r1)
        rgb1 = np.clip(
            rgb1 - lr_r * (m_r1 / (1.0 - b1**step_i)) / (np.sqrt(v_r1 / (1.0 - b2**step_i)) + eps),
            0.0,
            1.0,
        )
        m_r2 = b1 * m_r2 + (1.0 - b1) * g_r2
        v_r2 = b2 * v_r2 + (1.0 - b2) * (g_r2 * g_r2)
        rgb2 = np.clip(
            rgb2 - lr_r * (m_r2 / (1.0 - b1**step_i)) / (np.sqrt(v_r2 / (1.0 - b2**step_i)) + eps),
            0.0,
            1.0,
        )
        m_r3 = b1 * m_r3 + (1.0 - b1) * g_r3
        v_r3 = b2 * v_r3 + (1.0 - b2) * (g_r3 * g_r3)
        rgb3 = np.clip(
            rgb3 - (lr_r * 0.7) * (m_r3 / (1.0 - b1**step_i)) / (np.sqrt(v_r3 / (1.0 - b2**step_i)) + eps),
            -64.0 / 255.0,
            64.0 / 255.0,
        )
        m_s = b1 * m_s + (1.0 - b1) * g_s
        v_s = b2 * v_s + (1.0 - b2) * (g_s * g_s)
        scale = np.clip(
            scale - lr_a * (m_s / (1.0 - b1**step_i)) / (np.sqrt(v_s / (1.0 - b2**step_i)) + eps),
            1.0 / 255.0,
            1.0,
        )

    cand_ops = [dict(op) for op in orig_ops]
    for idx, (oi, _box, _u1, _u2, u3, bl, dual_kind) in enumerate(items):
        if dual_kind == 1:
            cand_ops[oi]["rgb_valley"] = np.rint(np.clip(best_r1[idx], 0.0, 1.0) * 255.0).astype(int).tolist()
            cand_ops[oi]["rgb_peak"] = np.rint(np.clip(best_r2[idx], 0.0, 1.0) * 255.0).astype(int).tolist()
            if u3 is not None:
                cand_ops[oi]["rgb_grad"] = np.rint(np.clip(best_r3[idx] * 255.0, -64.0, 64.0)).astype(int).tolist()
        elif dual_kind == 2:
            cand_ops[oi]["rgb"] = np.rint(np.clip(best_r1[idx], 0.0, 1.0) * 255.0).astype(int).tolist()
            cand_ops[oi]["rgb2"] = np.rint(np.clip(best_r2[idx], 0.0, 1.0) * 255.0).astype(int).tolist()
        else:
            lo_c = 1.0 if bl == "km_glaze" else 0.0
            cand_ops[oi]["rgb"] = np.rint(np.clip(best_r1[idx] * 255.0, lo_c, 255.0)).astype(int).tolist()
        cand_ops[oi]["alpha"] = int(np.clip(round(float(best_sc[idx]) * 255.0), 1, 255))

    after_im = replay_wet_hybrid(size, cand_ops, sheet=sheet, edge_soft_gate=edge_soft_gate)
    a_diff = t_f32 - np.asarray(after_im, dtype=np.float32)
    after_mae = float(np.abs(a_diff).mean())
    after_rmse = float(np.sqrt((a_diff * a_diff).mean()))

    after_tex_loss = (
        float(((local_texture_std(np.asarray(after_im, dtype=np.float32) / 255.0) - target_tex_std_01) ** 2).mean())
        if target_tex_std_01 is not None
        else 0.0
    )
    accepted = (after_mae < before_mae - 1e-3) and (after_rmse <= before_rmse + 0.10)
    if (not accepted) and (tex_weight > 0.0) and (target_tex_std_01 is not None):
        # Allow tiny pixel-phase slack if phase-invariant statistical texture loss improved clearly
        accepted = (after_tex_loss < before_tex_loss * 0.96) and (after_mae <= before_mae + 0.08) and (after_rmse <= before_rmse + 0.15)
    return (cand_ops if accepted else orig_ops), {
        "accepted": accepted,
        "before_mae": round(before_mae, 3),
        "after_mae": round(after_mae if accepted else before_mae, 3),
        "before_rmse": round(before_rmse, 3),
        "after_rmse": round(after_rmse if accepted else before_rmse, 3),
        "before_tex_loss": round(before_tex_loss, 6),
        "after_tex_loss": round(after_tex_loss if accepted else before_tex_loss, 6),
        "elapsed_s": round(perf_counter() - t0, 2),
    }
