"""Architecture C: Structure-Tensor Flow + Dry-Paper Grain Stroke Pipeline (v3).

Designed for high-grain / dry-media / impasto artworks (pastels, charcoal,
directional oil brushwork) with four physically motivated stages:
1. Adaptive paper/canvas substrate (``scan_canvas_texture`` + ``sheet_from_scan``)
   with optional low-frequency underpainting wash.
2. Structure-tensor tangent flow ``(tx, ty)`` + directional coherence ``c`` +
   grain-suppressed structural edge map.
3. Four-stage coarse -> mid -> fine -> high-coherence contour dry-flow strokes:
   - Progressive paper-tooth pressure: heavier pressure in coarse underpainting
     (fills base value cleanly), lighter pressure in mid/fine/contour stages
     (catches paper peaks for authentic chalk/pastel grain).
   - Multi-bristle directional streaks integrated along tangent flow with color
     boundary stopping.
4. Built-in exact premultiplied Porter-Duff analytic-gradient global RGB+Alpha
   refit over all committed ``dry_flow`` strokes (zero extra ops, strict discrete
   replay acceptance guard).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from canvas_analysis import _gauss_blur_f32, scan_canvas_texture
from paper import sheet_from_scan


def compute_tangent_flow(
    src_rgb: np.ndarray, *, smooth_sigma: float = 2.5, tensor_sigma: float = 5.0
):
    """Compute dominant tangent flow (tx, ty), coherence in [0, 1], and normalized edge."""
    rgb = src_rgb.astype(np.float32)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    g_clean = _gauss_blur_f32(gray, smooth_sigma)
    gy, gx = np.gradient(g_clean)
    grad_mag = np.hypot(gx, gy)
    g90 = max(1.0, float(np.percentile(grad_mag, 90)))
    edge_norm = np.clip(grad_mag / g90, 0.0, 2.0).astype(np.float32)

    jxx = _gauss_blur_f32(gx * gx, tensor_sigma)
    jxy = _gauss_blur_f32(gx * gy, tensor_sigma)
    jyy = _gauss_blur_f32(gy * gy, tensor_sigma)

    tmp = np.sqrt(np.maximum(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    lam1 = 0.5 * (jxx + jyy + tmp)
    lam2 = 0.5 * (jxx + jyy - tmp)
    coherence = np.clip((lam1 - lam2) / (lam1 + lam2 + 1e-4), 0.0, 1.0).astype(np.float32)

    grad_angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    tang_angle = grad_angle + 0.5 * np.pi
    tx = np.cos(tang_angle).astype(np.float32)
    ty = np.sin(tang_angle).astype(np.float32)
    return tx, ty, coherence, edge_norm


def _trace_flow_points(
    cx: float,
    cy: float,
    tx: np.ndarray,
    ty: np.ndarray,
    target_smooth: np.ndarray,
    *,
    half_steps: int,
    step_len: float,
    color_stop_thresh: float = 42.0,
) -> list[list[float]]:
    """Integrate a short polyline bilaterally along the tangent flow, stopping at color edges."""
    h, w = tx.shape
    seed_col = target_smooth[int(np.clip(round(cy), 0, h - 1)), int(np.clip(round(cx), 0, w - 1))]

    def walk(sign: float) -> list[list[float]]:
        pts = []
        x, y = float(cx), float(cy)
        prev_dx, prev_dy = 0.0, 0.0
        for _ in range(half_steps):
            ix = int(np.clip(round(x), 0, w - 1))
            iy = int(np.clip(round(y), 0, h - 1))
            dx, dy = float(tx[iy, ix]) * sign, float(ty[iy, ix]) * sign
            if prev_dx != 0.0 or prev_dy != 0.0:
                if dx * prev_dx + dy * prev_dy < 0.0:
                    dx, dy = -dx, -dy
            nx = x + dx * step_len
            ny = y + dy * step_len
            if nx < 1 or nx >= w - 1 or ny < 1 or ny >= h - 1:
                break
            c_now = target_smooth[int(round(ny)), int(round(nx))]
            if float(np.linalg.norm(c_now - seed_col)) > color_stop_thresh:
                break
            pts.append([round(nx, 1), round(ny, 1)])
            x, y = nx, ny
            prev_dx, prev_dy = dx, dy
        return pts

    back = walk(-1.0)
    fwd = walk(1.0)
    back.reverse()
    return back + [[round(float(cx), 1), round(float(cy), 1)]] + fwd


def render_dry_flow_op(
    size: tuple[int, int],
    op: dict,
    sheet=None,
) -> tuple[tuple[int, int, int, int], Image.Image]:
    """Render one ``dry_flow`` stroke with multi-bristle texture + progressive paper tooth."""
    w_img, h_img = size
    pts = op["points"]
    if len(pts) < 2:
        return (0, 0, 0, 0), Image.new("RGBA", (0, 0))
    width = max(1.4, float(op["width"]))
    bristles = max(1, int(op.get("bristles", 5)))
    alpha = int(np.clip(op.get("alpha", 220), 1, 255))
    tooth_scale = float(np.clip(op.get("tooth_scale", 1.0), 0.0, 1.0))
    rgb = tuple(int(np.clip(c, 0, 255)) for c in op["rgb"])

    arr = np.asarray(pts, dtype=np.float32)
    pad = int(math.ceil(width * 0.85)) + 3
    l = max(0, int(math.floor(arr[:, 0].min())) - pad)
    t = max(0, int(math.floor(arr[:, 1].min())) - pad)
    r = min(w_img, int(math.ceil(arr[:, 0].max())) + pad + 1)
    b = min(h_img, int(math.ceil(arr[:, 1].max())) + pad + 1)
    if r <= l or b <= t:
        return (l, t, l, t), Image.new("RGBA", (0, 0))

    pw, ph = r - l, b - t
    mask = Image.new("L", (pw, ph), 0)
    draw = ImageDraw.Draw(mask)

    tang = np.zeros_like(arr)
    tang[0] = arr[1] - arr[0]
    tang[-1] = arr[-1] - arr[-2]
    if len(arr) > 2:
        tang[1:-1] = arr[2:] - arr[:-2]
    nrm = np.maximum(1e-4, np.linalg.norm(tang, axis=1, keepdims=True))
    tang = tang / nrm
    normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1)

    strand_w = max(1, int(round(width / max(1.5, bristles * 0.50))))
    if bristles == 1:
        offsets = [0.0]
    else:
        offsets = np.linspace(-0.42 * width, 0.42 * width, bristles).tolist()

    seed = int(round(arr[0, 0] * 31 + arr[0, 1] * 17 + width * 13)) & 0xFFFF
    rng = np.random.default_rng(seed)

    for off in offsets:
        dist_frac = abs(off) / max(1.0, 0.45 * width)
        strand_a = int(
            np.clip(round(alpha * (0.96 - 0.32 * dist_frac) * rng.uniform(0.78, 1.04)), 16, 255)
        )
        jitter = rng.uniform(-0.10 * width, 0.10 * width)
        lpts = [
            (float(p[0] + n[0] * (off + jitter) - l), float(p[1] + n[1] * (off + jitter) - t))
            for p, n in zip(arr, normal)
        ]
        if len(lpts) >= 4 and dist_frac > 0.65:
            lpts = lpts[1:-1]
        draw.line(lpts, fill=strand_a, width=strand_w, joint="curve")

    patch = Image.new("RGBA", (pw, ph), (*rgb, 0))
    patch.putalpha(mask)

    # Apply progressive dry-media paper tooth interaction
    if sheet is not None and tooth_scale > 0.02:
        dry_patch = sheet.apply(patch.copy(), "dry", origin=(l, t))
        if tooth_scale >= 0.98:
            patch = dry_patch
        else:
            a_raw = np.asarray(patch.getchannel("A"), dtype=np.float32)
            a_dry = np.asarray(dry_patch.getchannel("A"), dtype=np.float32)
            a_mix = np.clip(np.rint((1.0 - tooth_scale) * a_raw + tooth_scale * a_dry), 0, 255).astype(np.uint8)
            patch.putalpha(Image.fromarray(a_mix, mode="L"))

    return (l, t, r, b), patch


def _solve_best_rgb_alpha(
    canvas_sub: np.ndarray,
    target_sub: np.ndarray,
    unit_a: np.ndarray,
    alpha_grid: tuple[int, ...] = (96, 150, 210, 255),
) -> tuple[float, list[int], int]:
    """Closed-form optimal RGB + alpha for normal compositing over canvas_sub."""
    m = unit_a
    if float((m * m).sum()) < 0.5:
        return 0.0, [128, 128, 128], 160
    delta = target_sub - canvas_sub
    best_gain = 0.0
    best_rgb = [128, 128, 128]
    best_a = 160
    for a_int in alpha_grid:
        k = a_int / 255.0
        a = np.clip(m * k, 0.0, 1.0)
        den = float((a * a).sum())
        if den < 0.25:
            continue
        num = (a[:, :, None] * (delta + a[:, :, None] * canvas_sub)).sum(axis=(0, 1))
        c = np.clip(np.rint(num / den), 0.0, 255.0)
        eff = a[:, :, None] * (c[None, None, :] - canvas_sub)
        gain = float((eff * (2.0 * delta - eff)).sum())
        if gain > best_gain:
            best_gain = gain
            best_rgb = c.astype(int).tolist()
            best_a = int(a_int)
    return best_gain, best_rgb, best_a


def replay_dry_flow(base_im: Image.Image, ops: list[dict], sheet=None) -> Image.Image:
    """Exact deterministic replay of dry_flow operations."""
    canvas = base_im.convert("RGBA")
    size = canvas.size
    for op in ops:
        box, patch = render_dry_flow_op(size, op, sheet=sheet)
        if box[2] > box[0] and box[3] > box[1]:
            canvas.alpha_composite(patch, box[:2])
    return canvas.convert("RGB")


def refit_dry_flow_ops(
    base_im: Image.Image,
    ops: list[dict],
    target_rgb: np.ndarray,
    *,
    sheet=None,
    steps: int = 35,
    lr_rgb: float = 0.04,
    lr_alpha: float = 0.035,
    l1_weight: float = 0.50,
) -> tuple[list[dict], dict]:
    """Joint analytic-gradient RGB+Alpha refit over all dry_flow ops (fixed geometry)."""
    if not ops or steps <= 0:
        return ops, {"accepted": False}
    t0 = perf_counter()
    w, h = base_im.size
    orig_ops = [dict(op) for op in ops]

    before_im = replay_dry_flow(base_im, orig_ops, sheet=sheet)
    t_f32 = target_rgb.astype(np.float32)
    b_diff = t_f32 - np.asarray(before_im, dtype=np.float32)
    before_mae = float(np.abs(b_diff).mean())
    before_rmse = float(np.sqrt((b_diff * b_diff).mean()))

    # Pre-extract exact unit masks (with paper tooth baked in!)
    items = []
    init_rgb = []
    init_sc = []
    for i, op in enumerate(orig_ops):
        probe = dict(op)
        probe["alpha"] = 255
        box, patch = render_dry_flow_op((w, h), probe, sheet=sheet)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        u = np.asarray(patch.getchannel("A"), dtype=np.float32) / 255.0
        if float(u.max()) < 1e-4:
            continue
        items.append((i, box, u))
        init_rgb.append([c / 255.0 for c in op["rgb"]])
        init_sc.append(float(np.clip(op["alpha"] / 255.0, 0.0, 1.0)))

    if not items:
        return orig_ops, {"accepted": False}

    base_01 = np.asarray(base_im.convert("RGB"), dtype=np.float32) / 255.0
    target_01 = t_f32 / 255.0
    inv_n = 1.0 / float(h * w * 3)
    huber_d = 12.0 / 255.0
    l2_w = 1.0 - l1_weight

    rgb = np.asarray(init_rgb, dtype=np.float32)
    scale = np.asarray(init_sc, dtype=np.float32)
    m_r = np.zeros_like(rgb)
    v_r = np.zeros_like(rgb)
    m_s = np.zeros_like(scale)
    v_s = np.zeros_like(scale)
    b1, b2, eps = 0.9, 0.999, 1e-8

    best_loss = float("inf")
    best_rgb = rgb.copy()
    best_sc = scale.copy()

    for step_i in range(1, steps + 1):
        # Forward sequential normal compositing directly on canvas I
        I = base_01.copy()
        cache = []
        for idx, (_op_i, (l, t, r, b), u) in enumerate(items):
            I_sub = I[t:b, l:r]
            cache.append(I_sub.copy())
            a = u * scale[idx]
            a3 = a[:, :, None]
            I[t:b, l:r] = I_sub * (1.0 - a3) + a3 * rgb[idx][None, None, :]

        diff = I - target_01
        abs_d = np.abs(diff)
        mse = float((diff * diff).sum()) * inv_n
        quad = abs_d <= huber_d
        hub = float(np.where(quad, 0.5 * diff * diff / huber_d, abs_d - 0.5 * huber_d).sum()) * inv_n
        loss = l2_w * mse + l1_weight * hub
        if loss < best_loss:
            best_loss = loss
            best_rgb = rgb.copy()
            best_sc = scale.copy()

        # Analytic backward pass
        d_mse = 2.0 * diff
        d_hub = np.where(quad, diff / huber_d, np.sign(diff))
        dI = inv_n * (l2_w * d_mse + l1_weight * d_hub)

        g_r = np.zeros_like(rgb)
        g_s = np.zeros_like(scale)
        for idx in range(len(items) - 1, -1, -1):
            _op_i, (l, t, r, b), u = items[idx]
            I_prev = cache[idx]
            dI_sub = dI[t:b, l:r]
            a = u * scale[idx]
            g_r[idx] = (dI_sub * a[:, :, None]).sum(axis=(0, 1))
            da = (dI_sub * (rgb[idx][None, None, :] - I_prev)).sum(axis=2)
            g_s[idx] = float((da * u).sum())
            dI[t:b, l:r] = dI_sub * (1.0 - a[:, :, None])

        cos_m = 0.5 * (1.0 + np.cos(np.pi * (step_i - 1) / max(1, steps)))
        lr_r = lr_rgb * (0.15 + 0.85 * cos_m)
        lr_a = lr_alpha * (0.15 + 0.85 * cos_m)

        m_r = b1 * m_r + (1.0 - b1) * g_r
        v_r = b2 * v_r + (1.0 - b2) * (g_r * g_r)
        rgb = np.clip(
            rgb - lr_r * (m_r / (1.0 - b1**step_i)) / (np.sqrt(v_r / (1.0 - b2**step_i)) + eps),
            0.0,
            1.0,
        )
        m_s = b1 * m_s + (1.0 - b1) * g_s
        v_s = b2 * v_s + (1.0 - b2) * (g_s * g_s)
        scale = np.clip(
            scale - lr_a * (m_s / (1.0 - b1**step_i)) / (np.sqrt(v_s / (1.0 - b2**step_i)) + eps),
            0.0,
            1.0,
        )

    cand_ops = [dict(op) for op in orig_ops]
    for idx, (op_i, _box, _u) in enumerate(items):
        cand_ops[op_i]["rgb"] = np.rint(np.clip(best_rgb[idx], 0.0, 1.0) * 255.0).astype(int).tolist()
        cand_ops[op_i]["alpha"] = int(np.clip(round(float(best_sc[idx]) * 255.0), 1, 255))

    after_im = replay_dry_flow(base_im, cand_ops, sheet=sheet)
    a_diff = t_f32 - np.asarray(after_im, dtype=np.float32)
    after_mae = float(np.abs(a_diff).mean())
    after_rmse = float(np.sqrt((a_diff * a_diff).mean()))

    accepted = (after_mae < before_mae - 1e-3) and (after_rmse <= before_rmse + 0.15)
    return (cand_ops if accepted else orig_ops), {
        "accepted": accepted,
        "before_mae": round(before_mae, 3),
        "after_mae": round(after_mae if accepted else before_mae, 3),
        "before_rmse": round(before_rmse, 3),
        "after_rmse": round(after_rmse if accepted else before_rmse, 3),
        "elapsed_s": round(perf_counter() - t0, 2),
    }


def run_dry_flow_pipeline(
    src_path: Path,
    out_dir: Path,
    *,
    budget: int = 420,
    underpaint_blend: float = 0.55,
    use_contour_stage: bool = True,
    use_global_refit: bool = True,
    progressive_tooth: bool = True,
    seed: int = 1,
) -> dict:
    """Run Architecture C v3 (Dry-Grain + Tangent-Flow + Contour + Global Refit)."""
    t0 = perf_counter()
    src_im = Image.open(src_path).convert("RGB")
    src_rgb = np.asarray(src_im, dtype=np.uint8)
    h, w = src_rgb.shape[:2]

    tex_scan = scan_canvas_texture(src_rgb, extract_tile=True)
    sheet = sheet_from_scan(tex_scan, (w, h), seed=seed)
    if sheet is not None:
        paper_im = sheet.base()
    else:
        tone = tuple(int(c) for c in tex_scan["estimated_profile"]["tone"])
        paper_im = Image.new("RGB", (w, h), tone)

    if underpaint_blend > 0.0:
        gx = max(4, min(8, round(8 * w / max(w, h))))
        gy = max(4, min(8, round(8 * h / max(w, h))))
        wash_im = src_im.resize((gx, gy), Image.Resampling.BOX).resize(
            (w, h), Image.Resampling.BICUBIC
        )
        b_arr = (
            (1.0 - underpaint_blend) * np.asarray(paper_im, dtype=np.float32)
            + underpaint_blend * np.asarray(wash_im, dtype=np.float32)
        )
        base_im = Image.fromarray(np.clip(np.rint(b_arr), 0, 255).astype(np.uint8))
    else:
        base_im = paper_im

    grain_s = float(tex_scan["grain_sigma"])
    smooth_s = float(np.clip(1.2 + grain_s / 8.0, 1.4, 3.0))
    target_f32 = src_rgb.astype(np.float32)
    target_smooth = np.stack(
        [_gauss_blur_f32(target_f32[:, :, ch], smooth_s) for ch in range(3)], axis=2
    )
    tx, ty, coherence, edge_norm = compute_tangent_flow(
        src_rgb, smooth_sigma=smooth_s, tensor_sigma=5.0
    )
    contour_weight = (0.35 + 2.2 * coherence * edge_norm).astype(np.float32)

    canvas = np.asarray(base_im, dtype=np.float32)
    rng = np.random.default_rng(seed + 42)
    side = min(w, h)

    if use_contour_stage:
        n_coarse = max(24, int(round(budget * 0.26)))
        n_mid = max(36, int(round(budget * 0.34)))
        n_fine = max(24, int(round(budget * 0.22)))
        n_contour = max(16, budget - n_coarse - n_mid - n_fine)
    else:
        n_coarse = max(24, int(round(budget * 0.30)))
        n_mid = max(36, int(round(budget * 0.42)))
        n_fine = max(24, budget - n_coarse - n_mid)
        n_contour = 0

    t_c = 0.42 if progressive_tooth else 1.0
    t_m = 0.78 if progressive_tooth else 1.0
    t_f = 1.00
    stages = [
        ("coarse", n_coarse, max(18.0, side * 0.062), 5, max(5.5, side * 0.019), 58.0, 7, t_c, (150, 210, 250), False),
        ("mid", n_mid, max(7.5, side * 0.025), 4, max(3.5, side * 0.011), 44.0, 5, t_m, (120, 185, 240), False),
        ("fine", n_fine, max(3.2, side * 0.010), 3, max(2.2, side * 0.006), 34.0, 3, t_f, (110, 180, 245), False),
    ]
    if n_contour > 0:
        stages.append(
            ("contour", n_contour, max(2.0, side * 0.0065), 4, max(2.0, side * 0.0055), 32.0, 2, 0.90, (140, 200, 255), True)
        )

    ops: list[dict] = []
    before_mae = float(np.abs(target_f32 - canvas).mean())

    for st_name, st_budget, base_w, half_steps, step_len, col_stop, bristles, t_sc, a_grid, is_contour in stages:
        accepted = 0
        trials = 0
        max_trials = st_budget * 3
        while accepted < st_budget and trials < max_trials:
            trials += 1
            err_map = np.abs(target_smooth - canvas).mean(axis=2)
            score_map = (err_map * contour_weight) if is_contour else err_map
            flat_s = score_map.ravel()
            p93 = float(np.percentile(flat_s, 93))
            hot_idx = np.flatnonzero(flat_s >= max(6.0, p93))
            if len(hot_idx) == 0:
                break

            pick_n = min(8, len(hot_idx))
            chosen = rng.choice(hot_idx, size=pick_n, replace=False)

            best_op = None
            best_gain = 1e-3
            best_patch_info = None

            for idx_px in chosen:
                cy = int(idx_px // w)
                cx = int(idx_px % w)
                w_var = base_w * float(rng.uniform(0.80, 1.22))
                pts = _trace_flow_points(
                    cx,
                    cy,
                    tx,
                    ty,
                    target_smooth,
                    half_steps=half_steps,
                    step_len=step_len,
                    color_stop_thresh=col_stop,
                )
                if len(pts) < 2:
                    continue
                probe_op = {
                    "kind": "dry_flow",
                    "stage": st_name,
                    "points": pts,
                    "width": round(w_var, 2),
                    "bristles": bristles,
                    "tooth_scale": round(t_sc, 2),
                    "alpha": 255,
                    "rgb": [128, 128, 128],
                }
                box, probe_patch = render_dry_flow_op((w, h), probe_op, sheet=sheet)
                l, t, r, b = box
                if r <= l or b <= t:
                    continue
                unit_a = np.asarray(probe_patch.getchannel("A"), dtype=np.float32) / 255.0
                gain, opt_rgb, opt_a = _solve_best_rgb_alpha(
                    canvas[t:b, l:r], target_f32[t:b, l:r], unit_a, alpha_grid=a_grid
                )
                if gain > best_gain:
                    best_gain = gain
                    best_op = {**probe_op, "rgb": opt_rgb, "alpha": opt_a}
                    best_patch_info = (box, unit_a * (opt_a / 255.0), np.asarray(opt_rgb, dtype=np.float32))

            if best_op is None or best_patch_info is None:
                continue
            (l, t, r, b), a_eff, c_vec = best_patch_info
            a3 = a_eff[:, :, None]
            canvas[t:b, l:r] = canvas[t:b, l:r] * (1.0 - a3) + a3 * c_vec[None, None, :]
            ops.append(best_op)
            accepted += 1

    refit_stats = {"accepted": False}
    if use_global_refit:
        ops, refit_stats = refit_dry_flow_ops(base_im, ops, src_rgb, sheet=sheet, steps=35)

    replayed = replay_dry_flow(base_im, ops, sheet=sheet)
    rec_f32 = np.asarray(replayed, dtype=np.float32)
    diff = target_f32 - rec_f32
    mae = float(np.abs(diff).mean())
    rmse = float(np.sqrt((diff * diff).mean()))
    diff_low = np.stack([_gauss_blur_f32(diff[:, :, c], 3.0) for c in range(3)], axis=2)
    low_rmse = float(np.sqrt((diff_low * diff_low).mean()))

    out_dir.mkdir(parents=True, exist_ok=True)
    replayed.save(out_dir / "preview.png")
    base_im.save(out_dir / "paper_base.png")
    (out_dir / "operations.json").write_text(json.dumps(ops, indent=2), encoding="utf-8")
    tex_save = {k: v for k, v in tex_scan.items() if k != "tile_f32"}
    report = {
        "source": str(src_path),
        "arch": "C_dry_flow_v3",
        "size": [w, h],
        "ops": len(ops),
        "before_mae": round(before_mae, 3),
        "final_mae": round(mae, 3),
        "final_rmse": round(rmse, 3),
        "low_freq_rmse": round(low_rmse, 3),
        "refit": refit_stats,
        "paper_scan": tex_save,
        "seconds": round(perf_counter() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
