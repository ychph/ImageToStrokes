"""Arch B-Hybrid op primitives, deterministic mask rendering, compositing, and replay."""

from __future__ import annotations

import math

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from paper import Sheet
from wet_hybrid_b.brushes_v2 import render_ribbon_stroke_mask
from wet_wash_d import (
    _apply_paper_tooth_to_mask,
    _crop_sheet,
    _render_wash_mesh,
)


def render_wash_mesh_with_paper(
    size: tuple[int, int],
    op: dict,
    sheet: Sheet | None = None,
) -> Image.Image:
    """Render Layer-1 wash_mesh with optional deterministic coldpress paper relief."""
    base_im = _render_wash_mesh(size, op)
    relief = float(op.get("paper_relief", 0.0))
    if sheet is None or relief <= 0.01:
        return base_im
    light_im = sheet.light
    if light_im.size != size:
        light_im = light_im.resize(size, Image.Resampling.BILINEAR)
    arr = np.asarray(base_im, dtype=np.float32)
    delta = (np.asarray(light_im, dtype=np.float32) - 128.0) * relief
    out = np.clip(np.rint(arr + delta[:, :, None]), 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def _fast_dry_tooth(
    mask_u8: np.ndarray,
    box: tuple[int, int, int, int],
    sheet: Sheet | None,
    *,
    mix: float = 0.35,
    granulation: float = 0.0,
) -> np.ndarray:
    """Pure-NumPy vectorized dry-media paper tooth + valley granulation (exact & ~50x faster than PIL)."""
    u_raw = mask_u8.astype(np.float32) * (1.0 / 255.0)
    if sheet is None or (mix <= 0.01 and granulation <= 0.02):
        return u_raw
    l, t, r, b = box
    z = np.asarray(sheet.height.crop((l, t, r, b)), dtype=np.float32)
    u = u_raw
    if granulation > 0.02:
        valley = np.clip((136.0 - z) * (1.0 / 68.0), 0.0, 1.0)
        peak = np.clip((z - 130.0) * (1.0 / 68.0), 0.0, 1.0)
        u = np.clip(u_raw * (1.0 + granulation * 0.85 * valley - granulation * 0.78 * peak), 0.0, 1.0)
    if mix > 0.01:
        tooth = float(sheet.profile.tooth)
        contact = 1.0 - tooth * np.clip((154.0 - z) * (1.0 / 84.0), 0.0, 1.0)
        u = np.clip((1.0 - mix) * u + mix * (u * contact), 0.0, 1.0)
    return u.astype(np.float32)


def valley_peak_weights(
    u: np.ndarray,
    box: tuple[int, int, int, int],
    sheet: Sheet | None,
    *,
    contrast: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Split unit mask ``u`` into paper valley & peak weights with ``u_v + u_p == u``."""
    if sheet is None or u.size == 0:
        half = (u * 0.5).astype(np.float32)
        return half, half
    l, t, r, b = box
    z = np.asarray(sheet.height.crop((l, t, r, b)), dtype=np.float32)
    h_norm = np.clip((z - 128.0) / 52.0, -1.0, 1.0)
    p_frac = np.clip(0.5 + 0.5 * float(contrast) * h_norm, 0.05, 0.95)
    v_frac = 1.0 - p_frac
    return (u * v_frac).astype(np.float32), (u * p_frac).astype(np.float32)


def _render_bezier_unit_mask(
    size: tuple[int, int],
    arcs: list[dict],
    *,
    supersample: int = 2,
    sheet: Sheet | None = None,
    tooth_mix: float = 0.12,
    granulation: float = 0.0,
) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """Fast exact tight-bbox variable-width quadratic Bezier unit mask in [0, 1]."""
    w_img, h_img = size
    k = max(1, int(supersample))
    sample_pts: list[tuple[float, float]] = []
    sample_r: list[float] = []

    for arc in arcs:
        p0, p1, p2 = [np.asarray(pt, dtype=np.float64) for pt in arc["points"]]
        w0, w1, w2 = [float(wv) for wv in arc["widths"]]
        arc_len = float(np.linalg.norm(p1 - p0) + np.linalg.norm(p2 - p1))
        steps = max(4, min(32, int(math.ceil(arc_len / 2.2))))
        u = np.linspace(0.0, 1.0, steps + 1)
        b0 = (1.0 - u) ** 2
        b1 = 2.0 * (1.0 - u) * u
        b2 = u**2
        xy = b0[:, None] * p0 + b1[:, None] * p1 + b2[:, None] * p2
        wu = np.maximum(0.5, b0 * w0 + b1 * w1 + b2 * w2)
        start_i = 1 if sample_pts else 0
        for j in range(start_i, len(u)):
            sample_pts.append((float(xy[j, 0]), float(xy[j, 1])))
            sample_r.append(max(0.35, 0.5 * float(wu[j])))

    if len(sample_pts) < 2:
        return (0, 0, 0, 0), np.zeros((0, 0), dtype=np.float32)

    xs = [p[0] for p in sample_pts]
    ys = [p[1] for p in sample_pts]
    pad = int(math.ceil(max(sample_r))) + 2
    l = max(0, int(math.floor(min(xs))) - pad)
    t = max(0, int(math.floor(min(ys))) - pad)
    r = min(w_img, int(math.ceil(max(xs))) + pad + 1)
    b = min(h_img, int(math.ceil(max(ys))) + pad + 1)
    if r <= l or b <= t:
        return (l, t, l, t), np.zeros((0, 0), dtype=np.float32)

    pw, ph = r - l, b - t
    hi_mask = Image.new("L", (pw * k, ph * k), 0)
    md = ImageDraw.Draw(hi_mask)
    lpts = [((px - l) * k + 0.5 * k, (py - t) * k + 0.5 * k) for px, py in sample_pts]
    rad_hi = [max(0.35, rv * k - 0.35) for rv in sample_r]

    for (px, py), rv in zip(lpts, rad_hi):
        md.ellipse((px - rv, py - rv, px + rv, py + rv), fill=255)
    for (x0, y0), r0, (x1, y1), r1 in zip(lpts, rad_hi, lpts[1:], rad_hi[1:]):
        dx, dy = x1 - x0, y1 - y0
        seg = math.hypot(dx, dy)
        if seg <= 1e-4:
            continue
        nx, ny = -dy / seg, dx / seg
        md.polygon(
            [
                (x0 + nx * r0, y0 + ny * r0),
                (x1 + nx * r1, y1 + ny * r1),
                (x1 - nx * r1, y1 - ny * r1),
                (x0 - nx * r0, y0 - ny * r0),
            ],
            fill=255,
        )

    mask_im = hi_mask.resize((pw, ph), Image.Resampling.LANCZOS) if k > 1 else hi_mask
    m_u8 = np.asarray(mask_im, dtype=np.uint8)
    u = _apply_paper_tooth_to_mask(
        m_u8, (l, t, r, b), sheet, mode="dry", mix=tooth_mix, granulation=granulation
    )
    return (l, t, r, b), u


def spatial_grad_weights(
    u: np.ndarray,
    box: tuple[int, int, int, int],
    grad_angle: float | None,
) -> np.ndarray | None:
    """Return zero-mean signed spatial ramp ``u * s_c`` along ``grad_angle`` for gradient washes."""
    if grad_angle is None or u.size == 0:
        return None
    l, t, r, b = box
    ph, pw = b - t, r - l
    if ph < 2 or pw < 2:
        return None
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    xn = (xx / max(1.0, float(pw - 1))) * 2.0 - 1.0
    yn = (yy / max(1.0, float(ph - 1))) * 2.0 - 1.0
    s_raw = xn * math.cos(float(grad_angle)) + yn * math.sin(float(grad_angle))
    u_sum = float(u.sum())
    if u_sum < 1e-4:
        return None
    s_mean = float((u * s_raw).sum()) / u_sum
    s_c = np.clip(s_raw - s_mean, -1.0, 1.0)
    return (u * s_c).astype(np.float32)


def render_hybrid_op_masks(
    size: tuple[int, int],
    op: dict,
    *,
    sheet: Sheet | None = None,
    edge_soft_gate: np.ndarray | None = None,
) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray | None]:
    """Return ``(box, u_primary, u_secondary)`` for any Layer 2-4 Arch B-Hybrid op.

    For ``two_tone_granulation``, returns ``(box, u_valley, u_peak)``.
    For all single-color ops, returns ``(box, u, None)``.
    """
    w_img, h_img = size
    kind = op["kind"]

    if kind in ("two_tone_granulation", "fine_shape"):
        pts = np.asarray(op["points"], dtype=np.int32)
        if len(pts) < 3:
            return (0, 0, 0, 0), np.zeros((0, 0), dtype=np.float32), None
        s_tight = float(op.get("sigma_tight", 0.9 if kind == "two_tone_granulation" else 0.35))
        s_wide = float(op.get("sigma_wide", 4.5 if kind == "two_tone_granulation" else 0.35))
        pad = int(math.ceil(max(s_tight, s_wide) * 2.4)) + 2
        l = max(0, int(pts[:, 0].min()) - pad)
        t = max(0, int(pts[:, 1].min()) - pad)
        r = min(w_img, int(pts[:, 0].max()) + pad + 1)
        b = min(h_img, int(pts[:, 1].max()) + pad + 1)
        if r <= l or b <= t:
            return (l, t, l, t), np.zeros((0, 0), dtype=np.float32), None
        pw, ph = r - l, b - t
        local_pts = pts - np.array([[l, t]], dtype=np.int32)
        m = np.zeros((ph, pw), dtype=np.float32)
        cv.fillPoly(m, [local_pts], 1.0)
        if s_wide > s_tight + 0.2 and edge_soft_gate is not None:
            m_tight = cv.GaussianBlur(m, (0, 0), max(0.3, s_tight))
            m_wide = cv.GaussianBlur(m, (0, 0), max(0.3, s_wide))
            sg = edge_soft_gate[t:b, l:r]
            mf = m_tight * (1.0 - sg) + m_wide * sg
        else:
            mf = cv.GaussianBlur(m, (0, 0), max(0.3, s_tight)) if s_tight > 0.2 else m
        edge_pool = float(op.get("edge_pooling", 0.0))
        if edge_pool > 0.01:
            # Watercolor backrun / pigment rim accumulation along wet boundary
            rim = mf * (1.0 - mf)
            mf = np.clip(mf + edge_pool * 2.4 * rim, 0.0, 1.0)
        m_u8 = np.clip(np.rint(mf * 255.0), 0, 255).astype(np.uint8)
        tooth_mix = float(op.get("tooth_mix", 0.18 if kind == "two_tone_granulation" else 0.08))
        gran = float(op.get("granulation", 0.0))
        u = _apply_paper_tooth_to_mask(
            m_u8, (l, t, r, b), sheet, mode="wet", mix=tooth_mix, granulation=gran
        )
        if kind == "two_tone_granulation":
            contrast = float(op.get("gran_contrast", 0.85))
            u_v, u_p = valley_peak_weights(u, (l, t, r, b), sheet, contrast=contrast)
            return (l, t, r, b), u_v, u_p
        return (l, t, r, b), u, None

    if kind == "hatch_cluster":
        items = op.get("items", [])
        if not items:
            return (0, 0, 0, 0), np.zeros((0, 0), dtype=np.float32), None
        mode = op.get("mode", "hatch")
        if mode == "hatch":
            xs: list[float] = []
            ys: list[float] = []
            for it in items:
                if len(it) >= 7:
                    xs.extend((float(it[0]), float(it[2]), float(it[4])))
                    ys.extend((float(it[1]), float(it[3]), float(it[5])))
                else:
                    xs.extend((float(it[0]), float(it[2])))
                    ys.extend((float(it[1]), float(it[3])))
            pad = 4
        else:
            xs = [float(it[0]) for it in items]
            ys = [float(it[1]) for it in items]
            pad = int(math.ceil(max(float(it[2]) for it in items))) + 4
        l = max(0, int(math.floor(min(xs))) - pad)
        t = max(0, int(math.floor(min(ys))) - pad)
        r = min(w_img, int(math.ceil(max(xs))) + pad + 1)
        b = min(h_img, int(math.ceil(max(ys))) + pad + 1)
        if r <= l or b <= t:
            return (l, t, l, t), np.zeros((0, 0), dtype=np.float32), None
        pw, ph = r - l, b - t
        groups = op.get("groups")
        is_dual = (
            groups is not None
            and len(groups) == len(items)
            and "rgb2" in op
        )
        mask0 = np.zeros((ph, pw), dtype=np.uint8)
        mask1 = np.zeros((ph, pw), dtype=np.uint8) if is_dual else None
        rng = np.random.default_rng(int(op.get("seed", 1)) & 0xFFFF)
        t_samples = (0.0, 0.25, 0.5, 0.75, 1.0)
        for idx_it, it in enumerate(items):
            val = int(np.clip(round(255.0 * float(rng.uniform(0.68, 1.00))), 90, 255))
            target_m = mask1 if (is_dual and int(groups[idx_it]) == 1) else mask0
            if mode == "hatch":
                if len(it) >= 7:
                    x0, y0, xm, ym, x1, y1, w_px = it[:7]
                    pts_c = []
                    for u_t in t_samples:
                        omu = 1.0 - u_t
                        px = omu * omu * x0 + 2.0 * omu * u_t * xm + u_t * u_t * x1 - l
                        py = omu * omu * y0 + 2.0 * omu * u_t * ym + u_t * u_t * y1 - t
                        pts_c.append((int(round(px)), int(round(py))))
                    tip_val = max(60, int(round(val * 0.68)))
                    th = max(1, int(w_px))
                    cv.line(target_m, pts_c[0], pts_c[1], tip_val, thickness=1, lineType=cv.LINE_AA)
                    cv.polylines(
                        target_m,
                        [np.asarray(pts_c[1:4], dtype=np.int32)],
                        False,
                        val,
                        thickness=th,
                        lineType=cv.LINE_AA,
                    )
                    cv.line(target_m, pts_c[3], pts_c[4], tip_val, thickness=1, lineType=cv.LINE_AA)
                else:
                    x0, y0, x1, y1, w_px = it[:5]
                    p0 = (int(round(x0 - l)), int(round(y0 - t)))
                    p1 = (int(round(x1 - l)), int(round(y1 - t)))
                    cv.line(target_m, p0, p1, val, thickness=max(1, int(w_px)), lineType=cv.LINE_AA)
            else:
                cx, cy, ax, ay, ang_deg = it[:5]
                center = (int(round(cx - l)), int(round(cy - t)))
                axes = (max(1, int(round(ax))), max(1, int(round(ay))))
                cv.ellipse(target_m, center, axes, float(ang_deg), 0.0, 360.0, val, thickness=-1, lineType=cv.LINE_AA)
        tooth_mix = float(op.get("tooth_mix", 0.34))
        gran = float(op.get("granulation", 0.25))
        u0 = _fast_dry_tooth(mask0, (l, t, r, b), sheet, mix=tooth_mix, granulation=gran)
        if is_dual and mask1 is not None:
            u1 = _fast_dry_tooth(mask1, (l, t, r, b), sheet, mix=tooth_mix, granulation=gran)
            # Prevent overlap double-opacity > 1: scale proportionally where u0 + u1 > 1
            tot = u0 + u1
            over = tot > 1.0
            if over.any():
                safe_tot = np.maximum(1.0, tot)
                u0 = np.where(over, u0 / safe_tot, u0)
                u1 = np.where(over, u1 / safe_tot, u1)
            return (l, t, r, b), u0.astype(np.float32), u1.astype(np.float32)
        return (l, t, r, b), u0, None

    if kind in ("sable_line", "scratch_line"):
        arcs = op.get("arcs", [])
        if not arcs:
            return (0, 0, 0, 0), np.zeros((0, 0), dtype=np.float32), None
        if op.get("ribbon", False):
            # Physical pressure-tapered ribbon line rendering for sable/scratch strokes
            pressure = op.get("pressure")
            water_load = op.get("water_load")
            concentration = op.get("concentration")
            depletion = float(op.get("depletion", 0.32))
            edge_dark = float(op.get("edge_darkening", 0.18))
            base_seed = int(op.get("seed", 29)) & 0xFFFF
            rendered = []
            for ai, arc in enumerate(arcs):
                p0, p1, p2 = arc["points"]
                widths_a = arc.get("widths", [1.5, 2.0, 1.2])
                w_arc = max(1.2, float(max(widths_a)))
                # Sample 5 points along quadratic Bezier
                s_pts = []
                for k_s in range(5):
                    u_t = k_s / 4.0
                    omu = 1.0 - u_t
                    qx = omu * omu * p0[0] + 2.0 * omu * u_t * p1[0] + u_t * u_t * p2[0]
                    qy = omu * omu * p0[1] + 2.0 * omu * u_t * p1[1] + u_t * u_t * p2[1]
                    s_pts.append([qx, qy])
                b_i, u_i = render_ribbon_stroke_mask(
                    size,
                    s_pts,
                    width=w_arc,
                    bristles=2 if w_arc < 2.4 else 3,
                    depletion=depletion,
                    wetness=float(water_load) if water_load is not None else 0.25,
                    edge_darkening=edge_dark,
                    pressure=pressure,
                    water_load=water_load,
                    concentration=concentration,
                    smooth_iters=1,
                    sheet=sheet,
                    seed=(base_seed + ai * 23) & 0xFFFF,
                )
                if b_i[2] > b_i[0] and b_i[3] > b_i[1]:
                    rendered.append((b_i, u_i))
            if not rendered:
                return (0, 0, 0, 0), np.zeros((0, 0), dtype=np.float32), None
            l = min(b_i[0] for b_i, _ in rendered)
            t = min(b_i[1] for b_i, _ in rendered)
            r = max(b_i[2] for b_i, _ in rendered)
            b = max(b_i[3] for b_i, _ in rendered)
            u_acc = np.zeros((b - t, r - l), dtype=np.float32)
            for (bl_i, bt_i, br_i, bb_i), u_i in rendered:
                sl = u_acc[bt_i - t : bb_i - t, bl_i - l : br_i - l]
                np.maximum(sl, u_i, out=sl)
            return (l, t, r, b), u_acc, None
        box, u = _render_bezier_unit_mask(
            size,
            arcs,
            supersample=2,
            sheet=sheet,
            tooth_mix=float(op.get("tooth_mix", 0.12)),
            granulation=float(op.get("granulation", 0.0)),
        )
        return box, u, None

    if kind == "broad_scumble":
        # Physical UV-mapped ribbon strokes (dry-brush feibai or wet watercolor rim)
        strokes = op.get("strokes")
        if strokes is None:
            pts = op.get("points", [])
            strokes = [pts] if len(pts) >= 2 else []
        valid_strokes = [s for s in strokes if len(s) >= 2]
        if not valid_strokes:
            return (0, 0, 0, 0), np.zeros((0, 0), dtype=np.float32), None
        width = max(2.0, float(op.get("width", 5.0)))
        bristles = max(2, int(op.get("bristles", 5)))
        depletion = float(op.get("depletion", 0.68))
        wetness = float(op.get("wetness", 0.22))
        edge_dark = float(op.get("edge_darkening", 0.38))
        pressure = op.get("pressure")
        water_load = op.get("water_load")
        concentration = op.get("concentration")
        base_seed = int(op.get("seed", 17)) & 0xFFFF

        rendered = []
        for si, s_pts in enumerate(valid_strokes):
            b_i, u_i = render_ribbon_stroke_mask(
                size,
                s_pts,
                width=width,
                bristles=bristles,
                depletion=depletion,
                wetness=wetness,
                edge_darkening=edge_dark,
                pressure=pressure,
                water_load=water_load,
                concentration=concentration,
                smooth_iters=1,
                sheet=sheet,
                seed=(base_seed + si * 31) & 0xFFFF,
            )
            if b_i[2] > b_i[0] and b_i[3] > b_i[1]:
                rendered.append((b_i, u_i))
        if not rendered:
            return (0, 0, 0, 0), np.zeros((0, 0), dtype=np.float32), None
        l = min(b_i[0] for b_i, _ in rendered)
        t = min(b_i[1] for b_i, _ in rendered)
        r = max(b_i[2] for b_i, _ in rendered)
        b = max(b_i[3] for b_i, _ in rendered)
        u_acc = np.zeros((b - t, r - l), dtype=np.float32)
        for (bl_i, bt_i, br_i, bb_i), u_i in rendered:
            sl = u_acc[bt_i - t : bb_i - t, bl_i - l : br_i - l]
            np.maximum(sl, u_i, out=sl)
        return (l, t, r, b), u_acc, None

    if kind == "micro_dab":
        pts = op["points"]
        if len(pts) < 2:
            return (0, 0, 0, 0), np.zeros((0, 0), dtype=np.float32), None
        width = max(1.2, float(op["width"]))
        bristles = max(2, int(op.get("bristles", 3)))
        depletion = float(op.get("depletion", 0.52))
        wetness = float(op.get("wetness", 0.24))
        edge_dark = float(op.get("edge_darkening", 0.22))
        pressure = op.get("pressure")
        water_load = op.get("water_load")
        concentration = op.get("concentration")
        seed = int(op.get("seed", int(round(pts[0][0] * 31 + pts[0][1] * 17 + width * 13)))) & 0xFFFF
        box, u = render_ribbon_stroke_mask(
            size,
            pts,
            width=width,
            bristles=bristles,
            depletion=depletion,
            wetness=wetness,
            edge_darkening=edge_dark,
            pressure=pressure,
            water_load=water_load,
            concentration=concentration,
            smooth_iters=1,
            sheet=sheet,
            seed=seed,
        )
        return box, u, None

    raise ValueError(f"Unknown Arch B-Hybrid op kind: {kind}")


def composite_hybrid_op_inplace(
    canvas: np.ndarray,
    box: tuple[int, int, int, int],
    u1: np.ndarray,
    u2: np.ndarray | None,
    op: dict,
) -> None:
    """Composite any Arch B-Hybrid op onto float32 ``canvas`` in-place."""
    l, t, r, b = box
    if r <= l or b <= t:
        return
    sub = canvas[t:b, l:r]
    k_a = float(op["alpha"]) / 255.0
    bl = op.get("blend", "normal")

    if op["kind"] == "two_tone_granulation" and u2 is not None:
        av = (u1 * k_a)[:, :, None]
        ap = (u2 * k_a)[:, :, None]
        a = av + ap
        cv_rgb = np.asarray(op["rgb_valley"], dtype=np.float32)[None, None, :]
        cp_rgb = np.asarray(op["rgb_peak"], dtype=np.float32)[None, None, :]
        c_mix = av * cv_rgb + ap * cp_rgb
        if "grad_angle" in op and "rgb_grad" in op:
            u_g = spatial_grad_weights(u1 + u2, box, float(op["grad_angle"]))
            if u_g is not None:
                cg_rgb = np.asarray(op["rgb_grad"], dtype=np.float32)[None, None, :]
                c_mix = c_mix + (u_g * k_a)[:, :, None] * cg_rgb
        if bl == "multiply":
            canvas[t:b, l:r] = np.clip(sub * (1.0 - a) + sub * (c_mix / 255.0), 0.0, 255.0)
        elif bl == "screen":
            canvas[t:b, l:r] = np.clip(sub + (1.0 - sub / 255.0) * c_mix, 0.0, 255.0)
        else:
            canvas[t:b, l:r] = np.clip(sub * (1.0 - a) + c_mix, 0.0, 255.0)
        return

    if op["kind"] == "hatch_cluster" and u2 is not None and "rgb2" in op:
        a0 = (u1 * k_a)[:, :, None]
        a1 = (u2 * k_a)[:, :, None]
        a = np.clip(a0 + a1, 0.0, 1.0)
        c0 = np.asarray(op["rgb"], dtype=np.float32)[None, None, :]
        c1 = np.asarray(op["rgb2"], dtype=np.float32)[None, None, :]
        c_mix = a0 * c0 + a1 * c1
        if bl == "multiply":
            canvas[t:b, l:r] = np.clip(sub * (1.0 - a) + sub * (c_mix / 255.0), 0.0, 255.0)
        elif bl == "screen":
            canvas[t:b, l:r] = np.clip(sub + (1.0 - sub / 255.0) * c_mix, 0.0, 255.0)
        else:
            canvas[t:b, l:r] = np.clip(sub * (1.0 - a) + c_mix, 0.0, 255.0)
        return

    a = (u1 * k_a)[:, :, None]
    c = np.asarray(op["rgb"], dtype=np.float32)[None, None, :]
    if bl == "km_glaze":
        # Beer-Lambert / Kubelka-Munk optical subtractive glaze: I^(1-a) * c^a
        eps_k = 1.0
        sub_s = np.maximum(eps_k, sub)
        c_s = np.maximum(eps_k, c)
        canvas[t:b, l:r] = np.clip(
            np.exp((1.0 - a) * np.log(sub_s) + a * np.log(c_s)), 0.0, 255.0
        )
    elif bl == "multiply":
        canvas[t:b, l:r] = sub * (1.0 - a) + a * (sub * (c / 255.0))
    elif bl == "screen":
        canvas[t:b, l:r] = sub + a * (1.0 - sub / 255.0) * c
    else:
        canvas[t:b, l:r] = sub * (1.0 - a) + a * c


def replay_wet_hybrid(
    size: tuple[int, int],
    ops: list[dict],
    *,
    sheet: Sheet | None = None,
    edge_soft_gate: np.ndarray | None = None,
) -> Image.Image:
    """Exact deterministic replay of Arch B-Hybrid operations (starting from wash_mesh)."""
    if not ops or ops[0]["kind"] != "wash_mesh":
        raise ValueError("Arch B-Hybrid ops must start with a 'wash_mesh' op")
    w_full, h_full = size
    bc = ops[0].get("border_crop")
    if bc and any(int(v) > 0 for v in bc):
        bl, bt, br, bb = [int(v) for v in bc]
        iw, ih = w_full - bl - br, h_full - bt - bb
        in_sheet = (
            _crop_sheet(sheet, (bl, bt, w_full - br, h_full - bb))
            if (sheet is not None and sheet.height.size == (w_full, h_full))
            else sheet
        )
        in_gate = (
            edge_soft_gate[bt : h_full - bb, bl : w_full - br]
            if (edge_soft_gate is not None and edge_soft_gate.shape == (h_full, w_full))
            else edge_soft_gate
        )
        base_im = render_wash_mesh_with_paper((iw, ih), ops[0], sheet=in_sheet)
        canvas = np.asarray(base_im, dtype=np.float32)
        for op in ops[1:]:
            box, u1, u2 = render_hybrid_op_masks(
                (iw, ih), op, sheet=in_sheet, edge_soft_gate=in_gate
            )
            composite_hybrid_op_inplace(canvas, box, u1, u2, op)
        inner_im = Image.fromarray(np.clip(np.rint(canvas), 0, 255).astype(np.uint8))
        brgb = tuple(int(c) for c in ops[0].get("border_rgb", [248, 245, 236]))
        full_im = Image.new("RGB", (w_full, h_full), brgb)
        full_im.paste(inner_im, (bl, bt))
        return full_im

    base_im = render_wash_mesh_with_paper(size, ops[0], sheet=sheet)
    canvas = np.asarray(base_im, dtype=np.float32)
    for op in ops[1:]:
        box, u1, u2 = render_hybrid_op_masks(size, op, sheet=sheet, edge_soft_gate=edge_soft_gate)
        composite_hybrid_op_inplace(canvas, box, u1, u2, op)
    return Image.fromarray(np.clip(np.rint(canvas), 0, 255).astype(np.uint8))
