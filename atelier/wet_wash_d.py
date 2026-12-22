"""Arch B-Pro: Simplified 4-Layer Watercolor Architecture.

Eliminates k-means puzzle seams and 6-stage Clean-MoE bloat with 4 physically
motivated watercolor layers + exact compaction + analytic global RGB+Alpha refit:

1. Layer 1 — ``wash_mesh`` (1 op):
   Seamless ``12x8`` bicubic wet-on-wet color mesh underpainting. Zero hard
   segmentation seams in skies or mountains.
2. Layer 2 — ``soft_edge_glaze`` + ``lift_wash`` (~55 ops):
   - ``soft_edge_glaze``: signed residual contour polygons with **Lost-and-Found**
     edge-aware feathering (crisp ``sigma=1.2`` on strong target ridges/horizons,
     wide wet bleed ``sigma=6.5`` on gentle mist/cloud transitions), solved in
     both ``normal`` and ``multiply`` transparent glaze modes.
   - ``lift_wash``: elongated strokes along positive bright residuals (sunbeams,
     lit crests, lake reflection column) rendered via ``screen`` lift with gentle
     paper-tooth modulation.
3. Layer 3 — Spatially-Quota'd ``granulated_scumble`` (~80 ops):
   Mandatory per-zone quotas across Sky, Mountains, Lake (horizontal-biased
   ripple washes), and Shore/Foreground so foreground details cannot starve
   the sky and mountains.
4. Layer 4 — ``fine_detail`` (~45 ops) + Compaction + Exact Global Analytic Refit:
   High-detail residual contour/scumble accents on top-15% detail hotspots,
   gain-based compaction to ``<= target_max_ops`` (default 185 total including
   ``wash_mesh``), and exact premultiplied sequential analytic-gradient
   RGB+Alpha refit across ``normal`` / ``multiply`` / ``screen`` with a strict
   discrete replay non-regression guard.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from canvas_analysis import compute_detail_weight_map, scan_canvas_texture
from dry_flow_pipeline import compute_tangent_flow
from paper import Profile, Sheet, sheet_from_scan


def _make_soft_sheet(size: tuple[int, int], tone=(248, 245, 236), seed: int = 1) -> Sheet:
    """Coldpress watercolor fallback sheet with multi-scale paper valleys."""
    w, h = size
    rng = np.random.default_rng(seed)
    profile = Profile(
        tone=tuple(int(c) for c in tone),
        scale=4,
        relief=0.14,
        tooth=0.28,
        granulation=0.35,
        spread=0.95,
        pickup=0.28,
        directional=False,
    )

    def field(x: int, y: int) -> Image.Image:
        shape = ((h + y - 1) // y, (w + x - 1) // x)
        noise = Image.fromarray(rng.integers(0, 256, shape, dtype=np.uint8))
        return noise.resize(size, Image.Resampling.BICUBIC)

    relief = field(profile.scale, profile.scale)
    grain = field(1, 1)
    fibre = Image.blend(field(11, 1), field(2, 8), 0.38)
    height = Image.blend(Image.blend(relief, grain, 0.36), field(2, 2), 0.30)
    slope = height.filter(
        ImageFilter.Kernel((3, 3), (-1, -1, 0, -1, 0, 1, 0, 1, 1), scale=3, offset=128)
    )
    light = Image.blend(slope, height, 0.28).point(
        lambda v: 128 + round((v - 128) * profile.relief)
    )
    return Sheet(profile, height, fibre, light)


def _crop_sheet(sheet: Sheet | None, box: tuple[int, int, int, int]) -> Sheet | None:
    if sheet is None:
        return None
    return Sheet(
        sheet.profile,
        sheet.height.crop(box),
        sheet.fibre.crop(box),
        sheet.light.crop(box),
    )


def detect_conservative_border(
    src_rgb: np.ndarray,
    *,
    max_frac: float = 0.04,
    max_px_cap: int = 14,
) -> tuple[tuple[int, int, int, int], list[int]]:
    """Conservatively detect a uniform outer scan/matte border (left, top, right, bottom).

    Only trims outer lines that are low-variance and clearly distinct from the
    adjacent painting interior, stopping strictly before real painting content.
    Returns ``((bl, bt, br, bb), border_rgb)``.
    """
    h, w = src_rgb.shape[:2]
    arr = src_rgb.astype(np.float32)
    max_px = max(3, min(max_px_cap, int(min(h, w) * max_frac)))

    def _detect_side(lines: list[np.ndarray], ref_lines: list[np.ndarray]) -> int:
        ref_stack = np.concatenate(ref_lines, axis=0)
        ref_med = np.median(ref_stack, axis=0)
        m0 = np.median(lines[0], axis=0)
        d0 = float(np.abs(m0 - ref_med).mean())
        s0 = float(lines[0].std())
        if d0 < 24.0 or s0 > 26.0:
            return 0
        cut = 0
        for k, ln in enumerate(lines):
            mk = np.median(ln, axis=0)
            dk = float(np.abs(mk - ref_med).mean())
            sk = float(ln.std())
            # Keep trimming while line is clearly closer to outer border than interior
            if dk >= max(18.0, 0.42 * d0) and sk <= 30.0:
                cut = k + 1
            else:
                break
        return cut

    x0, x1 = w // 10, max(w // 10 + 1, 9 * w // 10)
    y0, y1 = h // 10, max(h // 10 + 1, 9 * h // 10)

    bt = _detect_side(
        [arr[i, x0:x1] for i in range(max_px)],
        [arr[i, x0:x1] for i in range(max_px, min(h, max_px + 12))],
    )
    bb = _detect_side(
        [arr[h - 1 - i, x0:x1] for i in range(max_px)],
        [arr[h - 1 - i, x0:x1] for i in range(max_px, min(h, max_px + 12))],
    )
    bl = _detect_side(
        [arr[y0:y1, i] for i in range(max_px)],
        [arr[y0:y1, i] for i in range(max_px, min(w, max_px + 12))],
    )
    br = _detect_side(
        [arr[y0:y1, w - 1 - i] for i in range(max_px)],
        [arr[y0:y1, w - 1 - i] for i in range(max_px, min(w, max_px + 12))],
    )

    # Require at least 2 sides detected so borderless images are never accidentally cropped
    if sum(1 for v in (bl, bt, br, bb) if v > 0) < 2:
        return (0, 0, 0, 0), [248, 245, 236]

    border_px = []
    if bt > 0:
        border_px.append(arr[:bt, :, :].reshape(-1, 3))
    if bb > 0:
        border_px.append(arr[h - bb :, :, :].reshape(-1, 3))
    if bl > 0:
        border_px.append(arr[:, :bl, :].reshape(-1, 3))
    if br > 0:
        border_px.append(arr[:, w - br :, :].reshape(-1, 3))
    med_rgb = np.rint(np.clip(np.median(np.concatenate(border_px, axis=0), axis=0), 0, 255)).astype(int).tolist()
    return (bl, bt, br, bb), med_rgb


def compute_soft_edge_gate(target_rgb: np.ndarray) -> np.ndarray:
    """Return [0, 1] softness gate: 0 on crisp ridges/horizon, 1 in mist/sky."""
    gray = cv.cvtColor(target_rgb, cv.COLOR_RGB2GRAY).astype(np.float32)
    g_sm = cv.GaussianBlur(gray, (0, 0), 1.4)
    gy, gx = np.gradient(g_sm)
    mag = np.hypot(gx, gy)
    p80 = max(2.0, float(np.percentile(mag, 80)))
    # Smoothly drop softness to 0 along strong mountain ridges / shorelines / figures
    soft = np.clip(1.0 - (mag / (p80 * 1.10)) ** 1.4, 0.0, 1.0)
    return cv.GaussianBlur(soft.astype(np.float32), (0, 0), 1.2)


def build_wash_mesh(src_rgb: np.ndarray, grid_w: int = 12, grid_h: int = 8) -> tuple[Image.Image, dict]:
    """Build seamless wet-on-wet bicubic color mesh underpainting (Layer 1, 1 op)."""
    h, w = src_rgb.shape[:2]
    gw = max(4, min(grid_w, w // 16))
    gh = max(4, min(grid_h, h // 16))
    grid = cv.resize(src_rgb, (gw, gh), interpolation=cv.INTER_AREA)
    mesh = np.rint(
        np.clip(cv.resize(grid, (w, h), interpolation=cv.INTER_CUBIC), 0, 255)
    ).astype(np.uint8)
    op = {
        "kind": "wash_mesh",
        "layer": 1,
        "blend": "normal",
        "grid_size": [gw, gh],
        "grid_rgb": grid.tolist(),
    }
    return Image.fromarray(mesh), op


def _render_wash_mesh(size: tuple[int, int], op: dict) -> Image.Image:
    w, h = size
    grid = np.asarray(op["grid_rgb"], dtype=np.uint8)
    mesh = np.rint(
        np.clip(cv.resize(grid, (w, h), interpolation=cv.INTER_CUBIC), 0, 255)
    ).astype(np.uint8)
    return Image.fromarray(mesh)


def compute_local_granulation_map(target_rgb: np.ndarray) -> np.ndarray:
    """Estimate per-pixel granulation intensity in [0.04, 0.72] from local HF texture."""
    gray = cv.cvtColor(target_rgb, cv.COLOR_RGB2GRAY).astype(np.float32)
    hf = np.abs(gray - cv.GaussianBlur(gray, (0, 0), 1.3))
    local_hf = cv.GaussianBlur(hf, (0, 0), 5.0)
    lo = float(np.percentile(local_hf, 20))
    hi = max(lo + 1.0, float(np.percentile(local_hf, 92)))
    norm = np.clip((local_hf - lo) / (hi - lo), 0.0, 1.0)
    return (0.04 + 0.68 * norm).astype(np.float32)


def _apply_paper_tooth_to_mask(
    mask_u8: np.ndarray,
    box: tuple[int, int, int, int],
    sheet: Sheet | None,
    mode: str = "wet",
    mix: float = 0.35,
    granulation: float = 0.0,
) -> np.ndarray:
    """Modulate an alpha mask with shared global paper height valley-settling granulation."""
    u_raw = mask_u8.astype(np.float32) / 255.0
    if sheet is None:
        return u_raw
    l, t, r, b = box
    u = u_raw
    if granulation > 0.02:
        z = np.asarray(sheet.height.crop((l, t, r, b)), dtype=np.float32)
        valley = np.clip((136.0 - z) / 68.0, 0.0, 1.0)
        peak = np.clip((z - 130.0) / 68.0, 0.0, 1.0)
        u = np.clip(
            u_raw * (1.0 + granulation * 0.85 * valley - granulation * 0.78 * peak),
            0.0,
            1.0,
        )
    if mix > 0.01:
        pw, ph = r - l, b - t
        patch = Image.new("RGBA", (pw, ph), (128, 128, 128, 0))
        patch.putalpha(Image.fromarray(np.clip(np.rint(u * 255.0), 0, 255).astype(np.uint8), mode="L"))
        mod = sheet.apply(patch, mode, origin=(l, t))
        a_mod = np.asarray(mod.getchannel("A"), dtype=np.float32) / 255.0
        u = np.clip((1.0 - mix) * u + mix * a_mod, 0.0, 1.0)
    return u


def render_op_unit_mask(
    size: tuple[int, int],
    op: dict,
    sheet: Sheet | None = None,
    edge_soft_gate: np.ndarray | None = None,
) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """Return ``(box, unit_alpha_f32)`` in [0, 1] for any Layer 2-4 op."""
    w_img, h_img = size
    kind = op["kind"]

    if kind in ("soft_edge_glaze", "fine_shape"):
        pts = np.asarray(op["points"], dtype=np.int32)
        if len(pts) < 3:
            return (0, 0, 0, 0), np.zeros((0, 0), dtype=np.float32)
        s_tight = float(op.get("sigma_tight", 1.2))
        s_wide = float(op.get("sigma_wide", 6.5))
        pad = int(math.ceil(max(s_tight, s_wide) * 2.4)) + 2
        l = max(0, int(pts[:, 0].min()) - pad)
        t = max(0, int(pts[:, 1].min()) - pad)
        r = min(w_img, int(pts[:, 0].max()) + pad + 1)
        b = min(h_img, int(pts[:, 1].max()) + pad + 1)
        if r <= l or b <= t:
            return (l, t, l, t), np.zeros((0, 0), dtype=np.float32)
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
        m_u8 = np.clip(np.rint(mf * 255.0), 0, 255).astype(np.uint8)
        tooth_mix = float(op.get("tooth_mix", 0.20))
        gran = float(op.get("granulation", 0.0))
        u = _apply_paper_tooth_to_mask(
            m_u8, (l, t, r, b), sheet, mode="wet", mix=tooth_mix, granulation=gran
        )
        return (l, t, r, b), u

    if kind == "lift_wash":
        cx, cy = float(op["x"]), float(op["y"])
        rx = max(2.5, float(op["rx"]))
        ry = max(1.5, float(op["ry"]))
        ang = float(op.get("angle", 0.0))
        max_r = max(rx, ry)
        pad = int(math.ceil(max_r * 0.35)) + 4
        l = max(0, int(math.floor(cx - max_r)) - pad)
        t = max(0, int(math.floor(cy - max_r)) - pad)
        r = min(w_img, int(math.ceil(cx + max_r)) + pad + 1)
        b = min(h_img, int(math.ceil(cy + max_r)) + pad + 1)
        if r <= l or b <= t:
            return (l, t, l, t), np.zeros((0, 0), dtype=np.float32)
        yy, xx = np.mgrid[t:b, l:r].astype(np.float32)
        dx, dy = xx - cx, yy - cy
        ca, sa = math.cos(ang), math.sin(ang)
        u_ax = (dx * ca + dy * sa) / rx
        v_ax = (-dx * sa + dy * ca) / ry
        rad2 = u_ax * u_ax + v_ax * v_ax
        mf = np.clip(1.0 - rad2, 0.0, 1.0) ** 1.65
        m_u8 = np.clip(np.rint(mf * 255.0), 0, 255).astype(np.uint8)
        gran = float(op.get("granulation", 0.0))
        u = _apply_paper_tooth_to_mask(
            m_u8,
            (l, t, r, b),
            sheet,
            mode="dry",
            mix=float(op.get("tooth_mix", 0.30)),
            granulation=gran,
        )
        return (l, t, r, b), u

    if kind == "granulated_scumble":
        pts = op["points"]
        if len(pts) < 2:
            return (0, 0, 0, 0), np.zeros((0, 0), dtype=np.float32)
        width = max(1.4, float(op["width"]))
        bristles = max(1, int(op.get("bristles", 5)))
        arr = np.asarray(pts, dtype=np.float32)
        pad = int(math.ceil(width * 0.90)) + 4
        l = max(0, int(math.floor(arr[:, 0].min())) - pad)
        t = max(0, int(math.floor(arr[:, 1].min())) - pad)
        r = min(w_img, int(math.ceil(arr[:, 0].max())) + pad + 1)
        b = min(h_img, int(math.ceil(arr[:, 1].max())) + pad + 1)
        if r <= l or b <= t:
            return (l, t, l, t), np.zeros((0, 0), dtype=np.float32)
        pw, ph = r - l, b - t
        mask_im = Image.new("L", (pw, ph), 0)
        draw = ImageDraw.Draw(mask_im)

        tang = np.zeros_like(arr)
        tang[0] = arr[1] - arr[0]
        tang[-1] = arr[-1] - arr[-2]
        if len(arr) > 2:
            tang[1:-1] = arr[2:] - arr[:-2]
        nrm = np.maximum(1e-4, np.linalg.norm(tang, axis=1, keepdims=True))
        tang = tang / nrm
        normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1)

        strand_w = max(1, int(round(width / max(1.4, bristles * 0.50))))
        offsets = [0.0] if bristles == 1 else np.linspace(-0.42 * width, 0.42 * width, bristles).tolist()
        seed = int(round(arr[0, 0] * 31 + arr[0, 1] * 17 + width * 13)) & 0xFFFF
        rng = np.random.default_rng(seed)

        for off in offsets:
            dist_frac = abs(off) / max(1.0, 0.45 * width)
            sa = int(np.clip(round(255 * (0.94 - 0.30 * dist_frac) * rng.uniform(0.75, 1.02)), 30, 255))
            jit = rng.uniform(-0.10 * width, 0.10 * width)
            lpts = [
                (float(p[0] + n[0] * (off + jit) - l), float(p[1] + n[1] * (off + jit) - t))
                for p, n in zip(arr, normal)
            ]
            if len(lpts) >= 4 and dist_frac > 0.65:
                lpts = lpts[1:-1]
            draw.line(lpts, fill=sa, width=strand_w, joint="curve")

        m_np = np.asarray(mask_im, dtype=np.float32)
        soft_s = float(op.get("soft_sigma", 0.9))
        if soft_s > 0.25:
            m_np = cv.GaussianBlur(m_np, (0, 0), soft_s)
        m_u8 = np.clip(np.rint(m_np), 0, 255).astype(np.uint8)
        tooth_mode = op.get("tooth_mode", "wet")
        tooth_mix = float(op.get("tooth_mix", 0.38))
        gran = float(op.get("granulation", 0.0))
        u = _apply_paper_tooth_to_mask(
            m_u8, (l, t, r, b), sheet, mode=tooth_mode, mix=tooth_mix, granulation=gran
        )
        return (l, t, r, b), u

    raise ValueError(f"Unknown Arch B-Pro op kind: {kind}")


def _solve_best_rgb_alpha(
    canvas_sub: np.ndarray,
    target_sub: np.ndarray,
    unit_a: np.ndarray,
    *,
    blends: tuple[str, ...] = ("normal", "multiply"),
    alpha_grid: tuple[int, ...] = (48, 84, 124, 168),
    weight_sub: np.ndarray | None = None,
) -> tuple[float, str, list[int], int]:
    """Closed-form optimal (blend, rgb, alpha) over canvas_sub."""
    m = unit_a
    if float((m * m).sum()) < 0.5:
        return 0.0, blends[0], [128, 128, 128], alpha_grid[0]
    delta = target_sub - canvas_sub
    w_pix = weight_sub[:, :, None] if weight_sub is not None else 1.0

    best_gain = 0.0
    best_blend = blends[0]
    best_rgb = [128, 128, 128]
    best_a = alpha_grid[0]

    for blend in blends:
        for a_int in alpha_grid:
            k = a_int / 255.0
            a = np.clip(m * k, 0.0, 1.0)
            a3 = a[:, :, None]
            if blend == "multiply":
                base_u = a3 * (canvas_sub / 255.0)
                den = (w_pix * base_u * base_u).sum(axis=(0, 1))
                if float(den.max()) < 0.25:
                    continue
                du = (w_pix * delta * base_u).sum(axis=(0, 1))
                c = np.clip(np.rint(255.0 + du / np.maximum(1e-3, den)), 0.0, 255.0)
                eff = base_u * (c[None, None, :] - 255.0)
            elif blend == "screen":
                # I_out = I + a * (1 - I/255) * c  =>  eff = a * (1 - I/255) * c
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

            gain = float((w_pix * eff * (2.0 * delta - eff)).sum())
            if gain > best_gain:
                best_gain = gain
                best_blend = blend
                best_rgb = c.astype(int).tolist()
                best_a = int(a_int)
    return best_gain, best_blend, best_rgb, best_a


def _composite_op_inplace(canvas: np.ndarray, box, unit_a: np.ndarray, op: dict) -> None:
    l, t, r, b = box
    if r <= l or b <= t:
        return
    a = (unit_a * (float(op["alpha"]) / 255.0))[:, :, None]
    c = np.asarray(op["rgb"], dtype=np.float32)[None, None, :]
    sub = canvas[t:b, l:r]
    bl = op.get("blend", "normal")
    if bl == "multiply":
        canvas[t:b, l:r] = sub * (1.0 - a) + a * (sub * (c / 255.0))
    elif bl == "screen":
        canvas[t:b, l:r] = sub + a * (1.0 - sub / 255.0) * c
    else:
        canvas[t:b, l:r] = sub * (1.0 - a) + a * c


def replay_wet_pro(
    size: tuple[int, int],
    ops: list[dict],
    sheet: Sheet | None = None,
    edge_soft_gate: np.ndarray | None = None,
) -> Image.Image:
    """Exact deterministic replay of Arch B-Pro operations (starting from wash_mesh)."""
    if not ops or ops[0]["kind"] != "wash_mesh":
        raise ValueError("Arch B-Pro ops must start with a 'wash_mesh' op")
    w_full, h_full = size
    bc = ops[0].get("border_crop")
    if bc and any(int(v) > 0 for v in bc):
        bl, bt, br, bb = [int(v) for v in bc]
        iw, ih = w_full - bl - br, h_full - bt - bb
        in_sheet = _crop_sheet(sheet, (bl, bt, w_full - br, h_full - bb)) if (sheet is not None and sheet.height.size == (w_full, h_full)) else sheet
        in_gate = (
            edge_soft_gate[bt : h_full - bb, bl : w_full - br]
            if (edge_soft_gate is not None and edge_soft_gate.shape == (h_full, w_full))
            else edge_soft_gate
        )
        base_im = _render_wash_mesh((iw, ih), ops[0])
        canvas = np.asarray(base_im, dtype=np.float32)
        for op in ops[1:]:
            box, u = render_op_unit_mask((iw, ih), op, sheet=in_sheet, edge_soft_gate=in_gate)
            _composite_op_inplace(canvas, box, u, op)
        inner_im = Image.fromarray(np.clip(np.rint(canvas), 0, 255).astype(np.uint8))
        brgb = tuple(int(c) for c in ops[0].get("border_rgb", [248, 245, 236]))
        full_im = Image.new("RGB", (w_full, h_full), brgb)
        full_im.paste(inner_im, (bl, bt))
        return full_im

    base_im = _render_wash_mesh(size, ops[0])
    canvas = np.asarray(base_im, dtype=np.float32)
    for op in ops[1:]:
        box, u = render_op_unit_mask(size, op, sheet=sheet, edge_soft_gate=edge_soft_gate)
        _composite_op_inplace(canvas, box, u, op)
    return Image.fromarray(np.clip(np.rint(canvas), 0, 255).astype(np.uint8))


def _extract_contour_polygons(
    err_rgb: np.ndarray,
    *,
    scale: float,
    percentiles: tuple[int, ...] = (82, 90),
    roi: tuple[int, int, int, int] | None = None,
    max_polys: int = 18,
    min_area: float = 10.0,
) -> list[list[list[int]]]:
    """Extract clean signed residual contour polygons for glazing or fine detail."""
    h_full, w_full = err_rgb.shape[:2]
    if roi is not None:
        rl, rt, rr, rb = roi
        sub = err_rgb[rt:rb, rl:rr]
        stride = 1 if scale < 6.0 else max(1, int(round(scale / 3.0)))
    else:
        rl, rt = 0, 0
        sub = err_rgb
        stride = max(1, int(round(scale / 3.0)))
    sh, sw = sub.shape[:2]
    if sh < 4 or sw < 4:
        return []
    sm_w = max(2, sw // stride)
    sm_h = max(2, sh // stride)
    small = cv.resize(sub, (sm_w, sm_h), interpolation=cv.INTER_AREA)
    smooth = cv.GaussianBlur(small, (0, 0), max(0.55, scale / max(1, stride) * 0.45))

    lum = smooth.mean(axis=2)
    b_minus_r = smooth[:, :, 2] - smooth[:, :, 0]
    pool: list[tuple[float, list[list[int]]]] = []
    for field in (lum, b_minus_r):
        for pct in percentiles:
            thr = max(4.5, float(np.percentile(np.abs(field), pct)))
            for sign in (-1.0, 1.0):
                mask = np.uint8(field * sign >= thr)
                contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
                for c in sorted(contours, key=cv.contourArea, reverse=True)[:14]:
                    area = float(cv.contourArea(c))
                    if area < min_area / max(1.0, stride * stride * 0.5):
                        break
                    tol = max(0.7, scale / max(1, stride) * 0.25)
                    poly = cv.approxPolyDP(c, tol, True)
                    while len(poly) > 12:
                        tol *= 1.25
                        poly = cv.approxPolyDP(c, tol, True)
                    if len(poly) < 3:
                        continue
                    xy = np.rint(
                        (poly[:, 0, :] + 0.5) * [sw / sm_w, sh / sm_h] - 0.5
                    ).astype(int)
                    xy[:, 0] = np.clip(xy[:, 0] + rl, 0, w_full - 1)
                    xy[:, 1] = np.clip(xy[:, 1] + rt, 0, h_full - 1)
                    pool.append((area * thr * thr, xy.tolist()))

    seen = set()
    out: list[list[list[int]]] = []
    for _sc, pts in sorted(pool, reverse=True):
        key = tuple((p[0] // 2, p[1] // 2) for p in pts)
        if key in seen:
            continue
        seen.add(key)
        out.append(pts)
        if len(out) >= max_polys:
            break
    return out


def _trace_flow_points(
    cx: float,
    cy: float,
    tx: np.ndarray,
    ty: np.ndarray,
    *,
    half_steps: int,
    step_len: float,
    horiz_bias: float = 0.0,
) -> list[list[float]]:
    h, w = tx.shape

    def step_dir(x: float, y: float, sign: float) -> tuple[float, float]:
        ix = int(np.clip(round(x), 0, w - 1))
        iy = int(np.clip(round(y), 0, h - 1))
        dx, dy = float(tx[iy, ix]) * sign, float(ty[iy, ix]) * sign
        if horiz_bias > 0.0:
            hx = 1.0 if dx >= 0.0 else -1.0
            dx = (1.0 - horiz_bias) * dx + horiz_bias * hx
            dy = (1.0 - horiz_bias) * dy
            nrm = math.hypot(dx, dy)
            if nrm > 1e-5:
                dx, dy = dx / nrm, dy / nrm
        return dx, dy

    def walk(sign: float) -> list[list[float]]:
        pts = []
        x, y = float(cx), float(cy)
        pdx, pdy = 0.0, 0.0
        for _ in range(half_steps):
            dx, dy = step_dir(x, y, sign)
            if (pdx != 0.0 or pdy != 0.0) and (dx * pdx + dy * pdy < 0.0):
                dx, dy = -dx, -dy
            nx, ny = x + dx * step_len, y + dy * step_len
            if nx < 1 or nx >= w - 1 or ny < 1 or ny >= h - 1:
                break
            pts.append([round(nx, 1), round(ny, 1)])
            x, y = nx, ny
            pdx, pdy = dx, dy
        return pts

    back = walk(-1.0)
    fwd = walk(1.0)
    back.reverse()
    return back + [[round(float(cx), 1), round(float(cy), 1)]] + fwd


def _compact_ops_by_gain(
    size: tuple[int, int],
    ops: list[dict],
    target_rgb: np.ndarray,
    *,
    sheet: Sheet | None = None,
    edge_soft_gate: np.ndarray | None = None,
    max_ops: int = 185,
) -> tuple[list[dict], int]:
    """Prune lowest-residual-gain Layer 2-4 ops so total ops (incl. wash_mesh) <= max_ops."""
    if len(ops) <= max_ops:
        return ops, 0
    w, h = size
    base_im = _render_wash_mesh(size, ops[0])
    canvas = np.asarray(base_im, dtype=np.float32)
    t_f32 = target_rgb.astype(np.float32)
    gains = []
    for idx, op in enumerate(ops[1:], start=1):
        box, u = render_op_unit_mask(size, op, sheet=sheet, edge_soft_gate=edge_soft_gate)
        l, t, r, b = box
        if r <= l or b <= t:
            gains.append((0.0, idx))
            continue
        old_sub = canvas[t:b, l:r].copy()
        _composite_op_inplace(canvas, box, u, op)
        new_sub = canvas[t:b, l:r]
        old_e = float(((t_f32[t:b, l:r] - old_sub) ** 2).sum())
        new_e = float(((t_f32[t:b, l:r] - new_sub) ** 2).sum())
        gains.append((old_e - new_e, idx))

    keep_paint = max(1, max_ops - 1)
    # Keep top `keep_paint` ops by marginal L2 gain, preserving original layer order
    gains.sort(key=lambda x: x[0], reverse=True)
    keep_idxs = {0} | {idx for _g, idx in gains[:keep_paint]}
    kept = [op for i, op in enumerate(ops) if i in keep_idxs]
    return kept, len(ops) - len(kept)


def refit_wet_pro_ops(
    size: tuple[int, int],
    ops: list[dict],
    target_rgb: np.ndarray,
    *,
    sheet: Sheet | None = None,
    edge_soft_gate: np.ndarray | None = None,
    weight_map: np.ndarray | None = None,
    steps: int = 40,
    lr_rgb: float = 0.038,
    lr_alpha: float = 0.032,
    l1_weight: float = 0.45,
) -> tuple[list[dict], dict]:
    """Exact sequential analytic-gradient RGB+Alpha refit (normal/multiply/screen)."""
    if len(ops) <= 1 or steps <= 0:
        return ops, {"accepted": False}
    t0 = perf_counter()
    w, h = size
    orig_ops = [dict(op) for op in ops]
    before_im = replay_wet_pro(size, orig_ops, sheet=sheet, edge_soft_gate=edge_soft_gate)
    t_f32 = target_rgb.astype(np.float32)
    b_diff = t_f32 - np.asarray(before_im, dtype=np.float32)
    before_mae = float(np.abs(b_diff).mean())
    before_rmse = float(np.sqrt((b_diff * b_diff).mean()))

    base_01 = np.asarray(_render_wash_mesh(size, orig_ops[0]), dtype=np.float32) / 255.0
    target_01 = t_f32 / 255.0

    items = []
    init_rgb = []
    init_sc = []
    for i in range(1, len(orig_ops)):
        op = orig_ops[i]
        box, u = render_op_unit_mask(size, op, sheet=sheet, edge_soft_gate=edge_soft_gate)
        l, t, r, b = box
        if r <= l or b <= t or float(u.max()) < 1e-4:
            continue
        items.append((i, box, u, op.get("blend", "normal")))
        init_rgb.append([c / 255.0 for c in op["rgb"]])
        init_sc.append(float(np.clip(op["alpha"] / 255.0, 0.0, 1.0)))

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
    rgb = np.asarray(init_rgb, dtype=np.float32)
    scale = np.asarray(init_sc, dtype=np.float32)
    m_r, v_r = np.zeros_like(rgb), np.zeros_like(rgb)
    m_s, v_s = np.zeros_like(scale), np.zeros_like(scale)
    b1, b2, eps = 0.9, 0.999, 1e-8

    best_loss = float("inf")
    best_rgb, best_sc = rgb.copy(), scale.copy()

    for step_i in range(1, steps + 1):
        I = base_01.copy()
        cache = []
        for idx, (_oi, (l, t, r, b), u, blend) in enumerate(items):
            I_sub = I[t:b, l:r]
            cache.append(I_sub.copy())
            a = u * scale[idx]
            a3 = a[:, :, None]
            c = rgb[idx][None, None, :]
            if blend == "multiply":
                I[t:b, l:r] = I_sub * (1.0 - a3) + a3 * (I_sub * c)
            elif blend == "screen":
                I[t:b, l:r] = I_sub + a3 * (1.0 - I_sub) * c
            else:
                I[t:b, l:r] = I_sub * (1.0 - a3) + a3 * c

        diff = I - target_01
        abs_d = np.abs(diff)
        quad = abs_d <= huber_d
        mse = float((w_pix * diff * diff).sum())
        hub = float((w_pix * np.where(quad, 0.5 * diff * diff / huber_d, abs_d - 0.5 * huber_d)).sum())
        loss = l2_w * mse + l1_weight * hub
        if loss < best_loss:
            best_loss = loss
            best_rgb, best_sc = rgb.copy(), scale.copy()

        d_mse = 2.0 * diff
        d_hub = np.where(quad, diff / huber_d, np.sign(diff))
        dI = w_pix * (l2_w * d_mse + l1_weight * d_hub)

        g_r = np.zeros_like(rgb)
        g_s = np.zeros_like(scale)
        for idx in range(len(items) - 1, -1, -1):
            _oi, (l, t, r, b), u, blend = items[idx]
            I_prev = cache[idx]
            dI_sub = dI[t:b, l:r]
            a = u * scale[idx]
            a3 = a[:, :, None]
            c = rgb[idx][None, None, :]
            if blend == "multiply":
                g_r[idx] = (dI_sub * a3 * I_prev).sum(axis=(0, 1))
                da = (dI_sub * I_prev * (c - 1.0)).sum(axis=2)
                g_s[idx] = float((da * u).sum())
                dI[t:b, l:r] = dI_sub * (1.0 - a3 + a3 * c)
            elif blend == "screen":
                omI = 1.0 - I_prev
                g_r[idx] = (dI_sub * a3 * omI).sum(axis=(0, 1))
                da = (dI_sub * omI * c).sum(axis=2)
                g_s[idx] = float((da * u).sum())
                dI[t:b, l:r] = dI_sub * (1.0 - a3 * c)
            else:
                g_r[idx] = (dI_sub * a3).sum(axis=(0, 1))
                da = (dI_sub * (c - I_prev)).sum(axis=2)
                g_s[idx] = float((da * u).sum())
                dI[t:b, l:r] = dI_sub * (1.0 - a3)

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
    for idx, (oi, _box, _u, _bl) in enumerate(items):
        cand_ops[oi]["rgb"] = np.rint(np.clip(best_rgb[idx], 0.0, 1.0) * 255.0).astype(int).tolist()
        cand_ops[oi]["alpha"] = int(np.clip(round(float(best_sc[idx]) * 255.0), 1, 255))

    after_im = replay_wet_pro(size, cand_ops, sheet=sheet, edge_soft_gate=edge_soft_gate)
    a_diff = t_f32 - np.asarray(after_im, dtype=np.float32)
    after_mae = float(np.abs(a_diff).mean())
    after_rmse = float(np.sqrt((a_diff * a_diff).mean()))

    accepted = (after_mae < before_mae - 1e-3) and (after_rmse <= before_rmse + 0.10)
    return (cand_ops if accepted else orig_ops), {
        "accepted": accepted,
        "before_mae": round(before_mae, 3),
        "after_mae": round(after_mae if accepted else before_mae, 3),
        "before_rmse": round(before_rmse, 3),
        "after_rmse": round(after_rmse if accepted else before_rmse, 3),
        "elapsed_s": round(perf_counter() - t0, 2),
    }


def compute_zone_maes(target_rgb: np.ndarray, pred_rgb: np.ndarray) -> dict:
    """Compute per-zone MAE for Sky, Mountain, Lake, and Foreground bands."""
    h, _w = target_rgb.shape[:2]
    err = np.abs(target_rgb.astype(np.float32) - pred_rgb.astype(np.float32)).mean(axis=2)
    return {
        "sky_mae": round(float(err[: int(h * 0.36)].mean()), 3),
        "mountain_mae": round(float(err[int(h * 0.25) : int(h * 0.56)].mean()), 3),
        "lake_mae": round(float(err[int(h * 0.54) : int(h * 0.82)].mean()), 3),
        "foreground_mae": round(float(err[int(h * 0.72) :].mean()), 3),
    }


def _allocate_grid_quotas(
    energy_map: np.ndarray,
    rows: int,
    cols: int,
    total_budget: int,
    *,
    floor_frac: float = 0.30,
    power: float = 1.35,
) -> list[tuple[int, int, int, int, int, int, int]]:
    """Distribute ``total_budget`` across a uniform ``rows x cols`` grid:
    ``floor_frac`` uniformly guaranteed + ``1 - floor_frac`` proportional to cell energy^power.
    Returns list of ``(r, c, x0, y0, x1, y1, quota)``.
    """
    h, w = energy_map.shape[:2]
    n_cells = rows * cols
    if total_budget <= 0 or n_cells <= 0:
        return []
    cells = []
    energies = []
    for r in range(rows):
        y0, y1 = (h * r) // rows, (h * (r + 1)) // rows
        for c in range(cols):
            x0, x1 = (w * c) // cols, (w * (c + 1)) // cols
            cells.append((r, c, x0, y0, x1, y1))
            energies.append(max(1e-4, float(energy_map[y0:y1, x0:x1].mean())))

    floor_each = max(1, int(math.floor(total_budget * floor_frac / n_cells)))
    if floor_each * n_cells > total_budget:
        floor_each = total_budget // n_cells
    quotas = [floor_each] * n_cells
    rem = total_budget - sum(quotas)
    if rem > 0:
        weights = np.asarray(energies, dtype=np.float64) ** power
        probs = weights / float(weights.sum())
        raw = probs * rem
        extra = np.floor(raw).astype(int)
        leftover = rem - int(extra.sum())
        if leftover > 0:
            order = np.argsort(-(raw - extra))
            for idx in order[:leftover]:
                extra[idx] += 1
        for i in range(n_cells):
            quotas[i] += int(extra[i])
    return [(*cells[i], quotas[i]) for i in range(n_cells)]


def run_arch_b_pro(
    src_path: Path,
    out_dir: Path,
    *,
    glaze_budget: int = 56,
    lift_budget: int = 14,
    grid_cols: int = 3,
    grid_rows: int = 2,
    scumble_budget: int = 72,
    mid_budget: int = 85,
    detail_budget: int = 115,
    micro_cols: int = 4,
    micro_rows: int = 3,
    micro_budget: int = 120,
    target_max_ops: int = 465,
    refit_steps: int = 45,
    seed: int = 7,
) -> dict:
    """Run Arch B-Pro v2.2: conservative border crop + energy-weighted mid/fine/micro layers."""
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
    t_f32 = src_rgb.astype(np.float32)
    rng = np.random.default_rng(seed)

    tex_scan = scan_canvas_texture(src_rgb, extract_tile=True)
    sheet = sheet_from_scan(tex_scan, (w, h), seed=seed)
    if sheet is None:
        sheet = _make_soft_sheet((w, h), tone=tex_scan["estimated_profile"]["tone"], seed=seed)
    edge_soft_gate = compute_soft_edge_gate(src_rgb)
    detail_wm = compute_detail_weight_map(src_rgb, grain_sigma=float(tex_scan["grain_sigma"]))
    local_gran_map = compute_local_granulation_map(src_rgb)
    tx, ty, _coh, _en = compute_tangent_flow(src_rgb, smooth_sigma=1.8, tensor_sigma=4.5)

    def _gran_from_pts(pts_seq, scale_fac: float = 1.0) -> float:
        arr = np.asarray(pts_seq, dtype=np.float32)
        gx0 = int(np.clip(np.floor(arr[:, 0].min()), 0, w - 1))
        gy0 = int(np.clip(np.floor(arr[:, 1].min()), 0, h - 1))
        gx1 = int(np.clip(np.ceil(arr[:, 0].max()) + 1, gx0 + 1, w))
        gy1 = int(np.clip(np.ceil(arr[:, 1].max()) + 1, gy0 + 1, h))
        return round(float(np.clip(local_gran_map[gy0:gy1, gx0:gx1].mean() * scale_fac, 0.0, 0.72)), 3)

    # --- Layer 1: Seamless wet-on-wet color mesh (1 op) ---
    base_im, mesh_op = build_wash_mesh(src_rgb, grid_w=22, grid_h=14)
    ops: list[dict] = [mesh_op]
    canvas = np.asarray(base_im, dtype=np.float32)
    base_mae = float(np.abs(t_f32 - canvas).mean())

    # --- Layer 2A: Lost-and-Found transparent glazes (soft_edge_glaze) ---
    glaze_scales = [max(14.0, side * 0.075), max(9.0, side * 0.042), max(5.0, side * 0.022)]
    glaze_added = 0
    for step_i in range(glaze_budget):
        scale = glaze_scales[min(len(glaze_scales) - 1, (step_i * len(glaze_scales)) // max(1, glaze_budget))]
        err = t_f32 - canvas
        polys = _extract_contour_polygons(err, scale=scale, percentiles=(82, 91), max_polys=18, min_area=8.0)
        if not polys:
            continue
        best_op = None
        best_gain = 1e-2
        best_pack = None
        for pts in polys:
            s_t = 0.65 if scale <= 12.0 else 0.95
            s_w = min(6.5, max(2.8, scale * 0.22))
            probe = {
                "kind": "soft_edge_glaze",
                "layer": 2,
                "points": pts,
                "sigma_tight": round(s_t, 2),
                "sigma_wide": round(s_w, 2),
                "tooth_mix": 0.22,
                "granulation": _gran_from_pts(pts, 1.0),
                "alpha": 255,
                "rgb": [128, 128, 128],
                "blend": "normal",
            }
            box, u = render_op_unit_mask((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
            l, t, r, b = box
            if r <= l or b <= t:
                continue
            gain, opt_bl, opt_rgb, opt_a = _solve_best_rgb_alpha(
                canvas[t:b, l:r],
                t_f32[t:b, l:r],
                u,
                blends=("normal", "multiply"),
                alpha_grid=(64, 112, 164, 218),
            )
            if gain > best_gain:
                best_gain = gain
                best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                best_pack = (box, u)
        if best_op is not None and best_pack is not None:
            _composite_op_inplace(canvas, best_pack[0], best_pack[1], best_op)
            ops.append(best_op)
            glaze_added += 1

    # --- Layer 2B: Positive-residual Lifting Washes (high-aspect rays, glints, lit crests) ---
    lift_added = 0
    for _ in range(lift_budget):
        pos_res = np.maximum(0.0, (t_f32 - canvas).mean(axis=2))
        sm_pos = cv.GaussianBlur(pos_res, (0, 0), 2.5)
        flat_p = sm_pos.ravel()
        p96 = float(np.percentile(flat_p, 96))
        if p96 < 4.5:
            break
        hot = np.flatnonzero(flat_p >= p96)
        chosen = rng.choice(hot, size=min(10, len(hot)), replace=False)
        best_op = None
        best_gain = 1e-2
        best_pack = None
        for idx_px in chosen:
            cy, cx = int(idx_px // w), int(idx_px % w)
            ang = math.atan2(float(ty[cy, cx]), float(tx[cy, cx]))
            rx = float(rng.uniform(side * 0.045, side * 0.14))
            ry = float(max(2.0, rx * rng.uniform(0.10, 0.24)))
            gx0 = int(np.clip(cx - rx, 0, w - 1))
            gy0 = int(np.clip(cy - rx, 0, h - 1))
            gx1 = int(np.clip(cx + rx + 1, gx0 + 1, w))
            gy1 = int(np.clip(cy + rx + 1, gy0 + 1, h))
            gran = round(float(local_gran_map[gy0:gy1, gx0:gx1].mean()), 3)
            probe = {
                "kind": "lift_wash",
                "layer": 2,
                "blend": "screen",
                "x": cx,
                "y": cy,
                "rx": round(rx, 1),
                "ry": round(ry, 1),
                "angle": round(ang, 3),
                "tooth_mix": 0.28,
                "granulation": gran,
                "alpha": 255,
                "rgb": [250, 246, 236],
            }
            box, u = render_op_unit_mask((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
            l, t, r, b = box
            if r <= l or b <= t:
                continue
            gain, opt_bl, opt_rgb, opt_a = _solve_best_rgb_alpha(
                canvas[t:b, l:r],
                t_f32[t:b, l:r],
                u,
                blends=("screen",),
                alpha_grid=(40, 72, 108, 148),
            )
            if gain > best_gain:
                best_gain = gain
                best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                best_pack = (box, u)
        if best_op is not None and best_pack is not None:
            _composite_op_inplace(canvas, best_pack[0], best_pack[1], best_op)
            ops.append(best_op)
            lift_added += 1

    # --- Layer 3A: Energy-Weighted Uniform Grid Granulated Scumble (30% floor + 70% energy) ---
    wm_norm = detail_wm / max(1e-3, float(detail_wm.mean()))
    wm_soft = 0.70 + 0.55 * np.clip(wm_norm, 0.0, 2.2)
    err_now = np.abs(t_f32 - canvas).mean(axis=2) * wm_soft
    scumble_plan = _allocate_grid_quotas(err_now, grid_rows, grid_cols, scumble_budget, floor_frac=0.30, power=1.30)
    scumble_counts: dict[str, int] = {}
    for gr, gc, x0, y0, x1, y1, quota in scumble_plan:
        cw = x1 - x0
        cell_key = f"r{gr}_c{gc}"
        added = 0
        for _ in range(quota):
            err_c = np.abs(t_f32[y0:y1, x0:x1] - canvas[y0:y1, x0:x1]).mean(axis=2)
            sm_ec = cv.GaussianBlur(err_c, (0, 0), 1.4)
            flat_c = sm_ec.ravel()
            p86 = float(np.percentile(flat_c, 86))
            hot_c = np.flatnonzero(flat_c >= max(2.6, p86))
            if len(hot_c) == 0:
                break
            chosen = rng.choice(hot_c, size=min(10, len(hot_c)), replace=False)
            best_op = None
            best_gain = 1e-2
            best_pack = None
            for idx_px in chosen:
                cy = y0 + int(idx_px // cw)
                cx = x0 + int(idx_px % cw)
                sg = float(edge_soft_gate[cy, cx])
                hsteps = 5 if sg >= 0.45 else 4
                slen = float(rng.uniform(3.6 + 1.8 * sg, 5.0 + 2.0 * sg))
                pts = _trace_flow_points(cx, cy, tx, ty, half_steps=hsteps, step_len=slen, horiz_bias=0.0)
                if len(pts) < 2:
                    continue
                wv = float(rng.uniform(3.0 + 4.8 * sg, 5.8 + 9.5 * sg))
                brist = 5 if sg >= 0.55 else (4 if sg >= 0.30 else 3)
                probe = {
                    "kind": "granulated_scumble",
                    "layer": 3,
                    "grid_cell": [gr, gc],
                    "points": pts,
                    "width": round(wv, 2),
                    "bristles": brist,
                    "soft_sigma": round(0.32 + 0.45 * sg, 2),
                    "tooth_mode": "wet" if sg >= 0.45 else "dry",
                    "tooth_mix": round(0.32 + 0.24 * sg, 2),
                    "granulation": _gran_from_pts(pts, 1.0),
                    "alpha": 255,
                    "rgb": [128, 128, 128],
                    "blend": "normal",
                }
                box, u = render_op_unit_mask((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
                l, t, r, b = box
                if r <= l or b <= t:
                    continue
                gain, opt_bl, opt_rgb, opt_a = _solve_best_rgb_alpha(
                    canvas[t:b, l:r],
                    t_f32[t:b, l:r],
                    u,
                    blends=("normal", "multiply", "screen"),
                    alpha_grid=(72, 120, 168, 214),
                )
                if gain > best_gain:
                    best_gain = gain
                    best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                    best_pack = (box, u)
            if best_op is not None and best_pack is not None:
                _composite_op_inplace(canvas, best_pack[0], best_pack[1], best_op)
                ops.append(best_op)
                added += 1
        scumble_counts[cell_key] = added

    # --- Layer 3B: Mid-Frequency Contour Bridge (scale 5.5 -> 3.6px, energy-weighted) ---
    err_mid_map = np.abs(t_f32 - canvas).mean(axis=2) * wm_soft
    mid_plan = _allocate_grid_quotas(err_mid_map, grid_rows, grid_cols, mid_budget, floor_frac=0.30, power=1.35)
    mid_added = 0
    for gr, gc, x0, y0, x1, y1, quota in mid_plan:
        for step_m in range(quota):
            err_sub = np.abs(t_f32[y0:y1, x0:x1] - canvas[y0:y1, x0:x1]).mean(axis=2) * wm_soft[y0:y1, x0:x1]
            sm_sub = cv.GaussianBlur(err_sub, (0, 0), 3.0)
            ly, lx = map(int, np.unravel_index(int(np.argmax(sm_sub)), sm_sub.shape))
            cy, cx = y0 + ly, x0 + lx
            half = 64 if step_m < quota // 2 else 46
            roi = (max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half))
            sc_mid = 5.6 if step_m < quota // 2 else 3.6
            polys = _extract_contour_polygons(
                t_f32 - canvas,
                scale=sc_mid,
                percentiles=(78, 88),
                roi=roi,
                max_polys=14,
                min_area=5.0,
            )
            best_op = None
            best_gain = 1e-2
            best_pack = None
            for pts in polys:
                probe = {
                    "kind": "soft_edge_glaze",
                    "subkind": "mid_shape",
                    "layer": 3,
                    "grid_cell": [gr, gc],
                    "points": pts,
                    "sigma_tight": 0.52,
                    "sigma_wide": 1.65,
                    "tooth_mix": 0.16,
                    "granulation": _gran_from_pts(pts, 0.70),
                    "alpha": 255,
                    "rgb": [128, 128, 128],
                    "blend": "normal",
                }
                box, u = render_op_unit_mask((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
                l, t, r, b = box
                if r <= l or b <= t:
                    continue
                gain, opt_bl, opt_rgb, opt_a = _solve_best_rgb_alpha(
                    canvas[t:b, l:r],
                    t_f32[t:b, l:r],
                    u,
                    blends=("normal", "multiply", "screen"),
                    alpha_grid=(84, 136, 188, 236),
                )
                if gain > best_gain:
                    best_gain = gain
                    best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                    best_pack = (box, u)
            if best_op is not None and best_pack is not None:
                _composite_op_inplace(canvas, best_pack[0], best_pack[1], best_op)
                ops.append(best_op)
                mid_added += 1

    # --- Layer 4A: Fine Crisp Contours (energy-weighted 4x3 grid: 30% floor + 70% energy) ---
    p85_wm = float(np.percentile(detail_wm, 85))
    hi_mask = (detail_wm >= p85_wm).astype(np.float32)
    err_fine_map = np.abs(t_f32 - canvas).mean(axis=2) * (0.55 + 1.45 * hi_mask)
    fine_plan = _allocate_grid_quotas(err_fine_map, micro_rows, micro_cols, detail_budget, floor_frac=0.30, power=1.40)
    detail_added = 0
    for gr, gc, x0, y0, x1, y1, quota in fine_plan:
        for step_f in range(quota):
            err_mag = np.abs(t_f32[y0:y1, x0:x1] - canvas[y0:y1, x0:x1]).mean(axis=2) * (
                0.55 + 1.45 * hi_mask[y0:y1, x0:x1]
            )
            sm_d = cv.GaussianBlur(err_mag, (0, 0), 2.0)
            ly, lx = map(int, np.unravel_index(int(np.argmax(sm_d)), sm_d.shape))
            if step_f % 3 == 2:
                flat_d = sm_d.ravel()
                p94 = float(np.percentile(flat_d, 94))
                hot_d = np.flatnonzero(flat_d >= max(3.0, p94))
                if len(hot_d) > 0:
                    idx_px = int(rng.choice(hot_d))
                    ly, lx = idx_px // (x1 - x0), idx_px % (x1 - x0)
            cy, cx = y0 + ly, x0 + lx
            half = 36 if step_f < quota // 2 else 22
            roi = (max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half))
            polys = _extract_contour_polygons(
                t_f32 - canvas,
                scale=2.4 if step_f < quota // 2 else 1.35,
                percentiles=(78, 88),
                roi=roi,
                max_polys=14,
                min_area=2.0,
            )
            best_op = None
            best_gain = 1e-2
            best_pack = None
            for pts in polys:
                probe = {
                    "kind": "fine_shape",
                    "layer": 4,
                    "grid_cell": [gr, gc],
                    "points": pts,
                    "sigma_tight": 0.35,
                    "sigma_wide": 0.35,
                    "tooth_mix": 0.08,
                    "granulation": _gran_from_pts(pts, 0.35),
                    "alpha": 255,
                    "rgb": [128, 128, 128],
                    "blend": "normal",
                }
                box, u = render_op_unit_mask((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
                l, t, r, b = box
                if r <= l or b <= t:
                    continue
                gain, opt_bl, opt_rgb, opt_a = _solve_best_rgb_alpha(
                    canvas[t:b, l:r],
                    t_f32[t:b, l:r],
                    u,
                    blends=("normal", "multiply", "screen"),
                    alpha_grid=(96, 152, 208, 250),
                    weight_sub=detail_wm[t:b, l:r],
                )
                if gain > best_gain:
                    best_gain = gain
                    best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                    best_pack = (box, u)
            if best_op is not None and best_pack is not None:
                _composite_op_inplace(canvas, best_pack[0], best_pack[1], best_op)
                ops.append(best_op)
                detail_added += 1

    # --- Layer 4B: Energy-Weighted 4x3 Grid Micro Fragmentary Brushstrokes along flow ---
    err_micro_map = np.abs(t_f32 - canvas).mean(axis=2) * wm_soft
    micro_plan = _allocate_grid_quotas(err_micro_map, micro_rows, micro_cols, micro_budget, floor_frac=0.30, power=1.40)
    micro_added = 0
    for mr, mc, mx0, my0, mx1, my1, quota in micro_plan:
        mcw = mx1 - mx0
        for _ in range(quota):
            err_m = np.abs(t_f32[my0:my1, mx0:mx1] - canvas[my0:my1, mx0:mx1]).mean(axis=2) * wm_soft[my0:my1, mx0:mx1]
            sm_m = cv.GaussianBlur(err_m, (0, 0), 1.0)
            flat_m = sm_m.ravel()
            p88 = float(np.percentile(flat_m, 88))
            hot_m = np.flatnonzero(flat_m >= max(2.6, p88))
            if len(hot_m) == 0:
                break
            chosen = rng.choice(hot_m, size=min(8, len(hot_m)), replace=False)
            best_op = None
            best_gain = 1e-2
            best_pack = None
            for idx_px in chosen:
                cy = my0 + int(idx_px // mcw)
                cx = mx0 + int(idx_px % mcw)
                hsteps = int(rng.integers(2, 4))
                slen = float(rng.uniform(2.2, 3.6))
                pts = _trace_flow_points(cx, cy, tx, ty, half_steps=hsteps, step_len=slen, horiz_bias=0.0)
                if len(pts) < 2:
                    continue
                wv = float(rng.uniform(1.3, 3.0))
                brist = int(rng.integers(1, 4))
                probe = {
                    "kind": "granulated_scumble",
                    "subkind": "micro_scumble",
                    "layer": 4,
                    "grid_cell": [mr, mc],
                    "points": pts,
                    "width": round(wv, 2),
                    "bristles": brist,
                    "soft_sigma": 0.25,
                    "tooth_mode": "dry",
                    "tooth_mix": 0.24,
                    "granulation": _gran_from_pts(pts, 0.70),
                    "alpha": 255,
                    "rgb": [128, 128, 128],
                    "blend": "normal",
                }
                box, u = render_op_unit_mask((w, h), probe, sheet=sheet, edge_soft_gate=edge_soft_gate)
                l, t, r, b = box
                if r <= l or b <= t:
                    continue
                gain, opt_bl, opt_rgb, opt_a = _solve_best_rgb_alpha(
                    canvas[t:b, l:r],
                    t_f32[t:b, l:r],
                    u,
                    blends=("normal", "multiply", "screen"),
                    alpha_grid=(84, 140, 196, 245),
                )
                if gain > best_gain:
                    best_gain = gain
                    best_op = {**probe, "blend": opt_bl, "rgb": opt_rgb, "alpha": opt_a}
                    best_pack = (box, u)
            if best_op is not None and best_pack is not None:
                _composite_op_inplace(canvas, best_pack[0], best_pack[1], best_op)
                ops.append(best_op)
                micro_added += 1

    raw_im = replay_wet_pro((w, h), ops, sheet=sheet, edge_soft_gate=edge_soft_gate)
    raw_diff = t_f32 - np.asarray(raw_im, dtype=np.float32)
    raw_mae = float(np.abs(raw_diff).mean())
    raw_rmse = float(np.sqrt((raw_diff * raw_diff).mean()))
    raw_ops = len(ops)

    # Compaction to <= target_max_ops
    ops_compact, pruned_cnt = _compact_ops_by_gain(
        (w, h), ops, src_rgb, sheet=sheet, edge_soft_gate=edge_soft_gate, max_ops=target_max_ops
    )

    # Exact analytic-gradient global RGB+Alpha refit (on interior canvas)
    ops_final, refit_stats = refit_wet_pro_ops(
        (w, h),
        ops_compact,
        src_rgb,
        sheet=sheet,
        edge_soft_gate=edge_soft_gate,
        weight_map=detail_wm,
        steps=refit_steps,
    )

    inner_final_im = replay_wet_pro((w, h), ops_final, sheet=sheet, edge_soft_gate=edge_soft_gate)
    inner_final_np = np.asarray(inner_final_im, dtype=np.float32)
    in_diff = t_f32 - inner_final_np
    interior_mae = float(np.abs(in_diff).mean())
    interior_rmse = float(np.sqrt((in_diff * in_diff).mean()))

    # Re-attach conservative border matte into wash_mesh op for full-canvas replay
    if any(v > 0 for v in border_crop):
        ops_final[0] = {
            **ops_final[0],
            "border_crop": [int(bl), int(bt), int(br), int(bb)],
            "border_rgb": [int(c) for c in border_rgb],
        }

    final_im = replay_wet_pro((w_full, h_full), ops_final, sheet=sheet, edge_soft_gate=edge_soft_gate)
    final_np = np.asarray(final_im, dtype=np.float32)
    f_diff = full_rgb.astype(np.float32) - final_np
    final_mae = float(np.abs(f_diff).mean())
    final_rmse = float(np.sqrt((f_diff * f_diff).mean()))
    zones_mae = compute_zone_maes(full_rgb, final_np)

    gran_vals = [float(op["granulation"]) for op in ops_final[1:] if "granulation" in op]
    gran_stats = (
        {
            "min": round(float(min(gran_vals)), 3),
            "median": round(float(np.median(gran_vals)), 3),
            "max": round(float(max(gran_vals)), 3),
            "count": len(gran_vals),
        }
        if gran_vals
        else {"min": 0.0, "median": 0.0, "max": 0.0, "count": 0}
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    base_im.save(out_dir / "wash_mesh_base.png")
    raw_im.save(out_dir / "raw_preview.png")
    final_im.save(out_dir / "final_preview.png")
    (out_dir / "operations.json").write_text(json.dumps(ops_final, indent=2), encoding="utf-8")

    # Verify exact replay determinism (self-check on full canvas)
    verify_im = replay_wet_pro(
        (w_full, h_full),
        json.loads((out_dir / "operations.json").read_text(encoding="utf-8")),
        sheet=sheet,
        edge_soft_gate=edge_soft_gate,
    )
    replay_max_diff = int(np.abs(np.asarray(verify_im, dtype=np.int16) - np.asarray(final_im, dtype=np.int16)).max())

    tex_save = {k: v for k, v in tex_scan.items() if k != "tile_f32"}
    report = {
        "source": str(src_path),
        "arch": "B_pro_v2_2_energy_midbridge_watercolor",
        "size": [w_full, h_full],
        "interior_size": [w, h],
        "border_crop": [int(bl), int(bt), int(br), int(bb)],
        "border_rgb": [int(c) for c in border_rgb],
        "base_mae": round(base_mae, 3),
        "layer_counts": {
            "wash_mesh": 1,
            "soft_edge_glaze": glaze_added,
            "lift_wash": lift_added,
            "granulated_scumble_grid": scumble_counts,
            "mid_shape": mid_added,
            "fine_shape": detail_added,
            "micro_scumble": micro_added,
        },
        "granulation_stats": gran_stats,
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
        "refit": refit_stats,
        "replay_max_diff": replay_max_diff,
        "paper_scan": tex_save,
        "seconds": round(perf_counter() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
