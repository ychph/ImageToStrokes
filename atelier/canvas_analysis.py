"""Adaptive canvas-texture scanner and grain-aware detail importance map.

Zero heavy dependencies (pure NumPy + PIL) so it runs identically on local CPU
and GPU servers, and feeds directly into:
- ``paper.py`` / ``moe_loop.py`` (adaptive paper/canvas grain decoupling)
- ``global_refit.py`` & ``moe_loop.select_focus_rois`` (detail-weighted optimization)
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def _gauss_blur_f32(arr: np.ndarray, radius: float) -> np.ndarray:
    """Fast separable 1D Gaussian blur in pure NumPy (supports any float32 range)."""
    sigma = float(radius)
    if sigma <= 0.1:
        return arr.astype(np.float32, copy=True)
    k = max(1, int(np.ceil(sigma * 3.0)))
    xs = np.arange(-k, k + 1, dtype=np.float32)
    kern = np.exp(-0.5 * (xs / sigma) ** 2)
    kern /= kern.sum()
    # Horizontal pass
    pad_x = np.pad(arr.astype(np.float32), ((0, 0), (k, k)), mode="edge")
    tmp = np.zeros_like(arr, dtype=np.float32)
    for i, w in enumerate(kern):
        tmp += w * pad_x[:, i : i + arr.shape[1]]
    # Vertical pass
    pad_y = np.pad(tmp, ((k, k), (0, 0)), mode="edge")
    out = np.zeros_like(arr, dtype=np.float32)
    for i, w in enumerate(kern):
        out += w * pad_y[i : i + arr.shape[0], :]
    return out


def _make_seamless_tile(patch: np.ndarray, tile_size: int = 64) -> np.ndarray:
    """Create a zero-mean seamless tile via cosine-blended half-shift overlap."""
    ph, pw = patch.shape[:2]
    if ph < tile_size or pw < tile_size:
        im = Image.fromarray(patch.astype(np.float32), mode="F").resize(
            (tile_size, tile_size), Image.Resampling.BILINEAR
        )
        p = np.asarray(im, dtype=np.float32)
    else:
        y0 = (ph - tile_size) // 2
        x0 = (pw - tile_size) // 2
        p = patch[y0 : y0 + tile_size, x0 : x0 + tile_size].astype(np.float32)
    p = p - float(p.mean())
    shifted = np.roll(np.roll(p, tile_size // 2, axis=0), tile_size // 2, axis=1)
    u = np.linspace(0.0, np.pi, tile_size, dtype=np.float32)
    w1d = np.sin(u) ** 2
    w2d = w1d[:, None] * w1d[None, :]
    blended = p * w2d + shifted * (1.0 - w2d)
    blended = blended - float(blended.mean())
    return blended.astype(np.float32)


def scan_canvas_texture(
    src_rgb: np.ndarray,
    *,
    grid: int = 8,
    tile_size: int = 64,
    extract_tile: bool = True,
) -> dict:
    """Scan an input artwork to estimate whether it has paper/canvas grain.

    Returns a JSON-serializable report dict (plus optional ``tile_f32`` array
    when ``extract_tile=True``):
    - ``has_paper_grain``: True when genuine global substrate texture is detected
    - ``grain_sigma``: estimated high-frequency substrate std (0..255 scale)
    - ``medium_hint``: 'digital_smooth' | 'paper_grain' | 'woven_canvas'
    - ``dominant_scale``: estimated grain scale in pixels (2..10)
    - ``directional``: True for woven canvas / directional fibre paper
    - ``estimated_profile``: continuous parameters compatible with ``paper.Profile``
    """
    rgb = src_rgb.astype(np.float32)
    h, w = rgb.shape[:2]
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # Separate fine grain (high-freq) from mid-freq structural content
    blur_fine = _gauss_blur_f32(gray, 1.4)
    blur_mid = _gauss_blur_f32(gray, 5.0)
    hf = gray - blur_fine
    mid_content = np.abs(blur_fine - blur_mid)

    gy, gx = np.gradient(blur_mid)
    struct_grad = np.hypot(gx, gy)

    # Trim outer 6% border so museum scan margins/frames don't skew substrate statistics
    py = min(h // 16, max(0, int(round(h * 0.06))))
    px = min(w // 16, max(0, int(round(w * 0.06))))
    y_start, y_end = py, h - py
    x_start, x_end = px, w - px
    ih, iw = y_end - y_start, x_end - x_start

    # Scan interior grid patches and pick the calmest (lowest structural content) cells
    gh = max(2, min(grid, ih // 24))
    gw = max(2, min(grid, iw // 24))
    cell_h = ih // gh
    cell_w = iw // gw

    cells = []
    for r in range(gh):
        for c in range(gw):
            y0, y1 = y_start + r * cell_h, y_start + (r + 1) * cell_h
            x0, x1 = x_start + c * cell_w, x_start + (c + 1) * cell_w
            s_energy = float(struct_grad[y0:y1, x0:x1].mean() + 0.5 * mid_content[y0:y1, x0:x1].mean())
            hf_patch = hf[y0:y1, x0:x1]
            # Robust MAD-based sigma ignores isolated hairline strokes inside a calm patch
            med = float(np.median(hf_patch))
            mad_sigma = 1.4826 * float(np.median(np.abs(hf_patch - med)))
            # Color neutrality of HF: paper grain modulates luminance mostly uniformly across RGB
            c_hf = rgb[y0:y1, x0:x1] - np.stack(
                [_gauss_blur_f32(rgb[y0:y1, x0:x1, ch], 1.4) for ch in range(3)], axis=2
            )
            chroma_std = float(np.std(c_hf - c_hf.mean(axis=2, keepdims=True)))
            lum_std = float(np.std(hf_patch)) + 1e-4
            chroma_ratio = chroma_std / lum_std
            cells.append(
                {
                    "s_energy": s_energy,
                    "mad_sigma": mad_sigma,
                    "chroma_ratio": chroma_ratio,
                    "box": (x0, y0, x1, y1),
                    "tone": rgb[y0:y1, x0:x1].mean(axis=(0, 1)).tolist(),
                }
            )

    cells.sort(key=lambda d: d["s_energy"])
    top_k = max(2, min(8, len(cells) // 4))
    calm = cells[:top_k]

    sigmas = [c["mad_sigma"] for c in calm]
    grain_sigma = float(np.median(sigmas))
    # Consistency across calm patches: real paper grain is uniform across the sheet
    sigma_iqr = float(np.percentile(sigmas, 75) - np.percentile(sigmas, 25)) if len(sigmas) >= 3 else 0.0
    uniformity = float(np.clip(1.0 - sigma_iqr / max(1.0, grain_sigma), 0.0, 1.0))

    # Measure directional/woven anisotropy on the calmest patches via 2D FFT
    aniso_vals = []
    scale_vals = []
    for c in calm[:4]:
        x0, y0, x1, y1 = c["box"]
        p = hf[y0:y1, x0:x1]
        p = p - float(p.mean())
        ph, pw = p.shape
        if ph >= 16 and pw >= 16:
            win = np.hanning(ph)[:, None] * np.hanning(pw)[None, :]
            spec = np.abs(np.fft.fftshift(np.fft.fft2(p * win))) ** 2
            cy, cx = ph // 2, pw // 2
            yy, xx = np.ogrid[:ph, :pw]
            rr = np.hypot(yy - cy, xx - cx)
            ring = (rr >= 3.0) & (rr <= min(cy, cx) * 0.85)
            if ring.any():
                # Axis-aligned energy (horizontal + vertical weave) vs diagonal
                axis_mask = ring & ((np.abs(yy - cy) <= 2) | (np.abs(xx - cx) <= 2))
                diag_mask = ring & (~axis_mask)
                axis_mean = float(spec[axis_mask].mean()) if axis_mask.any() else 0.0
                diag_mean = float(spec[diag_mask].mean()) if diag_mask.any() else 1e-6
                aniso_vals.append(axis_mean / max(1e-6, diag_mean))
                # Dominant wavelength from spectral centroid
                w_spec = spec[ring]
                r_mean = float((rr[ring] * w_spec).sum() / max(1e-6, float(w_spec.sum())))
                dom_px = float(np.clip(min(ph, pw) / max(1.0, r_mean), 2.0, 12.0))
                scale_vals.append(dom_px)

    anisotropy = float(np.median(aniso_vals)) if aniso_vals else 1.0
    dominant_scale = int(round(float(np.median(scale_vals)))) if scale_vals else 3
    directional = bool(anisotropy >= 1.85 and grain_sigma >= 2.2)

    # Paper grain decision: digital art typically has grain_sigma < 1.8;
    # strong grain (>= 4.5) is always textured even if pigment coverage varies.
    has_paper_grain = bool(
        (grain_sigma >= 4.5) or (grain_sigma >= 2.2 and uniformity >= 0.35)
    )
    if not has_paper_grain:
        medium_hint = "digital_smooth"
    elif directional:
        medium_hint = "woven_canvas"
    else:
        medium_hint = "paper_grain"

    # Estimate bright substrate tone from the brightest calm patch
    brightest = max(calm, key=lambda c: sum(c["tone"]))
    tone = [int(np.clip(round(v), 0, 255)) for v in brightest["tone"]]

    # Continuous profile parameters compatible with paper.Profile
    relief = round(float(np.clip((grain_sigma - 1.5) / 40.0, 0.0, 0.25)), 4) if has_paper_grain else 0.0
    tooth = round(float(np.clip((grain_sigma - 1.5) / 18.0, 0.0, 0.85)), 4) if has_paper_grain else 0.0
    granulation = round(float(np.clip(tooth * 0.85, 0.0, 0.75)), 4)

    result = {
        "has_paper_grain": has_paper_grain,
        "medium_hint": medium_hint,
        "grain_sigma": round(grain_sigma, 3),
        "uniformity": round(uniformity, 3),
        "anisotropy": round(anisotropy, 3),
        "dominant_scale": dominant_scale,
        "directional": directional,
        "estimated_profile": {
            "tone": tone,
            "scale": dominant_scale,
            "relief": relief,
            "tooth": tooth,
            "granulation": granulation,
            "directional": directional,
        },
    }
    if extract_tile and has_paper_grain:
        x0, y0, x1, y1 = calm[0]["box"]
        result["tile_f32"] = _make_seamless_tile(hf[y0:y1, x0:x1], tile_size=tile_size)
    return result


def compute_detail_weight_map(
    target_rgb: np.ndarray,
    *,
    grain_sigma: float = 0.0,
    min_weight: float = 0.65,
    max_weight: float = 3.2,
) -> np.ndarray:
    """Compute a grain-aware spatial importance weight map (mean=1.0).

    Boosts high-contrast fine edges, local color accents, and dense micro-details
    while pre-smoothing away uniform paper grain when ``grain_sigma > 2.0``.
    """
    rgb = target_rgb.astype(np.float32)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # Suppress paper grain before measuring true structural edges
    pre_sigma = 0.8 + float(np.clip(grain_sigma / 5.0, 0.0, 1.8))
    clean_gray = _gauss_blur_f32(gray, pre_sigma)

    gy, gx = np.gradient(clean_gray)
    grad = np.hypot(gx, gy)
    g90 = max(1.0, float(np.percentile(grad, 90)))
    edge_score = np.clip(grad / g90, 0.0, 2.5)

    # Local detail density (mid-fine contrast that highlights eyes/badges/hairlines)
    detail = np.abs(clean_gray - _gauss_blur_f32(clean_gray, pre_sigma * 2.8))
    d90 = max(1.0, float(np.percentile(detail, 90)))
    detail_score = np.clip(detail / d90, 0.0, 2.5)

    # Local chroma salience (small vivid highlights/accents like eyes, gems, indicators)
    c_mean = rgb.mean(axis=2, keepdims=True)
    chroma = np.linalg.norm(rgb - c_mean, axis=2)
    chroma_local = np.abs(chroma - _gauss_blur_f32(chroma, 8.0))
    c90 = max(1.0, float(np.percentile(chroma_local, 90)))
    chroma_score = np.clip(chroma_local / c90, 0.0, 2.0)

    raw = 1.0 + 0.75 * edge_score + 0.65 * detail_score + 0.35 * chroma_score
    smooth = _gauss_blur_f32(raw, 3.0)
    normed = smooth / max(1e-4, float(smooth.mean()))
    return np.clip(normed, min_weight, max_weight).astype(np.float32)


def classify_painting_style(
    src_rgb: np.ndarray,
    *,
    use_line: bool,
    tex_scan: dict | None = None,
) -> dict:
    """Route artwork to an ablation-backed style architecture & module policy.

    Styles:
    - ``cel_anime``: crisp lineart + smooth digital base -> bristle ON, focus ON
    - ``pen_wash``: lineart + paper grain or low-saturation wash -> bristle OFF, focus ON
    - ``soft_watercolor``: lineless + low/mid grain -> bristle OFF, focus ON
    - ``dry_textured``: strong paper grain / impasto (sigma >= 6) -> Architecture C candidate
    """
    if tex_scan is None:
        tex_scan = scan_canvas_texture(src_rgb, extract_tile=False)
    grain_sigma = float(tex_scan["grain_sigma"])
    rgb = src_rgb.astype(np.float32)
    sat = float((rgb.max(axis=2) - rgb.min(axis=2)).mean())

    if grain_sigma >= 6.0:
        return {
            "style": "dry_textured",
            "arch": "C_dry_flow",
            "allow_bristle": True,
            "use_focus": False,
            "use_detail_weight": True,
            "use_global_refit": True,
            "grain_sigma": round(grain_sigma, 3),
            "mean_sat": round(sat, 2),
        }
    if not use_line:
        return {
            "style": "soft_watercolor",
            "arch": "B_soft_wash",
            "allow_bristle": False,
            "use_focus": True,
            "use_detail_weight": True,
            "use_global_refit": True,
            "grain_sigma": round(grain_sigma, 3),
            "mean_sat": round(sat, 2),
        }
    if grain_sigma >= 1.0 or sat < 28.0:
        return {
            "style": "pen_wash",
            "arch": "A_pen_wash",
            "allow_bristle": False,
            "use_focus": True,
            "use_detail_weight": True,
            "use_global_refit": True,
            "grain_sigma": round(grain_sigma, 3),
            "mean_sat": round(sat, 2),
        }
    return {
        "style": "cel_anime",
        "arch": "A_cel_anime",
        "allow_bristle": True,
        "use_focus": True,
        "use_detail_weight": True,
        "use_global_refit": True,
        "grain_sigma": round(grain_sigma, 3),
        "mean_sat": round(sat, 2),
    }
