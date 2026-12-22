"""Next-gen physical watercolor brush renderer: UV Textured Ribbon + Pigment Depletion + Wet Rim.

Pure NumPy + OpenCV, fully deterministic, drop-in compatible with ``unit_mask`` in [0, 1]
so existing closed-form solvers and analytic Global Refit require zero structural changes.
"""

from __future__ import annotations

import math

import cv2 as cv
import numpy as np

from paper import Sheet


def _smoothstep(edge0, edge1, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / np.maximum(1e-5, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _chaikin_smooth(arr: np.ndarray, iters: int = 2) -> np.ndarray:
    """Subdivide polyline with Chaikin corner-cutting while pinning exact endpoints."""
    pts = arr
    for _ in range(iters):
        if len(pts) < 3:
            break
        q = 0.75 * pts[:-1] + 0.25 * pts[1:]
        r = 0.25 * pts[:-1] + 0.75 * pts[1:]
        inter = np.empty((len(pts) * 2 - 2, 2), dtype=np.float32)
        inter[0::2] = q
        inter[1::2] = r
        pts = np.vstack([pts[0:1], inter[1:-1], pts[-1:]])
    return pts


def render_ribbon_stroke_mask(
    size: tuple[int, int],
    pts: list[list[float]] | np.ndarray,
    *,
    width: float = 8.0,
    bristles: int = 7,
    depletion: float = 0.70,
    wetness: float = 0.25,
    edge_darkening: float = 0.35,
    pressure: tuple[float, float, float] | list[float] | None = None,
    water_load: float | None = None,
    concentration: float | None = None,
    smooth_iters: int = 2,
    sheet: Sheet | None = None,
    seed: int = 1,
) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """Render a physical UV-mapped ribbon brushstroke mask in [0, 1].

    Features:
    - Exact vectorized ``(u, v)`` ribbon coordinates along arbitrary curved polylines.
    - Configurable 3-point ``pressure`` curve ``(p_start, p_mid, p_end)`` driving stroke width,
      bristle splay, and paper valley penetration depth.
    - Decoupled ``water_load`` (capillary rim, valley granulation, bristle fusion) and pigment
      ``concentration`` (core opacity, depletion rate, edge-vs-center migration).
    - Full backward compatibility when ``pressure``, ``water_load``, and ``concentration`` are None.
    """
    w_img, h_img = size
    arr = np.asarray(pts, dtype=np.float32)
    if arr.ndim != 2 or len(arr) < 2:
        return (0, 0, 0, 0), np.zeros((0, 0), dtype=np.float32)
    if len(arr) >= 3 and smooth_iters > 0:
        arr = _chaikin_smooth(arr, iters=int(smooth_iters))

    width = max(1.4, float(width))
    max_p = 1.0
    if pressure is not None and len(pressure) >= 3:
        max_p = max(1.0, float(max(pressure[0], pressure[1], pressure[2])))
    pad = int(math.ceil(width * 0.85 * max_p)) + 3
    l = max(0, int(math.floor(float(arr[:, 0].min()))) - pad)
    t = max(0, int(math.floor(float(arr[:, 1].min()))) - pad)
    r = min(w_img, int(math.ceil(float(arr[:, 0].max()))) + pad + 1)
    b = min(h_img, int(math.ceil(float(arr[:, 1].max()))) + pad + 1)
    if r <= l or b <= t:
        return (l, t, l, t), np.zeros((0, 0), dtype=np.float32)

    pw, ph = r - l, b - t
    local = arr - np.array([[l, t]], dtype=np.float32)

    # Cumulative arc-length parameterization u in [0, 1]
    seg_vecs = local[1:] - local[:-1]
    seg_lens = np.hypot(seg_vecs[:, 0], seg_vecs[:, 1])
    total_len = float(seg_lens.sum())
    if total_len < 1e-3:
        return (l, t, l, t), np.zeros((0, 0), dtype=np.float32)
    cum_u = np.concatenate([[0.0], np.cumsum(seg_lens) / total_len]).astype(np.float32)

    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)

    # Vectorized closest-point projection over all curve segments
    best_d2 = np.full((ph, pw), 1e12, dtype=np.float32)
    best_u = np.zeros((ph, pw), dtype=np.float32)
    best_perp = np.zeros((ph, pw), dtype=np.float32)

    for i in range(len(local) - 1):
        sl = float(seg_lens[i])
        if sl < 1e-4:
            continue
        ax, ay = float(local[i, 0]), float(local[i, 1])
        dx, dy = float(seg_vecs[i, 0]), float(seg_vecs[i, 1])
        inv_l2 = 1.0 / (sl * sl)
        px = xx - ax
        py = yy - ay
        proj = np.clip((px * dx + py * dy) * inv_l2, 0.0, 1.0)
        qx = ax + proj * dx
        qy = ay + proj * dy
        rx = xx - qx
        ry = yy - qy
        d2 = rx * rx + ry * ry
        better = d2 < best_d2
        if better.any():
            best_d2 = np.where(better, d2, best_d2)
            seg_u = cum_u[i] + proj * (cum_u[i + 1] - cum_u[i])
            best_u = np.where(better, seg_u, best_u)
            # Signed perpendicular distance using left-hand normal (-dy, dx)/sl
            s_perp = (px * (-dy) + py * dx) / sl
            best_perp = np.where(better, s_perp, best_perp)

    dist = np.sqrt(best_d2)

    # Brush pressure envelope along u in [0, 1]
    use_phys = (pressure is not None) or (water_load is not None) or (concentration is not None)
    water_eff = float(np.clip(wetness if water_load is None else water_load, 0.0, 1.0))
    conc_eff = float(np.clip(0.60 if concentration is None else concentration, 0.10, 1.0))

    if pressure is not None and len(pressure) >= 3:
        p0 = float(np.clip(pressure[0], 0.15, 1.40))
        p1 = float(np.clip(pressure[1], 0.15, 1.40))
        p2 = float(np.clip(pressure[2], 0.15, 1.40))
        omu = 1.0 - best_u
        p_u = np.clip(omu * omu * p0 + 2.0 * omu * best_u * p1 + best_u * best_u * p2, 0.12, 1.40)
        half_w = np.maximum(0.48, 0.5 * width * p_u)
    else:
        # Legacy envelope preserved bit-for-bit when pressure is None
        entry = 0.42 + 0.58 * _smoothstep(0.0, 0.14, best_u)
        exit_taper = 1.0 - 0.62 * _smoothstep(0.68, 1.0, best_u)
        p_u = entry * exit_taper
        half_w = np.maximum(0.55, 0.5 * width * p_u)

    # Normalized ribbon cross-coordinate v in [-1, 1]
    v_norm = best_perp / half_w
    abs_v = np.abs(v_norm)

    # Soft outer footprint (anti-aliased edge)
    aa_band = np.clip(0.9 / np.maximum(0.9, half_w), 0.08, 0.45)
    body = 1.0 - _smoothstep(1.0 - aa_band, 1.0 + aa_band, abs_v)
    # Also softly round caps at u=0 and u=1 using Euclidean dist
    end_cap = 1.0 - _smoothstep(half_w * 0.85, half_w * 1.15, dist)
    footprint = np.minimum(body, end_cap)
    if float(footprint.max()) < 1e-4:
        return (l, t, r, b), np.zeros((ph, pw), dtype=np.float32)

    # Organic multi-bristle hair tracks across v (with subtle splay along u)
    rng = np.random.default_rng(int(seed) & 0xFFFF)
    n_b = max(2, int(bristles))
    if n_b <= 2 or width < 2.2:
        bristle_prof = np.ones((ph, pw), dtype=np.float32)
    else:
        centers = np.linspace(-0.78, 0.78, n_b).astype(np.float32)
        centers += rng.uniform(-0.08, 0.08, size=n_b).astype(np.float32)
        strengths = rng.uniform(0.68, 1.05, size=n_b).astype(np.float32)
        phases = rng.uniform(0.0, 2.0 * math.pi, size=n_b).astype(np.float32)
        hair_sig = max(0.14, 1.15 / n_b)
        inv_2s2 = 0.5 / (hair_sig * hair_sig)
        bristle_prof = np.zeros((ph, pw), dtype=np.float32)
        for c_i, s_i, ph_i in zip(centers, strengths, phases):
            # Subtle organic hair drift along u
            c_u = c_i + 0.07 * np.sin(best_u * 4.5 + ph_i)
            dv = v_norm - c_u
            bristle_prof = np.maximum(bristle_prof, s_i * np.exp(-dv * dv * inv_2s2))
        if use_phys:
            # High pressure or high water merges bristles; light dry lift separates hair tracks
            bristle_sep = np.clip((0.86 - 0.58 * water_eff) * (1.22 - 0.38 * p_u), 0.10, 0.88)
            bristle_prof = (1.0 - bristle_sep) + bristle_sep * np.clip(bristle_prof, 0.0, 1.0)
        else:
            bristle_sep = float(np.clip(0.82 - 0.55 * wetness, 0.15, 0.85))
            bristle_prof = (1.0 - bristle_sep) + bristle_sep * np.clip(bristle_prof, 0.0, 1.0)

    u_mask = footprint * bristle_prof

    # Paper height interaction: pressure penetration + pigment depletion (飞白) + wet capillary rim
    if sheet is not None:
        z = np.asarray(sheet.height.crop((l, t, r, b)), dtype=np.float32)
        # h01: 0 = deep valley, 1 = high paper peak
        h01 = np.clip((z - 58.0) / 140.0, 0.0, 1.0)

        dry_strength = float(np.clip(1.0 - water_eff, 0.0, 1.0))
        if use_phys:
            # High pigment concentration depletes slower; low concentration runs dry faster
            dep_eff = float(np.clip(depletion * (1.25 - 0.55 * conc_eff), 0.0, 1.0))
            if dep_eff > 0.02 and dry_strength > 0.05:
                # Heavy local pressure pushes paint into paper valleys; light pressure skims only peaks
                press_relief = np.clip(1.22 - 0.58 * p_u, 0.25, 1.35)
                # Dense opaque paint (high conc + low water) also resists skipping
                conc_relief = float(np.clip(1.12 - 0.42 * conc_eff, 0.55, 1.10))
                thresh = dry_strength * conc_relief * press_relief * (
                    0.08 + 0.68 * dep_eff * (best_u ** 1.15)
                )
                dry_catch = _smoothstep(thresh - 0.14, thresh + 0.16, h01)
                tail_fade = 1.0 - 0.35 * dep_eff * (best_u ** 1.4)
                u_mask = u_mask * dry_catch * tail_fade

            if water_eff > 0.12:
                valley = 1.0 - h01
                # Low-concentration watery washes migrate strongly toward edges & valleys
                mig_factor = float(np.clip(1.38 - 0.68 * conc_eff, 0.55, 1.35))
                # Slight center hollowing for very watery, dilute washes (classic watercolor bloom)
                center_hollow = 1.0 - 0.26 * water_eff * (1.0 - conc_eff) * (1.0 - abs_v * abs_v)
                gran_mod = 1.0 + 0.42 * water_eff * mig_factor * (valley - 0.45)
                rim_band = np.exp(-((abs_v - 0.80) / 0.19) ** 2) * footprint
                rim_boost = (
                    1.0
                    + float(edge_darkening) * water_eff * mig_factor * (0.55 + 0.95 * valley) * rim_band
                )
                u_mask = u_mask * center_hollow * gran_mod * rim_boost

            # Concentration modulates core body density (dilute washes stay airy, gouache accents stay solid)
            if conc_eff > 0.72 and water_eff < 0.38:
                # Subtle bodycolor solidity boost under pressure
                body_boost = 1.0 + 0.22 * (conc_eff - 0.72) / 0.28 * np.clip(p_u, 0.5, 1.2)
                u_mask = u_mask * body_boost
        else:
            # 1) Legacy along-stroke dry-out / pigment depletion (飞白)
            if depletion > 0.02 and dry_strength > 0.05:
                thresh = dry_strength * (0.10 + 0.72 * float(depletion) * (best_u ** 1.15))
                dry_catch = _smoothstep(thresh - 0.14, thresh + 0.16, h01)
                tail_fade = 1.0 - 0.35 * float(depletion) * (best_u ** 1.4)
                u_mask = u_mask * dry_catch * tail_fade

            # 2) Legacy wet watercolor granulation + capillary edge darkening (Curtis '97)
            if wetness > 0.15:
                valley = 1.0 - h01
                gran_mod = 1.0 + 0.38 * float(wetness) * (valley - 0.45)
                rim_band = np.exp(-((abs_v - 0.78) / 0.20) ** 2) * footprint
                rim_boost = 1.0 + float(edge_darkening) * float(wetness) * (0.55 + 0.90 * valley) * rim_band
                u_mask = u_mask * gran_mod * rim_boost

    return (l, t, r, b), np.clip(u_mask, 0.0, 1.0).astype(np.float32)


def sample_physical_brush_params(
    edge_soft: float,
    detail_weight: float,
    grain_factor: float,
    rng: np.random.Generator,
    *,
    role: str = "micro_dab",
) -> dict:
    """Zero-hardcoding image-adaptive physical brush parameters (pressure, water_load, concentration).

    - Soft/atmospheric zones (high ``edge_soft``) -> higher ``water_load``, lower ``concentration``,
      swell pressure ``(light, medium, light)``, stronger capillary edge darkening.
    - Crisp/detail zones (low ``edge_soft``, high ``detail_weight``) -> lower ``water_load``,
      higher ``concentration`` (gouache/bodycolor), decisive press-in pressure.
    - Mid-textured zones -> dry-brush skimming with organic pressure lift.
    """
    sg = float(np.clip(edge_soft, 0.0, 1.0))
    dw = float(np.clip(detail_weight, 0.2, 2.5))
    gf = float(max(0.25, grain_factor))

    if role == "sable_line":
        # Fine dark calligraphic / structural ink-watercolor line: press-in & taper lift
        p0 = float(rng.uniform(0.75, 1.10))
        p1 = float(rng.uniform(0.85, 1.12))
        p2 = float(rng.uniform(0.18, 0.42))
        water = float(np.clip(0.22 + 0.30 * sg + rng.uniform(-0.06, 0.06), 0.10, 0.65))
        conc = float(np.clip(0.78 - 0.22 * sg + rng.uniform(-0.08, 0.08), 0.45, 0.98))
        return {
            "pressure": [round(p0, 2), round(p1, 2), round(p2, 2)],
            "water_load": round(water, 2),
            "concentration": round(conc, 2),
            "depletion": round(float(0.32 * gf), 2),
            "edge_darkening": round(0.28 * water, 2),
        }

    if role == "scratch_line":
        # Crisp bright highlight / bodycolor lift: low water, high opaque concentration
        p0 = float(rng.uniform(0.55, 0.95))
        p1 = float(rng.uniform(0.90, 1.15))
        p2 = float(rng.uniform(0.20, 0.45))
        water = float(np.clip(0.10 + 0.18 * sg + rng.uniform(-0.04, 0.04), 0.05, 0.38))
        conc = float(np.clip(0.84 - 0.12 * sg + rng.uniform(-0.06, 0.06), 0.60, 0.98))
        return {
            "pressure": [round(p0, 2), round(p1, 2), round(p2, 2)],
            "water_load": round(water, 2),
            "concentration": round(conc, 2),
            "depletion": round(float(0.38 * gf), 2),
            "edge_darkening": round(0.12 * water, 2),
        }

    # General micro_dab / painterly stroke: 3 physical regimes driven by local softness & detail
    if sg > 0.58:
        # Wet atmospheric wash dab: high water, lower pigment concentration, soft swell
        p0 = float(rng.uniform(0.32, 0.55))
        p1 = float(rng.uniform(0.92, 1.18))
        p2 = float(rng.uniform(0.25, 0.50))
        water = float(np.clip(0.55 + 0.32 * sg + rng.uniform(-0.08, 0.08), 0.45, 0.92))
        conc = float(np.clip(0.48 - 0.20 * sg + rng.uniform(-0.10, 0.12), 0.20, 0.72))
        dep = float(np.clip(0.35 * gf, 0.10, 0.50))
        edge_d = float(np.clip(0.55 * water, 0.18, 0.65))
    elif sg < 0.30 and dw > 1.05:
        # Crisp focal bodycolor / gouache accent: low water, high concentration, firm press
        p0 = float(rng.uniform(0.82, 1.18))
        p1 = float(rng.uniform(0.85, 1.12))
        p2 = float(rng.uniform(0.22, 0.55))
        water = float(np.clip(0.10 + 0.22 * sg + rng.uniform(-0.05, 0.08), 0.06, 0.36))
        conc = float(np.clip(0.76 + 0.12 * min(1.5, dw - 0.8) + rng.uniform(-0.08, 0.08), 0.58, 0.98))
        dep = float(np.clip(0.45 * gf, 0.15, 0.65))
        edge_d = float(np.clip(0.18 * water, 0.02, 0.22))
    else:
        # Textured dry-to-damp painterly drag: organic feibai & tooth interaction
        choice = int(rng.integers(0, 3))
        if choice == 0:  # Press-in & flick-out
            p0, p1, p2 = float(rng.uniform(0.85, 1.15)), float(rng.uniform(0.75, 1.00)), float(rng.uniform(0.18, 0.35))
        elif choice == 1:  # Swell & lift
            p0, p1, p2 = float(rng.uniform(0.38, 0.62)), float(rng.uniform(0.95, 1.20)), float(rng.uniform(0.22, 0.42))
        else:  # Light skimming dry drag
            p0, p1, p2 = float(rng.uniform(0.45, 0.72)), float(rng.uniform(0.58, 0.85)), float(rng.uniform(0.20, 0.40))
        water = float(np.clip(0.18 + 0.38 * sg + rng.uniform(-0.08, 0.10), 0.10, 0.62))
        conc = float(np.clip(0.56 - 0.12 * sg + rng.uniform(-0.14, 0.18), 0.28, 0.88))
        dep = float(np.clip(0.68 * gf, 0.22, 0.85))
        edge_d = float(np.clip(0.32 * water, 0.05, 0.38))

    return {
        "pressure": [round(p0, 2), round(p1, 2), round(p2, 2)],
        "water_load": round(water, 2),
        "concentration": round(conc, 2),
        "depletion": round(dep, 2),
        "edge_darkening": round(edge_d, 2),
    }
