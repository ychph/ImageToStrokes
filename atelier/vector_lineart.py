"""Continuous variable-width quadratic Bezier lineart tracer.

Upgrades fragmented skeleton polylines into longer, smoother, variable-width
quadratic Bezier strokes that map cleanly to Atelier ``taper_curve`` ops:
1. Skeleton graph tracing with stabilized multi-pixel tangent junction joining.
2. Endpoint tangent + width + color bridging across tiny anti-aliasing gaps.
3. Exact Euclidean distance transform (via scipy/cv2 or fast Chamfer fallback)
   preserving natural stroke taper at tips and corners.
4. Recursive quadratic Bezier arc fitting with per-arc ``[w0, w1, w2]`` profiles.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw

from stroke_field import skeleton


def _distance_transform(mask: np.ndarray) -> np.ndarray:
    """Compute Euclidean distance transform (uses cv2/scipy if available, else Chamfer)."""
    m_u8 = mask.astype(np.uint8)
    try:
        import cv2 as cv

        return cv.distanceTransform(m_u8, cv.DIST_L2, 5).astype(np.float32)
    except ImportError:
        pass
    try:
        from scipy.ndimage import distance_transform_edt

        return distance_transform_edt(mask).astype(np.float32)
    except ImportError:
        pass

    # Pure-NumPy 2-pass Chamfer (1, sqrt(2)) fallback
    h, w = mask.shape
    dist = np.where(mask, 1e6, 0.0).astype(np.float32)
    s2 = np.float32(1.4142135)
    for y in range(h):
        for x in range(w):
            v = dist[y, x]
            if v == 0.0:
                continue
            if y > 0:
                v = min(v, dist[y - 1, x] + 1.0)
                if x > 0:
                    v = min(v, dist[y - 1, x - 1] + s2)
                if x + 1 < w:
                    v = min(v, dist[y - 1, x + 1] + s2)
            if x > 0:
                v = min(v, dist[y, x - 1] + 1.0)
            dist[y, x] = v
    for y in range(h - 1, -1, -1):
        for x in range(w - 1, -1, -1):
            v = dist[y, x]
            if v == 0.0:
                continue
            if y + 1 < h:
                v = min(v, dist[y + 1, x] + 1.0)
                if x + 1 < w:
                    v = min(v, dist[y + 1, x + 1] + s2)
                if x > 0:
                    v = min(v, dist[y + 1, x - 1] + s2)
            if x + 1 < w:
                v = min(v, dist[y, x + 1] + 1.0)
            dist[y, x] = v
    return dist


def _trace_joined_skeleton(mask: np.ndarray, *, join_cos: float = -0.62, lookback: int = 7):
    """Trace 1px skeleton with stabilized tangent continuation through junctions."""
    ys, xs = np.nonzero(skeleton(mask))
    pixels = set(zip(xs.tolist(), ys.tolist()))
    graph: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for x, y in sorted(pixels):
        graph[x, y] = [
            (x + i, y + j)
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            if (x + i, y + j) in pixels
            and (i or j)
            and not (i and j and ((x + i, y) in pixels or (x, y + j) in pixels))
        ]

    links: dict[tuple[tuple[int, int], tuple[int, int]], tuple[int, int]] = {}
    for p, ns in graph.items():
        if len(ns) == 2:
            a, b = ns
            links[p, a] = b
            links[p, b] = a
        elif len(ns) > 2:
            tangents = {}
            for a in ns:
                prev, q = p, a
                for _ in range(lookback):
                    if len(graph[q]) != 2:
                        break
                    prev, q = q, next(k for k in graph[q] if k != prev)
                v = np.subtract(q, p).astype(np.float64)
                nrm = float(np.linalg.norm(v))
                tangents[a] = v / max(1e-6, nrm)
            for cost, a, b in sorted(
                (float(tangents[a] @ tangents[b]), a, b) for a, b in combinations(ns, 2)
            ):
                if cost < join_cos and (p, a) not in links and (p, b) not in links:
                    links[p, a] = b
                    links[p, b] = a

    seen = set()
    edges = [(p, q) for p in graph for q in graph[p]]
    paths = []
    for p, q in sorted(edges, key=lambda e: e in links):
        if (p, q) in seen:
            continue
        path = [p]
        while q is not None and (p, q) not in seen:
            seen.update([(p, q), (q, p)])
            path.append(q)
            p, q = q, links.get((q, p))
        paths.append(np.asarray(path, dtype=np.float32))
    return paths


def _endpoint_dir(pts: np.ndarray, at_end: bool, span: int = 6) -> np.ndarray:
    n = len(pts)
    k = min(span, n - 1)
    if k <= 0:
        return np.zeros(2, dtype=np.float32)
    v = (pts[-1] - pts[-1 - k]) if at_end else (pts[0] - pts[k])
    nrm = float(np.linalg.norm(v))
    return (v / nrm).astype(np.float32) if nrm > 1e-5 else np.zeros(2, dtype=np.float32)


def _bridge_fragments(
    paths: list[np.ndarray],
    widths_list: list[np.ndarray],
    colors: list[np.ndarray],
    *,
    max_gap: float = 6.5,
    min_align: float = 0.62,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Iteratively stitch nearby collinear fragments across small gaps."""
    alive = [True] * len(paths)
    cur_p = list(paths)
    cur_w = list(widths_list)
    cur_c = list(colors)

    # Spatial grid bucketing for fast O(N) neighbor lookup
    cell = max(8.0, max_gap * 1.5)

    def _run_pass() -> int:
        merges = 0
        buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for i, ok in enumerate(alive):
            if not ok or len(cur_p[i]) < 2:
                continue
            for end_flag, pt in ((0, cur_p[i][0]), (1, cur_p[i][-1])):
                key = (int(pt[0] // cell), int(pt[1] // cell))
                buckets.setdefault(key, []).append((i, end_flag))

        # Process longest strokes first so major hair/contour lines absorb fragments
        order = sorted(
            (i for i, ok in enumerate(alive) if ok and len(cur_p[i]) >= 2),
            key=lambda idx: len(cur_p[idx]),
            reverse=True,
        )
        for i in order:
            if not alive[i]:
                continue
            for end_i in (1, 0):
                if not alive[i]:
                    break
                pi = cur_p[i][-1] if end_i == 1 else cur_p[i][0]
                di = _endpoint_dir(cur_p[i], at_end=(end_i == 1))
                if float(np.linalg.norm(di)) < 0.5:
                    continue
                wi = float(cur_w[i][-1] if end_i == 1 else cur_w[i][0])
                ci = cur_c[i]
                gx, gy = int(pi[0] // cell), int(pi[1] // cell)

                best_j = None
                best_end_j = 0
                best_score = 1e9
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for j, end_j in buckets.get((gx + dx, gy + dy), ()):
                            if j == i or not alive[j]:
                                continue
                            pj = cur_p[j][-1] if end_j == 1 else cur_p[j][0]
                            gap_vec = pj - pi
                            dist = float(np.linalg.norm(gap_vec))
                            if dist > max_gap:
                                continue
                            dj = _endpoint_dir(cur_p[j], at_end=(end_j == 1))
                            # Outgoing directions should point toward each other: di . (-dj) high
                            tang_align = float(di @ (-dj))
                            if tang_align < min_align:
                                continue
                            if dist > 1.25:
                                g_unit = gap_vec / dist
                                if float(di @ g_unit) < min_align * 0.85:
                                    continue
                                if float((-dj) @ g_unit) < min_align * 0.85:
                                    continue
                            wj = float(cur_w[j][-1] if end_j == 1 else cur_w[j][0])
                            w_ratio = max(wi, wj) / max(0.5, min(wi, wj))
                            if w_ratio > 2.2:
                                continue
                            c_diff = float(np.linalg.norm(ci - cur_c[j]))
                            if c_diff > 75.0:
                                continue
                            sc = dist + 2.5 * (1.0 - tang_align) + 0.02 * c_diff
                            if sc < best_score:
                                best_score = sc
                                best_j = j
                                best_end_j = end_j

                if best_j is not None:
                    # Orient i so merge happens at end of i, and j at start of j
                    p1, w1 = (cur_p[i], cur_w[i]) if end_i == 1 else (cur_p[i][::-1], cur_w[i][::-1])
                    p2, w2 = (cur_p[best_j], cur_w[best_j]) if best_end_j == 0 else (cur_p[best_j][::-1], cur_w[best_j][::-1])
                    # Drop duplicate overlapping endpoint if gap < 0.5
                    if float(np.linalg.norm(p1[-1] - p2[0])) < 0.5:
                        p2, w2 = p2[1:], w2[1:]
                    cur_p[i] = np.concatenate([p1, p2], axis=0)
                    cur_w[i] = np.concatenate([w1, w2], axis=0)
                    n1, n2 = len(p1), len(p2)
                    cur_c[i] = (cur_c[i] * n1 + cur_c[best_j] * n2) / max(1, n1 + n2)
                    alive[best_j] = False
                    merges += 1
        return merges

    for _ in range(4):
        if _run_pass() == 0:
            break

    out_p, out_w, out_c = [], [], []
    for i, ok in enumerate(alive):
        if ok:
            out_p.append(cur_p[i])
            out_w.append(cur_w[i])
            out_c.append(cur_c[i])
    return out_p, out_w, out_c


def _fit_quad_bezier_recursive(
    pts: np.ndarray,
    widths: np.ndarray,
    *,
    tol: float = 1.0,
    max_depth: int = 6,
    depth: int = 0,
) -> list[dict]:
    """Fit a polyline + width profile into piecewise quadratic Bezier arcs."""
    n = len(pts)
    if n < 2:
        return []
    if n == 2:
        mid = 0.5 * (pts[0] + pts[1])
        mw = 0.5 * (widths[0] + widths[1])
        return [
            {
                "points": [pts[0].tolist(), mid.tolist(), pts[1].tolist()],
                "widths": [float(widths[0]), float(mw), float(widths[1])],
            }
        ]

    # Chord-length parameterization
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum[-1])
    if total_len < 1e-4:
        return []
    u = (cum / total_len).astype(np.float64)

    # Fix endpoints P0=pts[0], P2=pts[-1] and solve least-squares for middle control P1
    b0 = (1.0 - u) ** 2
    b1 = 2.0 * (1.0 - u) * u
    b2 = u**2
    denom = float((b1 * b1).sum())
    if denom < 1e-6:
        p1 = 0.5 * (pts[0] + pts[-1])
    else:
        rhs = pts - b0[:, None] * pts[0] - b2[:, None] * pts[-1]
        p1 = (b1[:, None] * rhs).sum(axis=0) / denom

    pred = b0[:, None] * pts[0] + b1[:, None] * p1 + b2[:, None] * pts[-1]
    err = np.linalg.norm(pred - pts, axis=1)
    max_err = float(err.max())

    # Also check width profile fit
    w0, w2 = float(widths[0]), float(widths[-1])
    if denom < 1e-6:
        w1 = float(np.median(widths))
    else:
        wrhs = widths - b0 * w0 - b2 * w2
        w1 = float(np.clip((b1 * wrhs).sum() / denom, 0.5, 16.0))
    w_pred = b0 * w0 + b1 * w1 + b2 * w2
    w_err = float(np.abs(w_pred - widths).max())

    if (max_err <= tol and w_err <= max(0.85, tol * 0.9)) or depth >= max_depth or n < 5:
        return [
            {
                "points": [
                    [round(float(pts[0, 0]), 2), round(float(pts[0, 1]), 2)],
                    [round(float(p1[0]), 2), round(float(p1[1]), 2)],
                    [round(float(pts[-1, 0]), 2), round(float(pts[-1, 1]), 2)],
                ],
                "widths": [round(w0, 2), round(w1, 2), round(w2, 2)],
            }
        ]

    # Split at worst error point (clamped away from endpoints)
    split = int(np.clip(int(np.argmax(err)), max(2, n // 4), min(n - 3, (3 * n) // 4)))
    left = _fit_quad_bezier_recursive(pts[: split + 1], widths[: split + 1], tol=tol, max_depth=max_depth, depth=depth + 1)
    right = _fit_quad_bezier_recursive(pts[split:], widths[split:], tol=tol, max_depth=max_depth, depth=depth + 1)
    return left + right


def trace_variable_bezier_strokes(
    final_line: Image.Image,
    *,
    ink_thresh: float = 0.16,
    fit_tol: float = 1.05,
    max_gap: float = 6.5,
    join_cos: float = -0.62,
    min_length: float = 4.5,
) -> list[dict]:
    """Trace an RGBA lineart image into ordered variable-width quadratic Bezier strokes."""
    rgba_im = final_line.convert("RGBA")
    if rgba_im.getbbox() is None:
        return []
    rgba = np.asarray(rgba_im)
    ink = rgba[:, :, 3].astype(np.float32) / 255.0
    mask = ink > ink_thresh
    if not mask.any():
        return []

    h, w = ink.shape
    dist = _distance_transform(mask)
    raw_paths = _trace_joined_skeleton(mask, join_cos=join_cos)

    valid_paths, valid_widths, valid_colors = [], [], []
    for p in raw_paths:
        if len(p) < 3:
            continue
        xi = np.clip(np.rint(p[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.rint(p[:, 1]).astype(int), 0, h - 1)
        # Preserve natural taper (no aggressive upper clamp)
        w_prof = np.clip(2.0 * dist[yi, xi], 0.65, 14.0).astype(np.float32)
        # Light 3-tap smoothing on width profile
        if len(w_prof) >= 3:
            w_pad = np.pad(w_prof, 1, mode="edge")
            w_prof = (0.25 * w_pad[:-2] + 0.5 * w_pad[1:-1] + 0.25 * w_pad[2:]).astype(np.float32)
        rgb = np.median(rgba[yi, xi, :3], axis=0).astype(np.float32)
        valid_paths.append(p)
        valid_widths.append(w_prof)
        valid_colors.append(rgb)

    merged_p, merged_w, merged_c = _bridge_fragments(
        valid_paths, valid_widths, valid_colors, max_gap=max_gap
    )

    strokes = []
    for p, wp, rgb in zip(merged_p, merged_w, merged_c):
        length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        if length < min_length:
            continue
        xi = np.clip(np.rint(p[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.rint(p[:, 1]).astype(int), 0, h - 1)
        alpha = int(np.clip(round(255.0 * float(np.median(ink[yi, xi]))), 32, 255))
        arcs = _fit_quad_bezier_recursive(p, wp, tol=fit_tol)
        if not arcs:
            continue
        strokes.append(
            {
                "kind": "bezier_chain",
                "arcs": arcs,
                "width": round(float(np.median(wp)), 2),
                "alpha": alpha,
                "rgb": np.rint(np.clip(rgb, 0, 255)).astype(int).tolist(),
                "length": round(length, 1),
            }
        )

    strokes.sort(key=lambda s: -s["length"])
    return strokes


def render_bezier_strokes(
    size: tuple[int, int],
    strokes: list[dict],
    *,
    supersample: int = 2,
    background: tuple[int, int, int] | None = None,
) -> Image.Image:
    """Render variable-width quadratic Bezier stroke chains onto an RGBA/RGB canvas."""
    k = max(1, int(supersample))
    hi = Image.new("RGBA", (size[0] * k, size[1] * k), (0, 0, 0, 0))

    for st in strokes:
        rgb = tuple(int(c) for c in st["rgb"])
        alpha = int(st.get("alpha", 255))
        sample_pts: list[tuple[float, float]] = []
        sample_r: list[float] = []
        for arc in st["arcs"]:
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
                sample_pts.append((float(xy[j, 0]) * k + 0.5 * k, float(xy[j, 1]) * k + 0.5 * k))
                sample_r.append(max(0.35, 0.5 * float(wu[j]) * k - 0.35))

        if len(sample_pts) < 2:
            continue
        xs = [p[0] for p in sample_pts]
        ys = [p[1] for p in sample_pts]
        pad = int(math.ceil(max(sample_r))) + 2
        bx0 = max(0, int(math.floor(min(xs))) - pad)
        by0 = max(0, int(math.floor(min(ys))) - pad)
        bx1 = min(hi.width, int(math.ceil(max(xs))) + pad + 1)
        by1 = min(hi.height, int(math.ceil(max(ys))) + pad + 1)
        if bx1 <= bx0 or by1 <= by0:
            continue
        mask = Image.new("L", (bx1 - bx0, by1 - by0), 0)
        md = ImageDraw.Draw(mask)
        lpts = [(px - bx0, py - by0) for px, py in sample_pts]
        for (px, py), r in zip(lpts, sample_r):
            md.ellipse((px - r, py - r, px + r, py + r), fill=255)
        for (x0, y0), r0, (x1, y1), r1 in zip(lpts, sample_r, lpts[1:], sample_r[1:]):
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
        if alpha < 255:
            mask = mask.point(lambda v: (v * alpha) // 255)
        patch = Image.new("RGBA", mask.size, (*rgb, 0))
        patch.putalpha(mask)
        hi.alpha_composite(patch, (bx0, by0))

    out = hi.resize(size, Image.Resampling.LANCZOS) if k > 1 else hi
    if background is None:
        return out
    bg = Image.new("RGBA", size, (*background, 255))
    return Image.alpha_composite(bg, out).convert("RGB")
