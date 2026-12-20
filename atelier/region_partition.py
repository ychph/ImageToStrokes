"""Spatial-color region partitioning with connected splitting and forced oversized-region splits."""

from collections import deque

import numpy as np
from PIL import Image, ImageDraw

REGION_PALETTE = (
    (235, 85, 85),
    (75, 185, 115),
    (80, 155, 240),
    (235, 185, 65),
    (195, 105, 225),
    (65, 210, 215),
    (240, 130, 65),
    (150, 210, 80),
    (220, 115, 165),
    (115, 175, 155),
    (175, 145, 235),
    (215, 165, 95),
    (110, 200, 145),
    (200, 95, 115),
    (95, 130, 210),
    (185, 195, 75),
)


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8/float RGB image (H, W, 3) to OpenCV-scaled float32 Lab (0..255)."""
    srgb = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    lin = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb + 0.055) / 1.055) ** 2.4,
    )
    # sRGB D65 -> XYZ normalized by D65 white point (0.950456, 1.0, 1.088754)
    r, g, b = lin[:, :, 0], lin[:, :, 1], lin[:, :, 2]
    x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456
    y = 0.212671 * r + 0.715160 * g + 0.072169 * b
    z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    l_cv = (116.0 * fy - 16.0) * (255.0 / 100.0)
    a_cv = 500.0 * (fx - fy) + 128.0
    b_cv = 200.0 * (fy - fz) + 128.0
    return np.dstack([l_cv, a_cv, b_cv]).astype(np.float32)


def _kmeans_pp(
    feats: np.ndarray, k: int, *, seed: int = 0, iters: int = 25
) -> np.ndarray:
    """Deterministic NumPy k-means++ clustering returning (N,) int32 labels."""
    n = feats.shape[0]
    if n == 0 or k <= 1:
        return np.zeros(n, dtype=np.int32)
    k = min(int(k), n)
    rng = np.random.default_rng(seed)

    # K-means++ center initialization
    centers = np.empty((k, feats.shape[1]), dtype=np.float32)
    centers[0] = feats[int(rng.integers(0, n))]
    d2 = np.sum((feats - centers[0]) ** 2, axis=1)
    for c in range(1, k):
        total = float(d2.sum())
        if total <= 1e-8:
            centers[c:] = centers[0]
            k = c
            break
        probs = d2 / total
        idx = int(rng.choice(n, p=probs))
        centers[c] = feats[idx]
        if c + 1 < k:
            new_d2 = np.sum((feats - centers[c]) ** 2, axis=1)
            d2 = np.minimum(d2, new_d2)
    centers = centers[:k]

    labels = np.zeros(n, dtype=np.int32)
    f2 = np.sum(feats * feats, axis=1, keepdims=True)
    for step in range(iters):
        c2 = np.sum(centers * centers, axis=1)[None, :]
        dist2 = np.maximum(0.0, f2 - 2.0 * (feats @ centers.T) + c2)
        new_labels = np.argmin(dist2, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels) and step > 0:
            break
        labels = new_labels
        for c in range(k):
            mask = labels == c
            if mask.any():
                centers[c] = feats[mask].mean(axis=0)
            else:
                min_d = np.min(dist2, axis=1)
                centers[c] = feats[int(np.argmax(min_d))]
    return labels


def _split_connected_and_absorb(labels: np.ndarray, min_px: int) -> np.ndarray:
    """Split disconnected regions in one O(N) BFS pass and absorb tiny fragments."""
    gh, gw = labels.shape
    total = gh * gw
    lbl_flat = labels.ravel().tolist()
    visited = bytearray(total)
    new_flat = [-1] * total
    next_id = 0
    small_comps: list[list[int]] = []

    for start in range(total):
        if visited[start]:
            continue
        target = lbl_flat[start]
        visited[start] = 1
        q = deque([start])
        comp = [start]
        while q:
            idx = q.popleft()
            y, x = divmod(idx, gw)
            if x > 0:
                ni = idx - 1
                if not visited[ni] and lbl_flat[ni] == target:
                    visited[ni] = 1
                    q.append(ni)
                    comp.append(ni)
            if x + 1 < gw:
                ni = idx + 1
                if not visited[ni] and lbl_flat[ni] == target:
                    visited[ni] = 1
                    q.append(ni)
                    comp.append(ni)
            if y > 0:
                ni = idx - gw
                if not visited[ni] and lbl_flat[ni] == target:
                    visited[ni] = 1
                    q.append(ni)
                    comp.append(ni)
            if y + 1 < gh:
                ni = idx + gw
                if not visited[ni] and lbl_flat[ni] == target:
                    visited[ni] = 1
                    q.append(ni)
                    comp.append(ni)
        if len(comp) >= min_px:
            for pi in comp:
                new_flat[pi] = next_id
            next_id += 1
        else:
            small_comps.append(comp)

    if next_id == 0:
        return np.zeros((gh, gw), dtype=np.int32)

    if not small_comps:
        return np.asarray(new_flat, dtype=np.int32).reshape(gh, gw)

    pending = [pi for comp in small_comps for pi in comp]
    while pending:
        updates: list[tuple[int, int]] = []
        still: list[int] = []
        for idx in pending:
            y, x = divmod(idx, gw)
            counts: dict[int, int] = {}
            if x > 0 and new_flat[idx - 1] >= 0:
                nl = new_flat[idx - 1]
                counts[nl] = counts.get(nl, 0) + 1
            if x + 1 < gw and new_flat[idx + 1] >= 0:
                nl = new_flat[idx + 1]
                counts[nl] = counts.get(nl, 0) + 1
            if y > 0 and new_flat[idx - gw] >= 0:
                nl = new_flat[idx - gw]
                counts[nl] = counts.get(nl, 0) + 1
            if y + 1 < gh and new_flat[idx + gw] >= 0:
                nl = new_flat[idx + gw]
                counts[nl] = counts.get(nl, 0) + 1
            if counts:
                best = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                updates.append((idx, best))
            else:
                still.append(idx)
        if not updates:
            pending = still
            break
        for idx, best in updates:
            new_flat[idx] = best
        pending = still

    new_labels = np.asarray(new_flat, dtype=np.int32).reshape(gh, gw)
    if pending:
        ky, kx = np.nonzero(new_labels >= 0)
        for idx in pending:
            y, x = divmod(idx, gw)
            j = int(np.argmin((ky - y) ** 2 + (kx - x) ** 2))
            new_labels[y, x] = new_labels[ky[j], kx[j]]

    return new_labels


def _is_oversized(
    mask: np.ndarray, *, max_area_frac: float, max_span: float
) -> tuple[bool, float]:
    """Return (oversized, severity_score) for a candidate region mask on the coarse grid."""
    gh, gw = mask.shape
    area = int(mask.sum())
    if area < 8:
        return False, 0.0
    ys, xs = np.nonzero(mask)
    w_frac = float(xs.max() - xs.min() + 1) / max(1, gw)
    h_frac = float(ys.max() - ys.min() + 1) / max(1, gh)
    area_frac = float(area) / float(gh * gw)
    oversized = (
        area_frac > max_area_frac
        or (w_frac > max_span and h_frac > max_span)
        or (w_frac > 0.85 and area_frac > 0.10)
        or (h_frac > 0.85 and area_frac > 0.10)
    )
    score = area_frac * (0.5 + max(w_frac, h_frac) + 0.5 * min(w_frac, h_frac))
    return oversized, score


def coarse_clusters(
    src_rgb: np.ndarray,
    ids: np.ndarray | None = None,
    *,
    k: int = 6,
    spatial_weight: float = 95.0,
    max_area_frac: float = 0.18,
    max_span: float = 0.62,
    min_comp_frac: float = 0.015,
    max_regions: int = 14,
) -> np.ndarray:
    """Partition the canvas into compact, connected spatial-color regions with forced splitting."""
    h, w = src_rgb.shape[:2]
    scale = min(128, max(h, w)) / max(1, max(h, w))
    gw, gh = max(2, round(w * scale)), max(2, round(h * scale))
    small_rgb = np.asarray(
        Image.fromarray(src_rgb.astype(np.uint8)).resize((gw, gh), Image.Resampling.BOX)
    )
    lab = _rgb_to_lab(small_rgb)

    if ids is not None and int(ids.max()) > 0:
        ids_s = np.asarray(
            Image.fromarray(ids.astype(np.int32)).resize(
                (gw, gh), Image.Resampling.NEAREST
            ),
            dtype=np.int32,
        )
        flat_id = ids_s.ravel()
        max_id = int(flat_id.max()) + 1
        cnt = np.maximum(1, np.bincount(flat_id, minlength=max_id)).astype(np.float32)
        reg_lab = np.stack(
            [
                np.bincount(flat_id, weights=lab[:, :, c].ravel(), minlength=max_id)
                / cnt
                for c in range(3)
            ],
            axis=1,
        ).astype(np.float32)
        lab = 0.5 * lab + 0.5 * reg_lab[ids_s]

    yy, xx = np.mgrid[0:gh, 0:gw]
    xn = (xx.astype(np.float32) / max(1, gw - 1)) * float(spatial_weight)
    yn = (yy.astype(np.float32) / max(1, gh - 1)) * float(spatial_weight)
    feats = np.dstack([lab, xn, yn]).reshape(-1, 5).astype(np.float32)

    k_eff = max(1, min(int(k), gw * gh))
    labels_s = _kmeans_pp(feats, k_eff, seed=0, iters=25).reshape(gh, gw)

    min_px = max(4, int(round(min_comp_frac * gh * gw)))
    labels_s = _split_connected_and_absorb(labels_s, min_px)

    # Recursively force-split oversized regions until compact or max_regions reached
    blocked: set[int] = set()
    for _ in range(max_regions * 2):
        uniq = np.unique(labels_s)
        n_regions = len(uniq)
        if n_regions >= max_regions:
            break
        worst = None
        for r in uniq:
            ri = int(r)
            if ri in blocked:
                continue
            mask = labels_s == ri
            oversized, score = _is_oversized(
                mask, max_area_frac=max_area_frac, max_span=max_span
            )
            if oversized and (worst is None or score > worst[0]):
                worst = (score, ri, mask)
        if worst is None:
            break

        _, target_id, mask = worst
        ys, xs = np.nonzero(mask)
        sub_feats = np.column_stack(
            [
                lab[ys, xs] * 0.45,
                xn[ys, xs] * 1.6,
                yn[ys, xs] * 1.6,
            ]
        ).astype(np.float32)
        sub_lbl = _kmeans_pp(sub_feats, 2, seed=target_id + 1, iters=18)
        new_id = int(labels_s.max()) + 1

        def _try_candidate(slbl: np.ndarray) -> tuple[float, np.ndarray] | None:
            if min(int((slbl == 0).sum()), int((slbl == 1).sum())) < min_px:
                return None
            cand = labels_s.copy()
            cand[ys[slbl == 1], xs[slbl == 1]] = new_id
            cand = _split_connected_and_absorb(cand, max(6, min_px // 2))
            if len(np.unique(cand)) <= n_regions:
                return None
            # Prefer splits that minimize total bounding-box area of resulting parts
            b_cost = 0.0
            for rid in np.unique(cand[ys, xs]):
                rm = cand == int(rid)
                if rm.any():
                    rys, rxs = np.nonzero(rm)
                    b_cost += float(
                        (rxs.max() - rxs.min() + 1) * (rys.max() - rys.min() + 1)
                    )
            return (b_cost, cand)

        best_cand = _try_candidate(sub_lbl)
        if best_cand is None:
            # Try pure spatial 2-means, then X-median and Y-median bisects
            sp_lbl = _kmeans_pp(
                np.column_stack([xn[ys, xs], yn[ys, xs]]).astype(np.float32),
                2,
                seed=target_id + 17,
                iters=15,
            )
            trials = [
                sp_lbl,
                (xs > float(np.median(xs))).astype(np.int32),
                (ys > float(np.median(ys))).astype(np.int32),
            ]
            for tr in trials:
                res = _try_candidate(tr)
                if res is not None and (best_cand is None or res[0] < best_cand[0]):
                    best_cand = res
        if best_cand is None:
            blocked.add(target_id)
            continue
        labels_s = best_cand[1]
        blocked.clear()

    # Deterministic relabeling 0..N-1 in descending pixel area
    uniq, counts = np.unique(labels_s, return_counts=True)
    order = [
        int(u)
        for u, _ in sorted(zip(uniq, counts), key=lambda uc: (-int(uc[1]), int(uc[0])))
    ]
    remap = np.empty(int(uniq.max()) + 1, dtype=np.int32)
    for new_i, old_i in enumerate(order):
        remap[old_i] = new_i
    labels_s = remap[labels_s]

    up = Image.fromarray(labels_s.astype(np.int32)).resize(
        (w, h), Image.Resampling.NEAREST
    )
    return np.asarray(up, dtype=np.int32)


def summarize_regions(
    rgb: np.ndarray,
    clusters: np.ndarray,
    *,
    palette: tuple[tuple[int, int, int], ...] = REGION_PALETTE,
    backdrop: np.ndarray | None = None,
) -> tuple[list[dict], Image.Image]:
    """Build compact region descriptors and an annotated visual overlay image."""
    h, w = rgb.shape[:2]
    base_arr = (backdrop if backdrop is not None else rgb).astype(np.float32)
    overlay = base_arr.copy()
    records: list[dict] = []

    for c in range(int(clusters.max()) + 1):
        mask = clusters == c
        area_px = int(mask.sum())
        if area_px == 0:
            continue
        ys, xs = np.nonzero(mask)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        cx = int(round(float(xs.mean())))
        cy = int(round(float(ys.mean())))
        mean_rgb = np.rint(rgb[mask].mean(axis=0)).astype(int).tolist()
        tint = np.asarray(palette[c % len(palette)], dtype=np.float32)
        overlay[mask] = overlay[mask] * 0.55 + tint * 0.45
        records.append(
            {
                "id": f"region-{c + 1}",
                "name": f"分区 {c + 1}",
                "box": box,
                "center": [cx, cy],
                "area_frac": round(area_px / float(w * h), 4),
                "mean_rgb": mean_rgb,
            }
        )

    vis = Image.fromarray(np.rint(np.clip(overlay, 0, 255)).astype(np.uint8))
    draw = ImageDraw.Draw(vis)
    for idx, rec in enumerate(records):
        col = palette[idx % len(palette)]
        l, t, r, b = rec["box"]
        draw.rectangle((l, t, r - 1, b - 1), outline=col, width=2)
        draw.text(
            (min(max(0, w - 64), l + 4), min(max(0, h - 14), t + 4)),
            rec["id"],
            fill=(255, 255, 255),
        )
    return records, vis
