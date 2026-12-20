"""Unified action-level MoE reverse painting with irregular-cluster ROIs and semantic stages."""

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2 as cv
import flat_inverse
import ink_loop
import loop_review
import numpy as np
from moe_experts import (
    blend_shading_candidates,
    bristle_candidates,
    hard_shapes,
    propose_shape,
    refit_ops,
    shortlist_distinct,
    verify_line_op,
    verify_paint_op,
)
from paint_ops import (
    blurred,
    expert_family,
    op_params,
    over,
    replay,
    scores,
    small,
    verify_project,
)
from PIL import Image, ImageChops
from region_partition import coarse_clusters
from residual_loop import candidates as shading_candidates
from residual_router import choose_next_action, diagnose_residual
from taper_loop import propose_taper, taper_curves


def route_line_mode(src_rgb, ink_alpha):
    gray = src_rgb.astype(np.float32).mean(axis=2)
    h, w = gray.shape
    pad = min(16, h // 8, w // 8) if h >= 48 and w >= 48 else 0
    blur1 = cv.GaussianBlur(gray, (0, 0), 1.5)
    blur3 = cv.GaussianBlur(gray, (0, 0), 3.0)
    hf = np.abs(gray - blur1)
    a = ink_alpha.astype(np.float32)
    if pad > 0:
        sl = (slice(pad, h - pad), slice(pad, w - pad))
        gray, blur3, hf, a = gray[sl], blur3[sl], hf[sl], a[sl]
    dark_drop = blur3 - gray
    mask = a > 0.25
    dil = cv.dilate((a > 0.15).astype("uint8"), np.ones((5, 5), "uint8")) > 0
    interior = ~dil
    ink_frac = float(mask.mean())
    mean_drop = float(dark_drop[mask].mean()) if mask.any() else 0.0
    pos_dark = float((dark_drop[mask] > 12.0).mean()) if mask.any() else 0.0
    int_hf = float(hf[interior].mean()) if interior.any() else 0.0
    ln_hf = float(hf[mask].mean()) if mask.any() else 0.0
    hf_rat = ln_hf / max(0.5, int_hf)
    use_line = (
        (ink_frac >= 0.01)
        and (pos_dark >= 0.45)
        and (mean_drop >= 13.0)
        and (hf_rat >= 4.5)
    )
    return {
        "use_line": use_line,
        "ink_frac": round(ink_frac, 4),
        "mean_drop": round(mean_drop, 2),
        "pos_dark": round(pos_dark, 4),
        "int_hf": round(int_hf, 2),
        "hf_rat": round(hf_rat, 2),
    }


def cached_extract(source, src_img, *, cache_dir=Path(".cache/lines")):
    """Extract ink map with content-hash caching so repeat runs skip PyTorch inference."""
    cache_dir = Path(cache_dir)
    digest = hashlib.sha256(np.asarray(src_img).tobytes()).hexdigest()[:16]
    cache_path = cache_dir / f"{digest}_{src_img.width}x{src_img.height}.png"
    if cache_path.is_file():
        with Image.open(cache_path) as cached:
            return cached.convert("L")
    from line_model import extract

    line = extract(source, False).resize(src_img.size)
    cache_dir.mkdir(parents=True, exist_ok=True)
    line.save(cache_path)
    return line


def clean_line_valleys(src_rgb, raw_line):
    """Attenuate false step-edge highlights/shadows while keeping bilateral dark ink ridges."""
    gray = (
        0.299 * src_rgb[:, :, 0] + 0.587 * src_rgb[:, :, 1] + 0.114 * src_rgb[:, :, 2]
    ).astype(np.float32)
    h, w = gray.shape
    drop = cv.GaussianBlur(gray, (0, 0), 2.0) - gray
    pad = 2
    padded = cv.copyMakeBorder(gray, pad, pad, pad, pad, cv.BORDER_REPLICATE)
    best_v = np.full((h, w), -999.0, dtype=np.float32)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        for dist in (1, 2):
            ox, oy = dx * dist, dy * dist
            p_pos = padded[pad + oy : pad + oy + h, pad + ox : pad + ox + w]
            p_neg = padded[pad - oy : pad - oy + h, pad - ox : pad - ox + w]
            best_v = np.maximum(best_v, np.minimum(p_pos, p_neg) - gray)
    v_tol = cv.dilate(best_v, np.ones((3, 3), np.uint8))
    d_tol = cv.dilate(drop, np.ones((3, 3), np.uint8))
    keep = np.clip((v_tol - 3.0) / 10.0, 0.0, 1.0) * np.clip(
        (d_tol - 4.0) / 10.0, 0.0, 1.0
    )
    ink = 1.0 - np.asarray(raw_line, dtype=np.float32) / 255.0
    clean_l = np.rint((1.0 - ink * keep) * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(clean_l)


def build_wash_base(src_rgb, flat_dir):
    """Build a seam-free low-frequency cubic-gradient base for lineless artworks."""
    h, w = src_rgb.shape[:2]
    gx = max(4, min(6, round(6 * w / max(w, h))))
    gy = max(4, min(6, round(6 * h / max(w, h))))
    grid = cv.resize(src_rgb, (gx, gy), interpolation=cv.INTER_AREA)
    wash = np.rint(
        np.clip(cv.resize(grid, (w, h), interpolation=cv.INTER_CUBIC), 0, 255)
    ).astype(np.uint8)
    flat_dir.mkdir(parents=True, exist_ok=True)
    (flat_dir / "layers").mkdir(exist_ok=True)
    Image.fromarray(wash).save(flat_dir / "flat.png")
    Image.new("RGBA", (w, h), (0, 0, 0, 0)).save(flat_dir / "layers/2.png")
    Image.fromarray(np.zeros((h, w), dtype=np.uint16)).save(flat_dir / "regions.png")
    (flat_dir / "wash_grid.json").write_text(
        json.dumps({"grid_size": [gx, gy], "rgb": grid.tolist()}, indent=2),
        encoding="utf8",
    )
    rep = {"base_mode": "soft_wash", "regions": 1, "colors": gx * gy, "size": [w, h]}
    (flat_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf8")
    return rep


def select_focus_rois(
    target,
    view,
    *,
    ids=None,
    max_rois=6,
    clusters=None,
    min_p95=14.0,
):
    """Select hotspot ROIs across high-error spatial clusters plus micro-detail peaks."""
    h, w = target.shape[:2]
    if clusters is None:
        clusters = coarse_clusters(target, ids, k=max(2, max_rois))

    err_map = np.abs(
        target.astype(np.float32) - np.asarray(view, dtype=np.float32)
    ).mean(axis=2)
    gray_t = target.astype(np.float32).mean(axis=2)
    gy, gx = np.gradient(blurred(gray_t, 1.0))
    grad_full = np.hypot(gx, gy)
    g90 = max(1.0, float(np.percentile(grad_full, 90)))
    sal = 1.0 + 1.1 * np.clip(grad_full / g90, 0.0, 2.5)
    weighted_err = err_map * sal
    score = blurred(weighted_err, 4.0)

    pad = min(8, h // 12, w // 12)
    valid = np.zeros((h, w), dtype=bool)
    valid[pad : h - pad, pad : w - pad] = True
    roi_side = min(min(h, w), max(64, min(144, round(min(h, w) * 0.18))))
    half = roi_side // 2
    min_cluster_px = max(32, int(0.015 * h * w))

    n_micro = 2 if max_rois >= 5 else 0
    n_cluster = max(1, max_rois - n_micro)

    cands = []
    for c in range(int(clusters.max()) + 1):
        mask = valid & (clusters == c)
        if int(mask.sum()) < min_cluster_px:
            continue
        p95 = float(np.percentile(err_map[mask], 95))
        masked_score = np.where(mask, score, -1.0)
        cy, cx = map(int, np.unravel_index(masked_score.argmax(), masked_score.shape))
        peak_val = float(masked_score[cy, cx])
        if peak_val > 0.0:
            cands.append((peak_val * (p95**0.5), p95, cx, cy, c))

    high = [item for item in cands if item[1] >= min_p95]
    pool = high if high else cands
    pool.sort(reverse=True)

    min_dist2 = (0.65 * roi_side) ** 2
    accepted_centers = []
    rois = []
    for weight_c, _p95, cx, cy, _c in pool:
        if len(rois) >= n_cluster:
            break
        if any(
            (cx - ax) ** 2 + (cy - ay) ** 2 < min_dist2 for ax, ay in accepted_centers
        ):
            continue
        l = max(0, min(w - roi_side, cx - half))
        t = max(0, min(h - roi_side, cy - half))
        r = min(w, l + roi_side)
        b = min(h, t + roi_side)
        rois.append((l, t, r, b, float(weight_c)))
        accepted_centers.append((cx, cy))

    if n_micro > 0 and len(rois) < max_rois:
        micro_score = blurred(weighted_err, 2.5)
        micro_side = min(min(h, w), max(56, min(96, round(min(h, w) * 0.12))))
        m_half = micro_side // 2
        excl_r2 = (0.50 * roi_side) ** 2
        yy, xx = np.ogrid[:h, :w]
        avail = valid.copy()
        for ax, ay in accepted_centers:
            avail &= ((xx - ax) ** 2 + (yy - ay) ** 2) >= excl_r2
        median_cluster_mass = (
            float(np.median([item[4] for item in rois])) if rois else 0.0
        )

        for _ in range(max_rois * 2):
            if len(rois) >= max_rois:
                break
            cand_map = np.where(avail, micro_score, -1.0)
            cy, cx = map(int, np.unravel_index(cand_map.argmax(), cand_map.shape))
            peak_micro = float(cand_map[cy, cx])
            if peak_micro <= 0.0:
                break
            avail &= ((xx - cx) ** 2 + (yy - cy) ** 2) >= excl_r2
            ml = max(0, min(w - micro_side, cx - m_half))
            mt = max(0, min(h - micro_side, cy - m_half))
            mr = min(w, ml + micro_side)
            mb = min(h, mt + micro_side)
            p95_loc = float(np.percentile(err_map[mt:mb, ml:mr], 95))
            if p95_loc < min_p95 * 0.75 and len(rois) >= 1:
                continue
            mass = max(
                peak_micro * (p95_loc**0.5),
                median_cluster_mass * 0.9 if median_cluster_mass > 0.0 else peak_micro,
            )
            rois.append((ml, mt, mr, mb, float(mass)))
            accepted_centers.append((cx, cy))

    return rois[:max_rois]


def _semantic_schedule(depth, side, focus_budget):
    if depth == 6:
        specs = [
            ("normal", max(10, round(0.42 * side)), max(8, round(0.28 * side)), 0.22),
            ("multiply", max(8, round(0.22 * side)), max(6, round(0.14 * side)), 0.12),
            ("screen", max(8, round(0.20 * side)), max(6, round(0.12 * side)), 0.12),
            ("normal", max(6, round(0.14 * side)), max(5, round(0.08 * side)), 0.26),
            ("multiply", max(5, round(0.07 * side)), max(4, round(0.04 * side)), 0.14),
            ("screen", max(4, round(0.06 * side)), max(3, round(0.035 * side)), 0.14),
        ]
        if focus_budget == 0:
            specs.append(
                (
                    "normal",
                    max(4, round(0.045 * side)),
                    max(3, round(0.025 * side)),
                    0.16,
                )
            )
            tot = sum(s[3] for s in specs)
            specs = [(b, rh, rl, f / tot) for b, rh, rl, f in specs]
        return specs

    radii = np.geomspace(max(12, 0.45 * side), max(5, 0.022 * side), depth)
    cycle = ("normal", "multiply", "screen", "normal")
    frac = 1.0 / depth
    return [(cycle[i % 4], round(rad), round(rad), frac) for i, rad in enumerate(radii)]


def _run_focus_stage(
    under_start,
    cur_line,
    ids,
    target,
    view,
    rois,
    *,
    radii,
    blend,
    budget,
    floor,
    has_regions,
    use_line,
    taper_scale,
    allow_bristle=True,
):
    r_hi, r_lo = radii if isinstance(radii, tuple) else (radii, radii)
    layer = Image.new("RGBA", under_start.size)
    under_now = under_start.copy()
    ops = []
    total_mass = sum(max(1.0, m) for *_, m in rois)
    allocs = []
    rem = budget
    for idx, (*box, mass) in enumerate(rois):
        if idx == len(rois) - 1:
            n_roi = rem
        else:
            n_roi = max(1, min(rem, round(budget * max(1.0, mass) / total_mass)))
        allocs.append((*box, n_roi))
        rem -= n_roi

    for rl, rt, rr, rb, n_roi in allocs:
        if n_roi <= 0 or rr <= rl or rb <= rt:
            continue
        goal_roi = target[rt:rb, rl:rr].astype("f")
        labels_roi = ids[rt:rb, rl:rr]
        roi_gray = goal_roi.mean(2)
        gy_r, gx_r = np.gradient(blurred(roi_gray, 1.0))
        grad_r = np.hypot(gx_r, gy_r)

        cur_rad = r_hi
        switched = r_hi == r_lo
        avoid = []

        def _build_roi_pools():
            s_pool = list(
                hard_shapes(
                    target.astype("f") - np.asarray(view),
                    1.0,
                    0,
                    blend=blend,
                    roi=(rl, rt, rr, rb),
                )
            )
            t_pool = []
            if blend == "normal":
                raw_t = list(
                    taper_curves(
                        (target.astype("f") - np.asarray(view))[rt:rb, rl:rr],
                        max(1.0, taper_scale * 0.5),
                        0,
                    )
                )[:12]
                for op in raw_t:
                    t_pool.append(
                        {
                            **op,
                            "points": [
                                [round(px + rl, 2), round(py + rt, 2)]
                                for px, py in op["points"]
                            ],
                        }
                    )
            return s_pool, set(), t_pool, set()

        def _switch_to_fine():
            nonlocal \
                cur_rad, \
                switched, \
                consec_empty, \
                shape_pool, \
                used_shapes, \
                taper_pool, \
                used_tapers
            cur_rad = r_lo
            switched = True
            avoid.clear()
            consec_empty = 0
            shape_pool, used_shapes, taper_pool, used_tapers = _build_roi_pools()

        shape_pool, used_shapes, taper_pool, used_tapers = _build_roi_pools()
        consec_empty = 0
        roi_count = 0

        for step in range(n_roi * 2):
            if roi_count >= n_roi:
                break
            if not switched and roi_count >= max(1, n_roi // 2):
                _switch_to_fine()

            view_roi = np.asarray(view.crop((rl, rt, rr, rb)), dtype="f")
            cur_a_roi = (
                np.asarray(cur_line.crop((rl, rt, rr, rb)).getchannel("A"), dtype="f")
                / 255.0
            )
            trans_roi = 1.0 - cur_a_roi
            verified = []
            round_peaks = set()

            s_props = sorted(
                blend_shading_candidates(
                    view_roi,
                    goal_roi,
                    trans_roi,
                    labels_roi,
                    cur_rad,
                    1,
                    avoid,
                    blend=blend,
                    roi_offset=(rl, rt),
                ),
                key=lambda q: -q[0],
            )
            s_short, s_seen = shortlist_distinct(s_props, 2)
            round_peaks |= s_seen
            for _, op, _ in s_short:
                res = verify_paint_op(
                    op,
                    under_start,
                    layer,
                    cur_line,
                    ids,
                    view,
                    target,
                    floor,
                    blend=blend,
                )
                if res:
                    verified.append(("paint", res))

            if allow_bristle and blend == "normal":
                b_props = sorted(
                    bristle_candidates(
                        view_roi,
                        goal_roi,
                        trans_roi,
                        labels_roi,
                        gx_r,
                        gy_r,
                        grad_r,
                        cur_rad,
                        1,
                        avoid,
                        step,
                        has_regions,
                        roi_offset=(rl, rt),
                    ),
                    key=lambda q: -q[0],
                )
                b_short, b_seen = shortlist_distinct(b_props, 2)
                round_peaks |= b_seen
                for _, op, _ in b_short:
                    kwargs = (
                        {"max_worsened": 0.28, "max_harm": 0.35}
                        if op.get("rough", 0.0) > 0.0
                        else {}
                    )
                    res = verify_paint_op(
                        op,
                        under_start,
                        layer,
                        cur_line,
                        ids,
                        view,
                        target,
                        floor,
                        blend=blend,
                        **kwargs,
                    )
                    if res:
                        verified.append(("paint", res))

            if shape_pool:
                tested_s = 0
                for idx, op in enumerate(shape_pool):
                    if idx in used_shapes:
                        continue
                    res = propose_shape(
                        op,
                        under_start,
                        layer,
                        cur_line,
                        view,
                        target,
                        floor,
                        blend=blend,
                    )
                    tested_s += 1
                    if res:
                        verified.append(("shape", (*res, idx)))
                    if tested_s >= 4:
                        break

            if taper_pool and cur_rad <= 12:
                tested_t = 0
                for idx, op in enumerate(taper_pool):
                    if idx in used_tapers:
                        continue
                    res = propose_taper(
                        op,
                        under_start,
                        layer,
                        cur_line,
                        view,
                        target,
                        max_worsened=0.18,
                        max_harm=0.22,
                    )
                    if res and res[0] > floor:
                        gain, winner, box, trial, actual = res
                        under_crop = over(under_start.crop(box), trial, blend)
                        verified.append(
                            (
                                "taper",
                                (gain, winner, box, trial, under_crop, actual, idx),
                            )
                        )
                    tested_t += 1
                    if tested_t >= 4:
                        break

            if use_line and blend == "normal" and cur_line.getbbox() is not None:
                under_roi = np.asarray(under_now.crop((rl, rt, rr, rb)), dtype="f")
                cur_lrgb_roi = np.asarray(
                    cur_line.crop((rl, rt, rr, rb)).convert("RGB"), dtype="f"
                )
                i_raw = [
                    (g, {**op, "x": op["x"] + rl, "y": op["y"] + rt}, pk)
                    for g, op, pk in ink_loop._local_candidates(
                        under_roi,
                        cur_lrgb_roi,
                        cur_a_roi,
                        view_roi,
                        goal_roi,
                        labels_roi,
                        cur_rad,
                        1,
                        avoid,
                    )
                ]
                i_short, i_seen = shortlist_distinct(
                    sorted(i_raw, key=lambda q: -q[0]), 2
                )
                round_peaks |= i_seen
                for _, op, _ in i_short:
                    max_h = 0.45 if op["kind"] == "line_tint" else 0.30
                    res = verify_line_op(
                        under_now, cur_line, ids, op, target, floor, max_h
                    )
                    if res:
                        verified.append(("line", res))

            if not verified:
                if not switched:
                    _switch_to_fine()
                    continue
                avoid.extend(round_peaks)
                consec_empty += 1
                if consec_empty >= 2 or len(avoid) >= 6:
                    break
                continue

            consec_empty = 0
            best_score = -1.0
            best_entry = None
            for tag, payload in verified:
                gain = payload[0]
                op = payload[1]
                score = gain / (op_params(op) ** 0.5)
                if score > best_score:
                    best_score = score
                    best_entry = (tag, payload)

            tag, payload = best_entry
            if tag == "line":
                gain, op, box, new_line_crop, new_actual = payload
                cur_line.paste(new_line_crop, box)
                view.paste(new_actual, box)
            else:
                if tag in ("shape", "taper"):
                    gain, op, box, trial, under_crop, actual, idx = payload
                    if tag == "shape":
                        used_shapes.add(idx)
                    else:
                        used_tapers.add(idx)
                else:
                    gain, op, box, trial, under_crop, actual = payload
                op = {**op, "focus": True}
                if blend != "normal":
                    op["blend"] = blend
                layer.paste(trial, box)
                under_now.paste(under_crop, box)
                view.paste(actual, box)

            avoid.clear()
            ops.append(op)
            roi_count += 1

    return layer, cur_line, view, ops


def _run_line_fade_sweep(
    under_now, cur_line, ids, target, view, *, radius, floor, max_ops=8
):
    """Run a dedicated line_fade cleanup pass so 2px false outlines are not drowned by large paint ops."""
    if cur_line.getbbox() is None:
        return []
    width, height = under_now.size
    side = min(width, height)
    stride = max(1, round(side / 210))
    size = (width // stride, height // stride)
    frame = (0, 0, size[0] * stride, size[1] * stride)
    goal_s = small(Image.fromarray(target).crop(frame), size)
    labels = ids[stride // 2 : frame[3] : stride, stride // 2 : frame[2] : stride]
    avoid = []
    fades = []
    for _ in range(max_ops * 2):
        if len(fades) >= max_ops:
            break
        view_s = small(view.crop(frame), size)
        cur_a = small(cur_line.getchannel("A").crop(frame), size) / 255.0
        cur_lrgb = small(cur_line.convert("RGB").crop(frame), size)
        under_s = small(under_now.crop(frame), size)
        props = sorted(
            (
                q
                for q in ink_loop._local_candidates(
                    under_s,
                    cur_lrgb,
                    cur_a,
                    view_s,
                    goal_s,
                    labels,
                    radius,
                    stride,
                    avoid,
                )
                if q[1]["kind"] == "line_fade"
            ),
            key=lambda q: -q[0],
        )
        short, seen = shortlist_distinct(props, 3)
        accepted = None
        for _, op, _ in short:
            res = verify_line_op(under_now, cur_line, ids, op, target, floor, 0.35)
            if res is not None:
                accepted = res
                break
        if accepted is None:
            avoid.extend(seen)
            if len(avoid) >= 6:
                break
            continue
        _gain, op, box, new_line_crop, new_actual = accepted
        cur_line.paste(new_line_crop, box)
        view.paste(new_actual, box)
        fades.append(op)
        avoid.clear()
    return fades


def _update_small_tile(arr_s, pil_im, box, stride, size):
    """Update stride-aligned INTER_AREA slice of arr_s from pil_im within box."""
    bl = max(0, int(box[0]))
    bt = max(0, int(box[1]))
    br = min(size[0] * stride, int(box[2]))
    bb = min(size[1] * stride, int(box[3]))
    if br <= bl or bb <= bt:
        return
    sl = bl // stride
    st = bt // stride
    sr = min(size[0], (br + stride - 1) // stride)
    sb = min(size[1], (bb + stride - 1) // stride)
    if sr <= sl or sb <= st:
        return
    crop = pil_im.crop((sl * stride, st * stride, sr * stride, sb * stride))
    arr_s[st:sb, sl:sr] = cv.resize(
        np.asarray(crop), (sr - sl, sb - st), interpolation=cv.INTER_AREA
    ).astype("f")


def _update_small_line_tiles(cur_a, cur_lrgb, cur_line, box, stride, size):
    """Update downsampled line alpha and RGB slices within box."""
    bl = max(0, int(box[0]))
    bt = max(0, int(box[1]))
    br = min(size[0] * stride, int(box[2]))
    bb = min(size[1] * stride, int(box[3]))
    if br <= bl or bb <= bt:
        return
    sl = bl // stride
    st = bt // stride
    sr = min(size[0], (br + stride - 1) // stride)
    sb = min(size[1], (bb + stride - 1) // stride)
    if sr <= sl or sb <= st:
        return
    crop = np.asarray(
        cur_line.crop((sl * stride, st * stride, sr * stride, sb * stride))
    )
    cur_lrgb[st:sb, sl:sr] = cv.resize(
        crop[:, :, :3], (sr - sl, sb - st), interpolation=cv.INTER_AREA
    ).astype("f")
    cur_a[st:sb, sl:sr] = (
        cv.resize(
            crop[:, :, 3], (sr - sl, sb - st), interpolation=cv.INTER_AREA
        ).astype("f")
        / 255.0
    )


def _run_global_stage(
    under_start,
    cur_line,
    ids,
    target,
    view,
    goal_s,
    labels,
    gx_t,
    gy_t,
    grad_mag,
    stride,
    size,
    frame,
    *,
    stage_idx,
    blend,
    r_hi,
    r_lo,
    stage_cap,
    stage_rounds,
    floor,
    has_regions,
    use_line,
    global_done,
    mark_review=False,
    active_experts=None,
    target_f=None,
):
    side = min(under_start.size)
    if target_f is None:
        target_f = target.astype("f")
    active = (
        {"shading", "bristle", "shape", "taper", "line"}
        if active_experts is None
        else set(active_experts)
    )
    layer = Image.new("RGBA", under_start.size)
    under_now = under_start.copy()
    under_arr = np.asarray(under_now, dtype="f").copy()
    view_arr = np.asarray(view, dtype="f").copy()
    ops = []
    avoid = []
    trace_log = []
    stop = "round_limit"

    cur_radius = r_hi
    switched = r_hi == r_lo
    detail_scale = max(1.0, cur_radius * 0.08)
    taper_scale = max(1.0, cur_radius * 0.05)

    shape_refreshes = 0
    shape_steps = 0
    shape_pool = (
        list(
            hard_shapes(
                target_f - view_arr,
                detail_scale,
                stage_idx,
                blend=blend,
            )
        )
        if ("shape" in active and (r_lo < 0.35 * side or stage_idx > 0))
        else []
    )
    used_shapes = set()

    taper_refreshes = 0
    taper_steps = 0
    taper_pool = (
        list(taper_curves(target_f - view_arr, taper_scale, stage_idx))[:24]
        if (
            "taper" in active
            and blend == "normal"
            and cur_radius <= max(20, 0.16 * side)
        )
        else []
    )
    used_tapers = set()

    # Maintain cached downsampled views and only update dirty boxes on accepted ops.
    view_s = small(view.crop(frame), size)
    under_s = small(under_now.crop(frame), size)
    cur_a = np.empty((size[1], size[0]), dtype="f")
    cur_lrgb = np.empty((size[1], size[0], 3), dtype="f")
    _update_small_line_tiles(cur_a, cur_lrgb, cur_line, frame, stride, size)
    trans = 1.0 - cur_a
    global_cooldown = 0

    consec_empty = 0
    for step in range(stage_rounds):
        if len(ops) >= stage_cap:
            stop = "stage_cap"
            break

        if not switched and len(ops) >= max(2, stage_cap // 2):
            cur_radius = r_lo
            switched = True
            detail_scale = max(1.0, cur_radius * 0.08)
            taper_scale = max(1.0, cur_radius * 0.05)
            avoid.clear()
            consec_empty = 0
            if "shape" in active:
                shape_pool = list(
                    hard_shapes(
                        target_f - view_arr,
                        detail_scale,
                        stage_idx + shape_refreshes + 1,
                        blend=blend,
                    )
                )
                used_shapes = set()
            if (
                "taper" in active
                and blend == "normal"
                and cur_radius <= max(20, 0.16 * side)
            ):
                taper_pool = list(
                    taper_curves(
                        target_f - view_arr,
                        taper_scale,
                        stage_idx + taper_refreshes + 1,
                    )
                )[:24]
                used_tapers = set()

        if (
            "shape" in active
            and shape_pool
            and shape_refreshes < 3
            and (shape_steps >= 6 or len(shape_pool) - len(used_shapes) < 4)
        ):
            shape_pool = list(
                hard_shapes(
                    target_f - view_arr,
                    detail_scale,
                    stage_idx + shape_refreshes + 1,
                    blend=blend,
                )
            )
            used_shapes = set()
            shape_steps = 0
            shape_refreshes += 1

        if (
            "taper" in active
            and blend == "normal"
            and cur_radius <= max(20, 0.16 * side)
            and taper_refreshes < 3
            and (
                (
                    taper_pool
                    and (taper_steps >= 6 or len(taper_pool) - len(used_tapers) < 4)
                )
                or not taper_pool
            )
        ):
            taper_pool = list(
                taper_curves(
                    target_f - view_arr,
                    taper_scale,
                    stage_idx + taper_refreshes + 1,
                )
            )[:24]
            used_tapers = set()
            taper_steps = 0
            taper_refreshes += 1

        verified = []
        round_peaks = set()

        if "shading" in active:
            if blend == "normal":
                s_props = sorted(
                    shading_candidates(
                        view_s, goal_s, trans, labels, cur_radius, stride, avoid
                    ),
                    key=lambda q: -q[0],
                )
            else:
                s_props = sorted(
                    blend_shading_candidates(
                        view_s,
                        goal_s,
                        trans,
                        labels,
                        cur_radius,
                        stride,
                        avoid,
                        blend=blend,
                    ),
                    key=lambda q: -q[0],
                )
            s_short, s_seen = shortlist_distinct(s_props, 2)
            round_peaks |= s_seen
            for _, op, _ in s_short:
                res = verify_paint_op(
                    op,
                    under_start,
                    layer,
                    cur_line,
                    ids,
                    view,
                    target,
                    floor,
                    blend=blend,
                )
                if res:
                    verified.append(("paint", res))

        if "bristle" in active and blend == "normal":
            b_props = sorted(
                bristle_candidates(
                    view_s,
                    goal_s,
                    trans,
                    labels,
                    gx_t,
                    gy_t,
                    grad_mag,
                    cur_radius,
                    stride,
                    avoid,
                    step,
                    has_regions,
                ),
                key=lambda q: -q[0],
            )
            b_short, b_seen = shortlist_distinct(b_props, 3)
            round_peaks |= b_seen
            for _, op, _ in b_short:
                kwargs = (
                    {"max_worsened": 0.28, "max_harm": 0.35}
                    if op.get("rough", 0.0) > 0.0
                    else {}
                )
                res = verify_paint_op(
                    op,
                    under_start,
                    layer,
                    cur_line,
                    ids,
                    view,
                    target,
                    floor,
                    blend=blend,
                    **kwargs,
                )
                if res:
                    verified.append(("paint", res))

        if "shape" in active and shape_pool:
            tested_s = 0
            for idx, op in enumerate(shape_pool):
                if idx in used_shapes:
                    continue
                res = propose_shape(
                    op, under_start, layer, cur_line, view, target, floor, blend=blend
                )
                tested_s += 1
                if res:
                    verified.append(("shape", (*res, idx)))
                if tested_s >= 4:
                    break

        if "taper" in active and taper_pool:
            tested_t = 0
            for idx, op in enumerate(taper_pool):
                if idx in used_tapers:
                    continue
                res = propose_taper(
                    op,
                    under_start,
                    layer,
                    cur_line,
                    view,
                    target,
                    max_worsened=0.18,
                    max_harm=0.22,
                )
                if res and res[0] > floor:
                    gain, winner, box, trial, actual = res
                    under_crop = over(under_start.crop(box), trial, blend)
                    verified.append(
                        ("taper", (gain, winner, box, trial, under_crop, actual, idx))
                    )
                tested_t += 1
                if tested_t >= 6:
                    break

        if (
            "line" in active
            and use_line
            and blend == "normal"
            and cur_line.getbbox() is not None
            and not mark_review
        ):
            if stage_idx == 0 and not global_done:
                if global_cooldown > 0:
                    global_cooldown -= 1
                else:
                    g_props = sorted(
                        ink_loop._global_candidates(under_arr, cur_line, target_f),
                        key=lambda q: -q[0],
                    )
                    accepted_glob = False
                    for _, op in g_props[:2]:
                        max_h = 0.50 if op["kind"] == "line_tint" else 0.25
                        res = verify_line_op(
                            under_now, cur_line, ids, op, target, floor, max_h
                        )
                        if res:
                            verified.append(("line", res))
                            accepted_glob = True
                    if not accepted_glob:
                        global_cooldown = 8
            i_props = sorted(
                ink_loop._local_candidates(
                    under_s,
                    cur_lrgb,
                    cur_a,
                    view_s,
                    goal_s,
                    labels,
                    cur_radius,
                    stride,
                    avoid,
                ),
                key=lambda q: -q[0],
            )
            i_short, i_seen = shortlist_distinct(i_props, 2)
            round_peaks |= i_seen
            for _, op, _ in i_short:
                max_h = 0.45 if op["kind"] == "line_tint" else 0.30
                res = verify_line_op(under_now, cur_line, ids, op, target, floor, max_h)
                if res:
                    verified.append(("line", res))

        if not verified:
            if not switched:
                cur_radius = r_lo
                switched = True
                detail_scale = max(1.0, cur_radius * 0.08)
                taper_scale = max(1.0, cur_radius * 0.05)
                avoid.clear()
                consec_empty = 0
                if "shape" in active:
                    shape_pool = list(
                        hard_shapes(
                            target_f - view_arr,
                            detail_scale,
                            stage_idx + shape_refreshes + 1,
                            blend=blend,
                        )
                    )
                    used_shapes = set()
                continue
            avoid.extend(round_peaks)
            consec_empty += 1
            trace_log.append({"gain": 0})
            if consec_empty >= 3 or len(avoid) >= 8:
                stop = "stalled"
                break
            continue

        consec_empty = 0
        best_score = -1.0
        best_entry = None
        for tag, payload in verified:
            gain = payload[0]
            op = payload[1]
            score = gain / (op_params(op) ** 0.5)
            if score > best_score:
                best_score = score
                best_entry = (tag, payload)

        tag, payload = best_entry
        if tag == "line":
            gain, op, box, new_line_crop, new_actual = payload
            cur_line.paste(new_line_crop, box)
            view.paste(new_actual, box)
            l, t, r, b = box
            view_arr[t:b, l:r] = np.asarray(new_actual, dtype="f")
            _update_small_tile(view_s, view, box, stride, size)
            _update_small_line_tiles(cur_a, cur_lrgb, cur_line, box, stride, size)
            trans = 1.0 - cur_a
            if op.get("shape") == "global":
                global_done = True
        else:
            if tag in ("shape", "taper"):
                gain, op, box, trial, under_crop, actual, idx = payload
                if tag == "shape":
                    used_shapes.add(idx)
                else:
                    used_tapers.add(idx)
            else:
                gain, op, box, trial, under_crop, actual = payload
            if mark_review:
                op = {**op, "review": True}
            layer.paste(trial, box)
            under_now.paste(under_crop, box)
            view.paste(actual, box)
            l, t, r, b = box
            under_arr[t:b, l:r] = np.asarray(under_crop, dtype="f")
            view_arr[t:b, l:r] = np.asarray(actual, dtype="f")
            _update_small_tile(under_s, under_now, box, stride, size)
            _update_small_tile(view_s, view, box, stride, size)

        avoid.clear()
        ops.append(op)
        shape_steps += 1
        taper_steps += 1
        trace_log.append(
            {"expert": expert_family(op), "params": op_params(op), "gain": gain}
        )

    return layer, cur_line, view, ops, trace_log, stop, global_done


def _fit_dynamic_router(
    base,
    line,
    ids,
    target,
    target_f,
    goal_s,
    labels,
    gx_t,
    gy_t,
    grad_mag,
    stride,
    size,
    frame,
    *,
    initial,
    floor,
    side,
    use_line,
    budget,
    focus_budget,
    allow_bristle=True,
):
    """Run closed-loop residual diagnosis controller dispatching dynamic bursts."""
    under_start = base.copy()
    cur_line = line.copy()
    view = over(under_start, cur_line)
    has_regions = int(ids.max()) > 0

    total_budget = budget + focus_budget
    global_rem = int(budget)
    focus_rem = int(focus_budget)
    ops_done = 0
    levels = []
    log = []
    decision_log = []
    focus_rois_all = []
    global_done = False
    focus_done = False
    fade_done = False
    router_state = {
        "ops_done": 0,
        "total_budget": max(1, total_budget),
        "total_remaining": total_budget,
        "focus_remaining": focus_rem,
        "focus_done": False,
        "stalls": {},
        "recent": [],
    }

    for step_idx in range(40):
        if global_rem + focus_rem <= 0:
            break
        view_s = small(view.crop(frame), size)
        cur_a = small(cur_line.getchannel("A").crop(frame), size) / 255.0
        diag = diagnose_residual(goal_s, view_s, cur_a, grad_mag, use_line=use_line)

        router_state["ops_done"] = ops_done
        router_state["total_remaining"] = global_rem + focus_rem
        router_state["focus_remaining"] = focus_rem
        router_state["focus_done"] = focus_done

        plan = choose_next_action(
            diag,
            router_state,
            side=side,
            use_line=use_line,
            allow_focus=(focus_rem > 0),
            allow_bristle=allow_bristle,
        )
        act = plan["action"]
        if router_state["stalls"].get(act, 0) >= 2:
            break

        if act.startswith("focus_"):
            burst_cap = min(plan["burst_cap"], focus_rem)
            if burst_cap <= 0:
                router_state["stalls"][act] = 2
                continue
            rois = select_focus_rois(
                target,
                view,
                ids=ids,
                max_rois=8 if focus_budget >= 80 else 6,
            )
            if not rois:
                router_state["stalls"][act] = 2
                continue
            focus_rois_all.extend(rois)
            t_sc = 2.0 if plan["blend"] == "normal" else 1.5
            layer, cur_line, view, f_ops = _run_focus_stage(
                under_start,
                cur_line,
                ids,
                target,
                view,
                rois,
                radii=(plan["r_hi"], plan["r_lo"]),
                blend=plan["blend"],
                budget=burst_cap,
                floor=floor * 0.25,
                has_regions=has_regions,
                use_line=use_line and ("line" in plan["active_experts"]),
                taper_scale=t_sc,
                allow_bristle=allow_bristle,
            )
            if f_ops:
                under_start = over(under_start, layer, plan["blend"])
                levels.append(f_ops)
                focus_rem -= len(f_ops)
                ops_done += len(f_ops)
                focus_done = True
            if len(f_ops) == 0 or len(f_ops) < max(2, burst_cap // 6):
                router_state["stalls"][act] = router_state["stalls"].get(act, 0) + 1
            else:
                router_state["stalls"][act] = 0
            log.append(
                {
                    "radius": plan["r_lo"],
                    "radius_hi": plan["r_hi"],
                    "blend": plan["blend"],
                    "focus": True,
                    "rounds": len(f_ops),
                    "accepted": len(f_ops),
                    "stop": "focus" if f_ops else "stalled",
                    "experts": dict(Counter(expert_family(op) for op in f_ops)),
                    "scores": scores(target, view),
                }
            )
            decision_log.append(
                {
                    "step": step_idx,
                    "diag": diag,
                    "action": act,
                    "blend": plan["blend"],
                    "r_hi": plan["r_hi"],
                    "r_lo": plan["r_lo"],
                    "active_experts": plan["active_experts"],
                    "accepted": len(f_ops),
                    "reason": plan["reason"],
                }
            )
        else:
            burst_cap = min(plan["burst_cap"], global_rem)
            if burst_cap <= 0:
                for g_act in ("global_normal", "global_multiply", "global_screen"):
                    router_state["stalls"][g_act] = 2
                continue
            layer, cur_line, view, g_ops, trace_log, stop, global_done = (
                _run_global_stage(
                    under_start,
                    cur_line,
                    ids,
                    target,
                    view,
                    goal_s,
                    labels,
                    gx_t,
                    gy_t,
                    grad_mag,
                    stride,
                    size,
                    frame,
                    stage_idx=len(levels),
                    blend=plan["blend"],
                    r_hi=plan["r_hi"],
                    r_lo=plan["r_lo"],
                    stage_cap=burst_cap,
                    stage_rounds=max(10, burst_cap + 6),
                    floor=floor,
                    has_regions=has_regions,
                    use_line=use_line,
                    global_done=global_done,
                    active_experts=plan["active_experts"],
                    target_f=target_f,
                )
            )
            if g_ops:
                under_start = over(under_start, layer, plan["blend"])
                if (
                    use_line
                    and plan["blend"] == "normal"
                    and not fade_done
                    and step_idx >= 2
                    and global_rem > len(g_ops) + 4
                ):
                    fade_ops = _run_line_fade_sweep(
                        under_start,
                        cur_line,
                        ids,
                        target,
                        view,
                        radius=max(6, plan["r_lo"]),
                        floor=floor,
                        max_ops=min(6, global_rem - len(g_ops)),
                    )
                    g_ops.extend(fade_ops)
                    fade_done = True
                levels.append(g_ops)
                global_rem -= len(g_ops)
                ops_done += len(g_ops)
            if len(g_ops) == 0 or (stop == "stalled" and len(g_ops) < 3):
                router_state["stalls"][act] = router_state["stalls"].get(act, 0) + 1
            else:
                router_state["stalls"][act] = 0
            log.append(
                {
                    "radius": plan["r_lo"],
                    "radius_hi": plan["r_hi"],
                    "blend": plan["blend"],
                    "rounds": len(trace_log),
                    "accepted": len(g_ops),
                    "stop": stop,
                    "experts": dict(Counter(expert_family(op) for op in g_ops)),
                    "scores": scores(target, view),
                }
            )
            decision_log.append(
                {
                    "step": step_idx,
                    "diag": diag,
                    "action": act,
                    "blend": plan["blend"],
                    "r_hi": plan["r_hi"],
                    "r_lo": plan["r_lo"],
                    "active_experts": plan["active_experts"],
                    "accepted": len(g_ops),
                    "reason": plan["reason"],
                }
            )
        router_state["recent"].append(act)

    if not levels:
        levels = [[]]

    levels, view, refit_count = refit_ops(
        base, line, ids, levels, target, refine_geom=True
    )
    if ImageChops.difference(replay(base, line, ids, levels), view).getbbox():
        raise ValueError("MoE replay mismatch")

    all_ops = [op for group in levels for op in group]
    return (
        levels,
        view,
        {
            "before": initial,
            "after": scores(target, view),
            "stages": log,
            "decision_log": decision_log,
            "focus_rois": [[l, t, r, b] for l, t, r, b, _ in focus_rois_all],
            "operations": ops_done,
            "refit_count": refit_count,
            "total_params": sum(op_params(op) for op in all_ops),
            "kind_counts": dict(Counter(op["kind"] for op in all_ops)),
            "expert_counts": dict(Counter(expert_family(op) for op in all_ops)),
            "blend_counts": dict(Counter(op.get("blend", "normal") for op in all_ops)),
        },
    )


def fit_moe(
    base,
    line,
    ids,
    target,
    *,
    use_line=True,
    depth=6,
    rounds=36,
    budget=240,
    focus_budget=0,
    global_review=True,
    dynamic_router=False,
    allow_bristle=True,
):
    width, _height = base.size
    side = min(base.size)
    stride = max(1, round(side / 210))
    size = (width // stride, base.size[1] // stride)
    frame = (0, 0, size[0] * stride, size[1] * stride)
    goal_s = small(Image.fromarray(target).crop(frame), size)
    labels = ids[stride // 2 : frame[3] : stride, stride // 2 : frame[2] : stride]
    has_regions = int(ids.max()) > 0

    goal_gray = goal_s.mean(2)
    gy_t, gx_t = np.gradient(blurred(goal_gray, 1.0))
    grad_mag = np.hypot(gx_t, gy_t)

    under_start = base.copy()
    cur_line = line.copy()
    view = over(under_start, cur_line)
    initial = scores(target, view)
    target_f = target.astype("f")
    energy = max(1, initial["rmse"] ** 2 * target.size)
    floor = energy * 1e-6

    if dynamic_router:
        return _fit_dynamic_router(
            base,
            line,
            ids,
            target,
            target_f,
            goal_s,
            labels,
            gx_t,
            gy_t,
            grad_mag,
            stride,
            size,
            frame,
            initial=initial,
            floor=floor,
            side=side,
            use_line=use_line,
            budget=budget,
            focus_budget=focus_budget,
            allow_bristle=allow_bristle,
        )

    sched = _semantic_schedule(depth, side, focus_budget)
    n_global = len(sched)
    levels = []
    log = []
    total = 0
    reserve = max(2, budget // max(4, 2 * n_global))
    global_done = False

    fixed_active = None if allow_bristle else {"shading", "shape", "taper", "line"}
    for i, (blend, r_hi, r_lo, frac) in enumerate(sched):
        rem_global = budget - total
        rem_frac = sum(item[3] for item in sched[i:])
        if i == n_global - 1:
            stage_cap = rem_global
        else:
            max_allow = max(0, rem_global - (n_global - i - 1) * reserve)
            stage_cap = min(
                max_allow,
                max(3, round(rem_global * frac / max(1e-6, rem_frac))),
            )
        stage_rounds = max(rounds, stage_cap + 8)

        layer, cur_line, view, ops, trace_log, stop, global_done = _run_global_stage(
            under_start,
            cur_line,
            ids,
            target,
            view,
            goal_s,
            labels,
            gx_t,
            gy_t,
            grad_mag,
            stride,
            size,
            frame,
            stage_idx=i,
            blend=blend,
            r_hi=r_hi,
            r_lo=r_lo,
            stage_cap=stage_cap,
            stage_rounds=stage_rounds,
            floor=floor,
            has_regions=has_regions,
            use_line=use_line,
            global_done=global_done,
            active_experts=fixed_active,
            target_f=target_f,
        )
        under_start = over(under_start, layer, blend)
        if use_line and blend == "normal" and i == min(3, n_global - 1):
            fade_ops = _run_line_fade_sweep(
                under_start,
                cur_line,
                ids,
                target,
                view,
                radius=max(6, r_lo),
                floor=floor,
                max_ops=min(8, max(0, budget - total - len(ops))),
            )
            ops.extend(fade_ops)

        total += len(ops)
        levels.append(ops)
        log.append(
            {
                "radius": r_lo,
                "radius_hi": r_hi,
                "blend": blend,
                "rounds": len(trace_log),
                "accepted": len(ops),
                "stop": stop,
                "experts": dict(Counter(expert_family(op) for op in ops)),
                "scores": scores(target, view),
            }
        )

    focus_rois = []
    if focus_budget > 0:
        focus_rois = select_focus_rois(
            target,
            view,
            ids=ids,
            max_rois=8 if focus_budget >= 80 else 6,
        )
        focus_specs = [
            (
                (max(5, round(0.014 * side)), max(2, round(0.005 * side))),
                "normal",
                focus_budget,
                2.0,
            ),
        ]
        for f_radii, f_blend, f_bud, t_sc in focus_specs:
            if f_bud <= 0 or not focus_rois:
                continue
            layer, cur_line, view, f_ops = _run_focus_stage(
                under_start,
                cur_line,
                ids,
                target,
                view,
                focus_rois,
                radii=f_radii,
                blend=f_blend,
                budget=f_bud,
                floor=floor * 0.25,
                has_regions=has_regions,
                use_line=use_line,
                taper_scale=t_sc,
                allow_bristle=allow_bristle,
            )
            under_start = over(under_start, layer, f_blend)
            levels.append(f_ops)
            total += len(f_ops)
            r_rep = f_radii[1] if isinstance(f_radii, tuple) else f_radii
            log.append(
                {
                    "radius": r_rep,
                    "blend": f_blend,
                    "focus": True,
                    "rounds": len(f_ops),
                    "accepted": len(f_ops),
                    "stop": "focus",
                    "experts": dict(Counter(expert_family(op) for op in f_ops)),
                    "scores": scores(target, view),
                }
            )

        if global_review:
            rev_cap = max(
                12,
                min(80, max(0, budget - total + focus_budget) + round(budget * 0.10)),
            )
            r_rev_hi = max(8, round(0.10 * side))
            r_rev_lo = max(4, round(0.035 * side))
            layer, cur_line, view, rev_ops, rev_trace, rev_stop, global_done = (
                _run_global_stage(
                    under_start,
                    cur_line,
                    ids,
                    target,
                    view,
                    goal_s,
                    labels,
                    gx_t,
                    gy_t,
                    grad_mag,
                    stride,
                    size,
                    frame,
                    stage_idx=len(levels),
                    blend="normal",
                    r_hi=r_rev_hi,
                    r_lo=r_rev_lo,
                    stage_cap=rev_cap,
                    stage_rounds=rev_cap + 6,
                    floor=floor,
                    has_regions=has_regions,
                    use_line=use_line,
                    global_done=global_done,
                    mark_review=True,
                    active_experts=fixed_active,
                    target_f=target_f,
                )
            )
            under_start = over(under_start, layer, "normal")
            levels.append(rev_ops)
            total += len(rev_ops)
            log.append(
                {
                    "radius": r_rev_lo,
                    "radius_hi": r_rev_hi,
                    "blend": "normal",
                    "review": True,
                    "rounds": len(rev_trace),
                    "accepted": len(rev_ops),
                    "stop": rev_stop,
                    "experts": dict(Counter(expert_family(op) for op in rev_ops)),
                    "scores": scores(target, view),
                }
            )

    levels, view, refit_count = refit_ops(
        base, line, ids, levels, target, refine_geom=True
    )
    if ImageChops.difference(replay(base, line, ids, levels), view).getbbox():
        raise ValueError("MoE replay mismatch")

    all_ops = [op for group in levels for op in group]
    return (
        levels,
        view,
        {
            "before": initial,
            "after": scores(target, view),
            "stages": log,
            "focus_rois": [[l, t, r, b] for l, t, r, b, _ in focus_rois],
            "operations": total,
            "refit_count": refit_count,
            "total_params": sum(op_params(op) for op in all_ops),
            "kind_counts": dict(Counter(op["kind"] for op in all_ops)),
            "expert_counts": dict(Counter(expert_family(op) for op in all_ops)),
            "blend_counts": dict(Counter(op.get("blend", "normal") for op in all_ops)),
        },
    )


def choose_budgets(src_rgb, route, regions):
    """Select adaptive (global_budget, focus_budget) based on artwork complexity."""
    if not route["use_line"]:
        return 220, 0
    h, w = src_rgb.shape[:2]
    if regions >= 600 or (regions >= 450 and h * w >= 550_000):
        return 220, 100
    return 160, 40


def run_moe(
    source,
    root,
    key,
    *,
    budget="240",
    focus_budget=None,
    clean_line=True,
    line_override=None,
    line_cache=Path(".cache/lines"),
    dynamic_router=False,
    allow_bristle=True,
    audit_review=False,
):
    t0 = perf_counter()
    source = Path(source)
    src_img = flat_inverse.image(source)
    src_rgb = np.asarray(src_img)

    if line_override is not None:
        raw_line = flat_inverse.image(line_override).convert("L").resize(src_img.size)
    else:
        raw_line = cached_extract(source, src_img, cache_dir=line_cache)

    ink_alpha = 1.0 - np.asarray(raw_line, dtype="f") / 255.0
    route = route_line_mode(src_rgb, ink_alpha)
    route["clean_line"] = bool(clean_line and route["use_line"])

    flat_dir = root / "flat" / key
    fit_dir = root / "fit" / key
    rev_dir = root / "review" / key
    dirs = (
        (root / "flat", root / "fit", root / "review")
        if audit_review
        else (root / "flat", root / "review")
    )
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

    line_input = root / f"line-input-{key}.png"
    if route["use_line"]:
        used_line = clean_line_valleys(src_rgb, raw_line) if clean_line else raw_line
        used_line.save(line_input)
        flat_inverse.run(source, line_input, flat_dir)
        raw_line.save(flat_dir / "line_raw.png")
        flat_rep = json.loads((flat_dir / "report.json").read_bytes())
        base_mode = "flat"
    else:
        flat_rep = build_wash_base(src_rgb, flat_dir)
        base_mode = "soft_wash"

    if str(budget).lower() == "auto":
        g_budget, auto_focus = choose_budgets(src_rgb, route, flat_rep["regions"])
        f_budget = auto_focus if focus_budget is None else focus_budget
    else:
        g_budget = int(budget)
        f_budget = 0 if focus_budget is None else int(focus_budget)

    base = Image.open(flat_dir / "flat.png").convert("RGB")
    line = Image.open(flat_dir / "layers/2.png").convert("RGBA")
    ids = np.asarray(Image.open(flat_dir / "regions.png"))
    rounds = max(24, g_budget // 5)
    levels, view, report = fit_moe(
        base,
        line,
        ids,
        src_rgb,
        use_line=route["use_line"],
        depth=6,
        rounds=rounds,
        budget=g_budget,
        focus_budget=f_budget,
        dynamic_router=dynamic_router,
        allow_bristle=allow_bristle,
    )

    digest = hashlib.sha256(src_rgb.tobytes()).hexdigest()
    report.update(
        source_hash=digest,
        key=key,
        route=route,
        base_mode=base_mode,
        global_budget=g_budget,
        focus_budget=f_budget,
        regions=flat_rep["regions"],
        colors=flat_rep["colors"],
        seconds=round(perf_counter() - t0, 2),
    )

    from paint_ops import export

    if audit_review:
        fit_dir.mkdir()
        shutil.copyfile(flat_dir / "regions.png", fit_dir / "regions.png")
        (fit_dir / "operations.json").write_text(json.dumps(levels, indent=2))
        export(fit_dir, base, line, ids, levels, view)
        np.save(fit_dir / "residual.npy", src_rgb.astype("int16") - np.asarray(view))
        (fit_dir / "report.json").write_text(json.dumps(report, indent=2))

        rows = loop_review.audit(fit_dir, undo_out=rev_dir)
        removed = [r["id"] for r in rows if r["undo"]]
    else:
        rev_dir.mkdir()
        shutil.copyfile(flat_dir / "regions.png", rev_dir / "regions.png")
        (rev_dir / "operations.json").write_text(json.dumps(levels, indent=2))
        export(rev_dir, base, line, ids, levels, view)
        np.save(rev_dir / "residual.npy", src_rgb.astype("int16") - np.asarray(view))
        (rev_dir / "report.json").write_text(json.dumps(report, indent=2))
        removed = []

    r_levels, r_preview, _ = verify_project(rev_dir, expected_hash=digest)

    kept_ops = [op for group in r_levels for op in group]
    expert_counts = dict(Counter(expert_family(op) for op in kept_ops))
    blend_counts = dict(Counter(op.get("blend", "normal") for op in kept_ops))
    focus_ops = sum(1 for op in kept_ops if op.get("focus"))
    total_params = sum(op_params(op) for op in kept_ops)
    final_scores = scores(src_rgb, r_preview)

    summary = {
        "key": key,
        "size": flat_rep["size"],
        "route": route,
        "base_mode": base_mode,
        "global_budget": g_budget,
        "focus_budget": f_budget,
        "focus_ops": focus_ops,
        "stages_count": len(r_levels),
        "regions": flat_rep["regions"],
        "colors": flat_rep["colors"],
        "flat_mae": round(report["before"]["mae"], 3),
        "after_mae": round(report["after"]["mae"], 3),
        "final_mae": round(final_scores["mae"], 3),
        "final_rmse": round(final_scores["rmse"], 3),
        "refit_count": report["refit_count"],
        "removed": removed,
        "total_ops": len(kept_ops),
        "total_params": total_params,
        "expert_counts": expert_counts,
        "blend_counts": blend_counts,
        "seconds": round(perf_counter() - t0, 2),
    }
    report.update(
        removed=removed,
        final=final_scores,
        final_ops=len(kept_ops),
        final_params=total_params,
        final_experts=expert_counts,
        final_blends=blend_counts,
        focus_ops=focus_ops,
    )
    (rev_dir / "detail.json").write_text(json.dumps(report, indent=2))
    return summary
