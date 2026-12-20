"""Expert proposers, quality gates, blend-aware scoring, and geometry+color refitting."""

import cv2 as cv
import numpy as np
from paint_ops import (
    SHADING_KINDS,
    apply_line_op,
    apply_line_op_array,
    blurred,
    dab,
    is_line_op,
    line_mask,
    local_metrics,
    over,
    stage_blend,
    weight,
)
from PIL import Image


def hard_shapes(error, scale, step, *, blend="normal", roi=None):
    h_full, w_full = error.shape[:2]
    if roi is not None:
        rl, rt, rr, rb = roi
        sub_err = error[rt:rb, rl:rr]
        stride = 1 if scale < 8 else max(1, round(scale / 3))
    else:
        rl, rt = 0, 0
        sub_err = error
        stride = max(1, round(scale / 3))
    h, w = sub_err.shape[:2]
    if h < 4 or w < 4:
        return
    small_err = cv.resize(
        sub_err, (max(2, w // stride), max(2, h // stride)), interpolation=cv.INTER_AREA
    )
    smooth = cv.GaussianBlur(
        small_err, (0, 0), max(0.55, scale / max(1, stride) * 0.42)
    )
    planes = [smooth.mean(2), smooth[:, :, step % 3]]
    signs = (-1,) if blend == "multiply" else ((1,) if blend == "screen" else (-1, 1))
    pool = []
    for field in planes:
        threshold = max(5, float(np.percentile(abs(field), [85, 92, 96][step % 3])))
        for sign in signs:
            contours, _ = cv.findContours(
                np.uint8(field * sign >= threshold),
                cv.RETR_EXTERNAL,
                cv.CHAIN_APPROX_SIMPLE,
            )
            for c in sorted(contours, key=cv.contourArea, reverse=True)[:24]:
                if cv.contourArea(c) < 4:
                    break
                tol = max(0.75, scale / max(1, stride) * 0.28)
                poly = cv.approxPolyDP(c, tol, True)
                while len(poly) > 8:
                    tol *= 1.3
                    poly = cv.approxPolyDP(c, tol, True)
                if len(poly) < 3:
                    continue
                xy = np.rint(
                    (poly[:, 0, :] + 0.5)
                    * [w / small_err.shape[1], h / small_err.shape[0]]
                    - 0.5
                ).astype(int)
                xy[:, 0] = np.clip(xy[:, 0] + rl, 0, w_full - 1)
                xy[:, 1] = np.clip(xy[:, 1] + rt, 0, h_full - 1)
                pool.append((cv.contourArea(c) * threshold**2, xy.tolist()))

    feathers = (0, 2) if scale < 6 else (1, 3)
    seen = set()
    for _, points in sorted(pool, reverse=True):
        key = tuple(map(tuple, points))
        if key in seen:
            continue
        seen.add(key)
        for ftr in feathers:
            op = {
                "kind": "shape",
                "points": points,
                "smooth": True,
                "feather": ftr,
                "alpha": 255,
                "rgb": [0] * 3,
            }
            if blend != "normal":
                op["blend"] = blend
            yield op
        if len(seen) >= 16:
            break


def _best_shading_color(delta, val, f, tau, blend, op_base, op_extra):
    a = f * tau
    if float((a * a).sum()) < 1.0:
        return 0.0, None
    if blend == "normal":
        den = float((a * a).sum())
        ea = (delta * a[:, :, None]).sum((0, 1))
        va = (val * (f * a)[:, :, None]).sum((0, 1))
        cross = float((f * (delta * val).sum(2)).sum())
        energy = float((f * f * (val * val).sum(2)).sum())
        best = 0.0
        winner = None
        for opacity in (32, 80, 160, 240):
            k = opacity / 255.0
            color = np.rint((ea / k + va) / den).clip(0, 255).astype("float64")
            gain = 2 * k * (ea @ color - cross) - k * k * (
                den * (color @ color) - 2 * va @ color + energy
            )
            if gain > best:
                best = gain
                winner = {
                    **op_base,
                    **op_extra,
                    "alpha": opacity,
                    "rgb": color.astype(int).tolist(),
                }
        return best, winner

    base_u = (
        a[:, :, None] * (val / 255.0)
        if blend == "multiply"
        else a[:, :, None] * (1.0 - val / 255.0)
    )
    den_c = (base_u * base_u).sum((0, 1))
    if float(den_c.max()) < 1.0:
        return 0.0, None
    du = (delta * base_u).sum((0, 1))
    safe_den = np.maximum(1e-3, den_c)
    best = 0.0
    winner = None
    for opacity in (48, 96, 160, 224):
        k = opacity / 255.0
        if blend == "multiply":
            color = np.rint(255.0 + du / (k * safe_den)).clip(0, 255)
            eff = k * base_u * (color - 255.0)
        else:
            color = np.rint(du / (k * safe_den)).clip(0, 255)
            eff = k * base_u * color
        gain = float((eff * (2.0 * delta - eff)).sum())
        if gain > best:
            best = gain
            winner = {
                **op_base,
                **op_extra,
                "blend": blend,
                "alpha": opacity,
                "rgb": color.astype(int).tolist(),
            }
    return best, winner


def blend_shading_candidates(
    view_s,
    goal_s,
    trans,
    labels,
    radius,
    stride,
    avoid,
    *,
    blend="normal",
    roi_offset=(0, 0),
):
    """Propose multiply/screen/normal shading ops with exact analytic per-channel colors."""
    h, w = view_s.shape[:2]
    error = goal_s - view_s
    field = blurred(error, radius / (3 * stride))
    power = (field * field).sum(2)
    d = max(2, round(radius / stride * 0.65))
    ox, oy = roi_offset

    def block(x, y):
        power[max(0, y - d) : y + d + 1, max(0, x - d) : x + d + 1] = -1

    for place in avoid:
        block(*place)
    for _ in range(5):
        y, x = map(int, np.unravel_index(power.argmax(), power.shape))
        if power[y, x] <= 0:
            return
        block(x, y)
        half = int(np.ceil(radius / stride)) + 2
        t, b = max(0, y - half), min(h, y + half + 1)
        l, r = max(0, x - half), min(w, x + half + 1)
        gx = ox + (np.arange(l, r, dtype="f")[None, :] + 0.5) * stride - 0.5
        gy = oy + (np.arange(t, b, dtype="f")[:, None] + 0.5) * stride - 0.5
        cx = ox + round((x + 0.5) * stride - 0.5)
        cy = oy + round((y + 0.5) * stride - 0.5)
        delta = error[t:b, l:r]
        val = view_s[t:b, l:r]
        tau = trans[t:b, l:r]
        ids_loc = labels[t:b, l:r]
        v = field[y, x]
        align = (field[t:b, l:r] * v).sum(2)
        angle = (
            round(
                4
                / np.pi
                * np.arctan2(((gy - cy) * align).sum(), ((gx - cx) * align).sum())
            )
            % 8
        )
        gy1, gx1 = np.gradient(align)
        tensor = np.array(
            [
                [(gx1 * gx1).sum(), (gy1 * gx1).sum()],
                [(gy1 * gx1).sum(), (gy1 * gy1).sum()],
            ]
        )
        _, axes = np.linalg.eigh(tensor)
        axis = round(16 / np.pi * np.arctan2(axes[1, 0], axes[0, 0])) % 16
        has_reg = bool(ids_loc.max() > 0 or labels[y, x] != 0)
        for clipped in (False, True) if has_reg else (False,):
            reg = int(labels[y, x]) if clipped else None
            for kind in SHADING_KINDS:
                op_base = {
                    "kind": kind,
                    "x": cx,
                    "y": cy,
                    "radius": radius,
                    "region": reg,
                }
                op_extra = {}
                if kind == "ramp":
                    op_extra["angle"] = angle
                elif kind == "elongated":
                    op_extra.update(angle=axis, aspect=3)
                f = weight(gx, gy, {**op_base, **op_extra}, ids_loc).astype("f")
                best, winner = _best_shading_color(
                    delta, val, f, tau, blend, op_base, op_extra
                )
                if best > 0 and winner is not None:
                    yield best, winner, (x, y)


def bristle_candidates(
    view_s,
    goal_s,
    trans,
    labels,
    gx_t,
    gy_t,
    grad_mag,
    radius,
    stride,
    avoid,
    step,
    has_regions,
    *,
    rough_tex_thresh=6.0,
    roi_offset=(0, 0),
):
    h, w = view_s.shape[:2]
    error = goal_s - view_s
    field = blurred(error, radius / (3 * stride))
    power = (field * field).sum(2)
    d = max(2, round(radius / stride * 0.65))
    ox, oy = roi_offset

    def block(x, y):
        power[max(0, y - d) : y + d + 1, max(0, x - d) : x + d + 1] = -1

    for place in avoid:
        block(*place)

    for peak_idx in range(5):
        y, x = map(int, np.unravel_index(power.argmax(), power.shape))
        if power[y, x] <= 0:
            return
        block(x, y)
        half = int(np.ceil(radius / stride)) + 2
        t, b = max(0, y - half), min(h, y + half + 1)
        l, r = max(0, x - half), min(w, x + half + 1)
        gx = ox + (np.arange(l, r, dtype="f")[None, :] + 0.5) * stride - 0.5
        gy = oy + (np.arange(t, b, dtype="f")[:, None] + 0.5) * stride - 0.5
        cx = ox + round((x + 0.5) * stride - 0.5)
        cy = oy + round((y + 0.5) * stride - 0.5)
        delta = error[t:b, l:r]
        val = view_s[t:b, l:r]
        tau = trans[t:b, l:r]
        ids_loc = labels[t:b, l:r]

        gxx = gx_t[t:b, l:r]
        gyy = gy_t[t:b, l:r]
        tensor = np.array(
            [
                [(gxx * gxx).sum(), (gxx * gyy).sum()],
                [(gxx * gyy).sum(), (gyy * gyy).sum()],
            ]
        )
        _, axes = np.linalg.eigh(tensor)
        angle_deg = round(
            float(np.rad2deg(np.arctan2(axes[1, 0], axes[0, 0]))) % 180.0, 1
        )
        theta = np.deg2rad(angle_deg)
        c_th, s_th = float(np.cos(theta)), float(np.sin(theta))
        dx = gx - cx
        dy = gy - cy

        local_tex = float(grad_mag[t:b, l:r].mean())
        if local_tex < rough_tex_thresh and radius > max(
            48, 0.14 * min(h * stride, w * stride)
        ):
            continue
        rough_opts = (0.0, 0.45) if local_tex >= rough_tex_thresh else (0.0,)
        region_opts = (False, True) if has_regions else (False,)
        for aspect in (2.2, 3.6):
            length = max(6.0, round(radius * 1.45, 1))
            width = max(2.5, round(length / aspect, 1))
            hl, hw = 0.5 * length, 0.5 * width
            u = (dx * c_th + dy * s_th) / hl
            v = (-dx * s_th + dy * c_th) / hw
            d_shape = (np.abs(u) ** 3.0 + np.abs(v) ** 2.4) ** (1.0 / 2.6)
            edge = np.clip((1.0 - d_shape) * min(hl, hw) * 0.9 + 0.5, 0.0, 1.0)
            for rough in rough_opts:
                seed = (step + peak_idx) % 16
                if rough > 0.0:
                    phase = seed * 1.37
                    freq = max(3.0, min(14.0, hw * 1.1))
                    ridges = (
                        0.5
                        + 0.30 * np.sin(v * freq * np.pi + phase)
                        + 0.20 * np.cos(v * freq * 1.73 * np.pi - phase * 0.7)
                    )
                    end_break = np.clip(1.0 - 0.45 * (u * u) * rough, 0.25, 1.0)
                    tex = (1.0 - rough) + rough * np.clip(
                        ridges * end_break * 1.25, 0.0, 1.0
                    )
                    base_w = edge * tex
                else:
                    base_w = edge
                for clipped in region_opts:
                    reg = int(labels[y, x]) if clipped else None
                    f = (
                        (base_w * (ids_loc == reg)).astype("f")
                        if clipped
                        else base_w.astype("f")
                    )
                    a = f * tau
                    den = float((a * a).sum())
                    if den < 1.0:
                        continue
                    ea = (delta * a[:, :, None]).sum((0, 1))
                    va = (val * (f * a)[:, :, None]).sum((0, 1))
                    cross = float((f * (delta * val).sum(2)).sum())
                    energy = float((f * f * (val * val).sum(2)).sum())
                    best = 0.0
                    winner = None
                    for opacity in (96, 176, 240):
                        k = opacity / 255.0
                        color = (
                            np.rint((ea / k + va) / den).clip(0, 255).astype("float64")
                        )
                        gain = 2 * k * (ea @ color - cross) - k * k * (
                            den * (color @ color) - 2 * va @ color + energy
                        )
                        if gain > best:
                            best = gain
                            winner = {
                                "kind": "bristle_dab",
                                "x": cx,
                                "y": cy,
                                "length": length,
                                "width": width,
                                "angle": angle_deg,
                                "rough": rough,
                                "seed": seed,
                                "region": reg,
                                "alpha": opacity,
                                "rgb": color.astype(int).tolist(),
                            }
                    if best > 0 and winner is not None:
                        yield best, winner, (x, y)


def verify_paint_op(
    op,
    under_start,
    layer,
    cur_line,
    ids,
    view,
    target,
    floor,
    *,
    blend="normal",
    max_worsened=None,
    max_harm=None,
):
    box, patch = dab(view.size, op, ids)
    l, t, r, b = box
    if r <= l or b <= t:
        return None
    trial = Image.alpha_composite(layer.crop(box), patch)
    under_crop = over(under_start.crop(box), trial, blend)
    actual = over(under_crop, cur_line.crop(box))
    ref = target[t:b, l:r].astype("f")
    old = ref - np.asarray(view.crop(box))
    new = ref - np.asarray(actual)
    gain = float(((old - new) * (old + new)).sum(dtype="float64"))
    if gain <= floor or abs(new).sum(dtype="float64") >= abs(old).sum(dtype="float64"):
        return None
    if max_worsened is not None or max_harm is not None:
        wf, hr = local_metrics(old, new)
        if (max_worsened is not None and wf > max_worsened) or (
            max_harm is not None and hr > max_harm
        ):
            return None
    return gain, op, box, trial, under_crop, actual


def propose_shape(
    op,
    under_start,
    layer,
    cur_line,
    view,
    target,
    floor,
    *,
    blend="normal",
    max_worsened=0.30,
    max_harm=0.35,
):
    box, stamp = dab(view.size, op, None)
    l, t, r, b = box
    if r <= l or b <= t:
        return None
    goal = target[t:b, l:r].astype("f")
    old = goal - np.asarray(view.crop(box))
    ink = cur_line.crop(box)
    base = under_start.crop(box)
    prev = layer.crop(box)
    rgb = np.asarray(over(base, prev, blend), dtype="f")
    f = (
        np.asarray(stamp.getchannel("A"), dtype="f")
        / 255.0
        * (1.0 - np.asarray(ink.getchannel("A"), dtype="f") / 255.0)
    )
    if float((f * f).sum()) < 5.0:
        return None

    best = 0.0
    winner = None
    if blend == "normal":
        f3 = f[:, :, None]
        den = float((f3 * f3).sum())
        mean = (rgb * f3 * f3).sum((0, 1)) / den
        delta = (old * f3).sum((0, 1)) / den
        for alpha in (64, 128, 192, 255):
            k = alpha / 255.0
            color = np.rint(mean + delta / k).clip(0, 255)
            diff = (color - rgb) * (f3 * k)
            gain = float((diff * (2 * old - diff)).sum())
            if gain > best:
                best = gain
                winner = {**op, "alpha": alpha, "rgb": color.astype(int).tolist()}
    else:
        bg = np.asarray(base, dtype="f")
        base_u = (
            f[:, :, None] * (bg / 255.0)
            if blend == "multiply"
            else f[:, :, None] * (1.0 - bg / 255.0)
        )
        den_c = np.maximum(1e-3, (base_u * base_u).sum((0, 1)))
        du = (old * base_u).sum((0, 1))
        for alpha in (64, 128, 192, 255):
            k = alpha / 255.0
            if blend == "multiply":
                color = np.rint(255.0 + du / (k * den_c)).clip(0, 255)
                diff = k * base_u * (color - 255.0)
            else:
                color = np.rint(du / (k * den_c)).clip(0, 255)
                diff = k * base_u * color
            gain = float((diff * (2 * old - diff)).sum())
            if gain > best:
                best = gain
                winner = {
                    **op,
                    "blend": blend,
                    "alpha": alpha,
                    "rgb": color.astype(int).tolist(),
                }

    if winner is None or best <= 0:
        return None
    trial = Image.alpha_composite(prev, dab(view.size, winner, None)[1])
    under_crop = over(base, trial, blend)
    actual = over(under_crop, ink)
    new = goal - np.asarray(actual)
    gain = float(((old - new) * (old + new)).sum(dtype="float64"))
    if gain <= floor or abs(new).sum(dtype="float64") >= abs(old).sum(dtype="float64"):
        return None
    if max_worsened is not None or max_harm is not None:
        wf, hr = local_metrics(old, new)
        if (max_worsened is not None and wf > max_worsened) or (
            max_harm is not None and hr > max_harm
        ):
            return None
    return gain, winner, box, trial, under_crop, actual


def verify_line_op(under_now, cur_line, ids, op, target, floor, max_harm):
    box, m = line_mask(under_now.size, op, ids)
    l, t, r, b = box
    if r <= l or b <= t:
        return None
    line_crop = cur_line.crop(box)
    arr = np.asarray(line_crop, dtype=np.uint8).copy()
    apply_line_op_array(arr, op, m)
    new_line_crop = Image.fromarray(arr)
    under_crop = under_now.crop(box)
    old_actual = over(under_crop, line_crop)
    new_actual = over(under_crop, new_line_crop)
    ref = target[t:b, l:r].astype("f")
    old = ref - np.asarray(old_actual)
    new = ref - np.asarray(new_actual)
    gain = float(((old - new) * (old + new)).sum(dtype="float64"))
    if gain <= floor or abs(new).sum(dtype="float64") >= abs(old).sum(dtype="float64"):
        return None
    _wf, hr = local_metrics(old, new)
    if hr > max_harm:
        return None
    return gain, op, box, new_line_crop, new_actual


def shortlist_distinct(proposals, limit):
    shortlist = []
    seen = set()
    for item in proposals:
        if item[2] not in seen:
            shortlist.append(item)
            seen.add(item[2])
        if len(shortlist) >= limit:
            break
    for item in proposals:
        if len(shortlist) >= limit:
            break
        if item not in shortlist:
            shortlist.append(item)
    return shortlist, seen


def _union_box(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _trial_stage_crop(
    stamps_s,
    stage_layers,
    stage_blends,
    prefix_rgb,
    final_line,
    s,
    k,
    cand_box,
    cand_patch,
    box,
):
    l, t, r, b = box
    new_stage_crop = Image.new("RGBA", (r - l, b - t))
    for j, peer in enumerate(stamps_s):
        if j == k:
            pbox, ppatch = cand_box, cand_patch
        elif peer is None:
            continue
        else:
            pbox, ppatch = peer
        px, py, pu, pv = pbox
        if px >= r or pu <= l or py >= b or pv <= t:
            continue
        area = (max(l, px) - px, max(t, py) - py, min(r, pu) - px, min(b, pv) - py)
        new_stage_crop.alpha_composite(
            ppatch.crop(area), (max(0, px - l), max(0, py - t))
        )

    tmp = over(prefix_rgb[s].crop(box), new_stage_crop, stage_blends[s])
    for u in range(s + 1, len(stage_layers)):
        tmp = over(tmp, stage_layers[u].crop(box), stage_blends[u])
    new_actual = over(tmp, final_line.crop(box))
    return new_stage_crop, new_actual


def _geom_neighbors(op, size):
    kind = op["kind"]
    w_im, h_im = size
    cands = []
    if kind in SHADING_KINDS:
        r = op["radius"]
        step = max(2, round(r * 0.08))
        for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
            nx = int(np.clip(op["x"] + dx, 0, w_im - 1))
            ny = int(np.clip(op["y"] + dy, 0, h_im - 1))
            if (nx, ny) != (op["x"], op["y"]):
                cands.append({**op, "x": nx, "y": ny})
        for scale in (0.90, 1.12):
            nr = max(3, round(r * scale))
            if nr != r:
                cands.append({**op, "radius": nr})
    elif kind == "bristle_dab":
        step = max(2, round(float(op["length"]) * 0.06))
        for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
            nx = int(np.clip(round(op["x"] + dx), 0, w_im - 1))
            ny = int(np.clip(round(op["y"] + dy), 0, h_im - 1))
            if (nx, ny) != (op["x"], op["y"]):
                cands.append({**op, "x": nx, "y": ny})
    elif kind == "shape":
        for ftr in (0, 1, 2, 4):
            if float(ftr) != float(op["feather"]):
                cands.append({**op, "feather": ftr})
    return cands


def refit_ops(base, line, ids, levels, target, *, refine_geom=True, max_geom_ops=48):
    """Run exact blend-aware RGB refit plus optional lightweight early-stage geometry refit."""
    levels = [[dict(op) for op in group] for group in levels]
    depth = len(levels)
    stage_blends = [stage_blend(g) for g in levels]
    final_line = line.copy()
    for group in levels:
        for op in group:
            if is_line_op(op):
                final_line = apply_line_op(final_line, op, ids)

    stamps = []
    stage_layers = []
    prefix_rgb = [base.copy()]
    for s, group in enumerate(levels):
        row = []
        layer = Image.new("RGBA", base.size)
        has_paint = False
        for op in group:
            if is_line_op(op):
                row.append(None)
            else:
                box, patch = dab(base.size, op, ids)
                row.append((box, patch))
                layer.alpha_composite(patch, box[:2])
                has_paint = True
        stamps.append(row)
        stage_layers.append(layer)
        prefix_rgb.append(
            over(prefix_rgb[-1], layer, stage_blends[s])
            if has_paint
            else prefix_rgb[-1].copy()
        )

    cur_view = over(prefix_rgb[depth], final_line)
    refit_count = 0
    geom_tested = 0

    for s, group in enumerate(levels):
        blend = stage_blends[s]
        for k, op in enumerate(group):
            entry = stamps[s][k]
            if entry is None:
                continue

            # Optional lightweight geometry tweak for early coarse/mid stages
            if refine_geom and s <= 3 and geom_tested < max_geom_ops:
                geom_tested += 1
                old_box, _ = entry
                if old_box[2] > old_box[0] and old_box[3] > old_box[1]:
                    best_geom = None
                    best_drop = 1e-3
                    for cand_op in _geom_neighbors(op, base.size):
                        cand_box, cand_patch = dab(base.size, cand_op, ids)
                        if cand_box[2] <= cand_box[0] or cand_box[3] <= cand_box[1]:
                            continue
                        ubox = _union_box(old_box, cand_box)
                        l, t, r, b = ubox
                        new_stage_crop, new_actual = _trial_stage_crop(
                            stamps[s],
                            stage_layers,
                            stage_blends,
                            prefix_rgb,
                            final_line,
                            s,
                            k,
                            cand_box,
                            cand_patch,
                            ubox,
                        )
                        ref_u = target[t:b, l:r].astype(np.float32)
                        old_u = ref_u - np.asarray(
                            cur_view.crop(ubox), dtype=np.float32
                        )
                        new_u = ref_u - np.asarray(new_actual, dtype=np.float32)
                        drop = float(
                            (old_u * old_u).sum(dtype="float64")
                            - (new_u * new_u).sum(dtype="float64")
                        )
                        if drop > best_drop and float(
                            np.abs(new_u).sum(dtype="float64")
                        ) < float(np.abs(old_u).sum(dtype="float64")):
                            best_drop = drop
                            best_geom = (
                                cand_op,
                                cand_box,
                                cand_patch,
                                ubox,
                                new_stage_crop,
                                new_actual,
                            )
                    if best_geom is not None:
                        (
                            cand_op,
                            cand_box,
                            cand_patch,
                            ubox,
                            new_stage_crop,
                            new_actual,
                        ) = best_geom
                        op = cand_op
                        levels[s][k] = op
                        stamps[s][k] = (cand_box, cand_patch)
                        stage_layers[s].paste(new_stage_crop, ubox)
                        for u in range(s + 1, depth + 1):
                            propagated = over(
                                prefix_rgb[u - 1].crop(ubox),
                                stage_layers[u - 1].crop(ubox),
                                stage_blends[u - 1],
                            )
                            prefix_rgb[u].paste(propagated, ubox)
                        cur_view.paste(new_actual, ubox)
                        refit_count += 1
                        entry = (cand_box, cand_patch)

            # Closed-form per-op RGB refinement under current stage's blend mode
            box, patch = entry
            l, t, r, b = box
            if r <= l or b <= t:
                continue
            cw, ch = r - l, b - t
            before_in_stage = Image.new("RGBA", (cw, ch))
            after_in_stage = Image.new("RGBA", (cw, ch))
            after_crops = []
            for j, peer in enumerate(stamps[s]):
                if peer is None or j == k:
                    continue
                (px, py, pu, pv), p_patch = peer
                if px >= r or pu <= l or py >= b or pv <= t:
                    continue
                area = (
                    max(l, px) - px,
                    max(t, py) - py,
                    min(r, pu) - px,
                    min(b, pv) - py,
                )
                dest = (max(0, px - l), max(0, py - t))
                crop_p = p_patch.crop(area)
                if j < k:
                    before_in_stage.alpha_composite(crop_p, dest)
                else:
                    after_in_stage.alpha_composite(crop_p, dest)
                    after_crops.append((crop_p, dest))

            w = np.asarray(patch.getchannel("A"), dtype=np.float32) / 255.0
            w *= (
                1.0
                - np.asarray(after_in_stage.getchannel("A"), dtype=np.float32) / 255.0
            )
            for u in range(s + 1, depth):
                w *= (
                    1.0
                    - np.asarray(
                        stage_layers[u].crop(box).getchannel("A"), dtype=np.float32
                    )
                    / 255.0
                )
            w *= (
                1.0
                - np.asarray(final_line.crop(box).getchannel("A"), dtype=np.float32)
                / 255.0
            )

            ref = target[t:b, l:r].astype(np.float32)
            old_view = np.asarray(cur_view.crop(box), dtype=np.float32)
            old_err = ref - old_view
            old_rgb = np.asarray(op["rgb"], dtype=np.float32)

            if blend == "normal":
                den = float((w * w).sum())
                if den < 1.0:
                    continue
                delta_rgb = (old_err * w[:, :, None]).sum((0, 1)) / den
                new_rgb = np.rint(old_rgb + delta_rgb).clip(0, 255).astype(int).tolist()
            else:
                bg_s = np.asarray(prefix_rgb[s].crop(box), dtype=np.float32) / 255.0
                u3 = (
                    w[:, :, None] * bg_s
                    if blend == "multiply"
                    else w[:, :, None] * (1.0 - bg_s)
                )
                den3 = (u3 * u3).sum((0, 1))
                if float(den3.max()) < 1.0:
                    continue
                delta_rgb = (old_err * u3).sum((0, 1)) / np.maximum(1.0, den3)
                new_rgb = np.rint(old_rgb + delta_rgb).clip(0, 255).astype(int).tolist()

            if new_rgb == op["rgb"]:
                continue

            cand_op = {**op, "rgb": new_rgb}
            _, cand_patch = dab(base.size, cand_op, ids)
            new_stage_crop = before_in_stage.copy()
            new_stage_crop.alpha_composite(cand_patch, (0, 0))
            for crop_p, dest in after_crops:
                new_stage_crop.alpha_composite(crop_p, dest)

            tmp = over(prefix_rgb[s].crop(box), new_stage_crop, blend)
            for u in range(s + 1, depth):
                tmp = over(tmp, stage_layers[u].crop(box), stage_blends[u])
            new_actual = over(tmp, final_line.crop(box))
            new_err = ref - np.asarray(new_actual, dtype=np.float32)
            if float((new_err * new_err).sum(dtype="float64")) < float(
                (old_err * old_err).sum(dtype="float64")
            ) - 1e-3 and float(np.abs(new_err).sum(dtype="float64")) < float(
                np.abs(old_err).sum(dtype="float64")
            ):
                levels[s][k] = cand_op
                stamps[s][k] = (box, cand_patch)
                stage_layers[s].paste(new_stage_crop, box)
                for u in range(s + 1, depth + 1):
                    propagated = over(
                        prefix_rgb[u - 1].crop(box),
                        stage_layers[u - 1].crop(box),
                        stage_blends[u - 1],
                    )
                    prefix_rgb[u].paste(propagated, box)
                cur_view.paste(new_actual, box)
                refit_count += 1

    return levels, cur_view, refit_count


def refit_colors(base, line, ids, levels, target):
    """Backwards-compatible color-only refit entry point."""
    return refit_ops(base, line, ids, levels, target, refine_geom=False)
