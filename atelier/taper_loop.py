"""Trace signed residual ridges as tapered variable-opacity quadratic curves."""

import cv2 as cv
import numpy as np
from line_curves import trace
from paint_ops import dab, local_metrics, over
from PIL import Image

# local_metrics is imported from paint_ops for backwards-compatible callers.


def arcs(path, width):
    if len(path) < max(7, 2.5 * width):
        return
    u = np.linspace(0, 1, len(path))[:, None]
    basis = np.hstack(((1 - u) ** 2, 2 * u * (1 - u), u**2))
    points = np.linalg.lstsq(basis, path, rcond=None)[0]
    err = np.linalg.norm(basis @ points - path, axis=1)
    if (
        err.max() > max(1.1, width * 0.54)
        or np.linalg.norm(points[2] - points[0]) < len(path) * 0.62
    ):
        mid = int(np.clip(err.argmax(), len(path) // 3, 2 * len(path) // 3))
        yield from arcs(path[: mid + 1], width)
        yield from arcs(path[mid:], width)
    else:
        yield points, path


def _sample_thirds(values, min_val, max_val):
    n = len(values)
    t1 = max(1, n // 3)
    t2 = max(t1 + 1, (2 * n) // 3)
    parts = [values[:t1], values[t1:t2], values[t2:]]
    return [
        float(np.clip(np.median(p) if len(p) else np.median(values), min_val, max_val))
        for p in parts
    ]


def taper_curves(error, scale, step):
    h, w = error.shape[:2]
    stride = max(1, int(scale / 3))
    a = cv.resize(error, (w // stride, h // stride), interpolation=cv.INTER_AREA)
    field = a.mean(2) if step % 3 != 2 else a[:, :, (step // 3) % 3]
    unit = scale / stride
    fine = cv.GaussianBlur(field, (0, 0), max(0.4, unit * 0.28))
    response = fine - 0.65 * cv.GaussianBlur(field, (0, 0), unit * 1.6)
    gate = max(5, float(np.percentile(abs(response), 96)))
    max_w = max(1.5, scale * 1.6)
    pool = []
    for sign in (-1, 1):
        mask = np.uint8((sign * response >= gate) & (sign * fine > gate * 0.55))
        _count, idx, stats, _ = cv.connectedComponentsWithStats(mask, 8)
        energy = np.bincount(idx.ravel(), weights=(response**2).ravel())
        for j in np.argsort(-energy[1:])[:36] + 1:
            x, y, bw, bh, area = stats[j].tolist()
            if max(bw, bh) < 7 or area < 7:
                continue
            region = idx[y : y + bh, x : x + bw] == j
            distance = cv.distanceTransform(
                np.pad(region.astype("uint8"), 1), cv.DIST_L2, 5
            )[1:-1, 1:-1]
            local_res = np.maximum(0.0, sign * field[y : y + bh, x : x + bw])
            for path in trace(region):
                if len(path) < 7:
                    continue
                xx, yy = path.astype(int).T
                dvals = np.clip(2 * distance[yy, xx] - 0.75, 0.5, max(1.25, unit * 1.6))
                width = float(np.median(dvals))
                for points, sub_path in arcs(path, width):
                    sx, sy = sub_path.astype(int).T
                    sub_d = np.clip(
                        2 * distance[sy, sx] - 0.75, 0.5, max(1.25, unit * 1.6)
                    )
                    sub_r = local_res[sy, sx]
                    w3 = _sample_thirds(sub_d * stride, 0.5, max_w)
                    r3 = _sample_thirds(sub_r, 1e-3, 1e6)
                    rmax = max(r3)
                    env_data = [
                        round(float(np.clip(v / rmax, 0.2, 1.0)), 2) for v in r3
                    ]
                    pts = (points + [x + 0.5, y + 0.5]) * [
                        w / field.shape[1],
                        h / field.shape[0],
                    ] - 0.5
                    pts = pts.clip(0, [w - 1, h - 1]).round(2).tolist()
                    pool.append(
                        (
                            energy[j] / area * len(sub_path) * width,
                            pts,
                            w3,
                            float(np.clip(width * stride, 0.75, max_w)),
                            env_data,
                        )
                    )
    for _, points, w3, wm, env_data in sorted(pool, reverse=True)[:36]:
        profiles = [
            (w3, env_data),
            (w3, [1.0, 1.0, 1.0]),
            ([0.35 * wm, wm, 0.35 * wm], [0.3, 1.0, 0.3]),
            ([wm, 0.7 * wm, 0.3 * wm], [1.0, 0.75, 0.25]),
            ([0.3 * wm, 0.7 * wm, wm], [0.25, 0.75, 1.0]),
        ]
        seen = set()
        for widths, env in profiles:
            rw = [max(0.5, round(float(v) * 4) / 4) for v in widths]
            key = (tuple(rw), tuple(env))
            if key in seen:
                continue
            seen.add(key)
            yield {
                "kind": "taper_curve",
                "points": points,
                "widths": rw,
                "alphas": [max(1, round(255 * e)) for e in env],
                "env": env,
                "rgb": [0] * 3,
            }


def propose_taper(
    op,
    start,
    layer,
    line,
    view,
    target,
    *,
    max_worsened=0.12,
    max_harm=0.15,
):
    env = op.get("env") or [a / 255.0 for a in op["alphas"]]
    probe_op = {
        "kind": "taper_curve",
        "points": op["points"],
        "widths": op["widths"],
        "alphas": [max(1, round(255 * e)) for e in env],
        "rgb": [0, 0, 0],
    }
    box, stamp = dab(view.size, probe_op, None)
    l, t, r, b = box
    if r <= l or b <= t:
        return
    goal = target[t:b, l:r].astype("f")
    old = goal - np.asarray(view.crop(box))
    ink = line.crop(box)
    base = start.crop(box)
    prev = layer.crop(box)
    rgb = np.asarray(over(base, prev), dtype="f")
    f = (
        np.asarray(stamp.getchannel("A"), dtype="f")
        / 255.0
        * (1.0 - np.asarray(ink.getchannel("A"), dtype="f") / 255.0)
    )
    f = f[:, :, None]
    den = (f * f).sum()
    if den < 5:
        return
    mean = (rgb * f * f).sum((0, 1)) / den
    delta = (old * f).sum((0, 1)) / den
    best = 0.0
    winner = None
    for peak in (64, 128, 192, 255):
        k = peak / 255.0
        color = np.rint(mean + delta / k).clip(0, 255)
        diff = (color - rgb) * (f * k)
        gain = float((diff * (2 * old - diff)).sum())
        if gain > best:
            best = gain
            winner = {
                "kind": "taper_curve",
                "points": op["points"],
                "widths": op["widths"],
                "alphas": [max(1, round(peak * e)) for e in env],
                "rgb": color.astype(int).tolist(),
            }
    if winner is None or best <= 0:
        return
    wbox, wstamp = dab(view.size, winner, None)
    patch = Image.alpha_composite(prev, wstamp)
    actual = over(over(base, patch), ink)
    new = goal - np.asarray(actual)
    gain = float(((old - new) * (old + new)).sum(dtype="d"))
    if gain <= 0 or abs(new).sum(dtype="d") >= abs(old).sum(dtype="d"):
        return
    worsened_frac, harm_ratio = local_metrics(old, new)
    if worsened_frac > max_worsened or harm_ratio > max_harm:
        return
    return gain, winner, wbox, patch, actual
