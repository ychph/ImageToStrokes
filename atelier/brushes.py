"""Deterministic pressure ribbons. Paint on a local patch, never on the paper."""

import math
import random
from itertools import pairwise

from PIL import Image, ImageChops, ImageDraw, ImageFilter


def samples(mark):
    """Interpolate position and pressure together, with bounded subdivision."""
    path = [
        (x, y, mark.pressure[i] if mark.pressure else 100)
        for i, (x, y) in enumerate(mark.points)
    ]
    if len(path) == 2:
        return path
    result = []
    for i, (b, c) in enumerate(pairwise(path)):
        a = path[max(0, i - 1)]
        d = path[min(len(path) - 1, i + 2)]
        count = max(1, min(24, math.ceil(math.dist(b[:2], c[:2]) / 7)))
        for j in range(count):
            t = j / count
            result.append(
                tuple(
                    q
                    + 0.5
                    * t
                    * (
                        r
                        - p
                        + t * (2 * p - 5 * q + 4 * r - s + t * (3 * (q - r) + s - p))
                    )
                    for p, q, r, s in zip(a, b, c, d, strict=True)
                )
            )
    result.append(path[-1])
    return result


def ribbon(mark, points, origin):
    normals = []
    for i, (x, y, pressure) in enumerate(points):
        x1, y1, _ = points[max(i - 1, 0)]
        x2, y2, _ = points[min(i + 1, len(points) - 1)]
        length = math.hypot(x2 - x1, y2 - y1)
        r = mark.width * min(100, max(0, pressure)) / 200
        u, v = (-(y2 - y1) / length, (x2 - x1) / length) if length else (0.0, 1.0)
        normals.append((x - origin[0], y - origin[1], u * r, v * r))
    return normals


def apply(im, mark):
    if mark.side is not None:
        from edge import paint_edge

        paint_edge(im, mark)
        return
    points = samples(mark)
    xs, ys, _ = zip(*points)
    pad = mark.width + 4
    left, top = max(0, math.floor(min(xs)) - pad), max(0, math.floor(min(ys)) - pad)
    right, bottom = (
        min(im.width, math.ceil(max(xs)) + pad + 1),
        min(im.height, math.ceil(max(ys)) + pad + 1),
    )
    if right <= left or bottom <= top:
        return
    size = (right - left, bottom - top)
    rng = random.Random(mark.seed)
    path = ribbon(mark, points, (left, top))
    mask = Image.new("L", size)
    pen = ImageDraw.Draw(mask)

    def edge(t):
        return [(round(x + t * u), round(y + t * v)) for x, y, u, v in path]

    if mark.brush == "dry":
        for _ in range(max(9, round(mark.width * 1.25))):
            t = rng.uniform(-1, 1)
            phase = rng.uniform(0, 6.28)
            line = [
                (
                    round(x + u * (t + 0.045 * math.sin(phase + i * 0.45))),
                    round(y + v * (t + 0.045 * math.sin(phase + i * 0.45))),
                )
                for i, (x, y, u, v) in enumerate(path)
            ]
            width = max(1, round(mark.width * rng.uniform(0.012, 0.045)))
            tone = rng.randint(60, 240)
            pen.line(line, fill=tone, width=width, joint="curve")
            for a, b in pairwise(line):
                if rng.random() < 0.19:
                    pos = rng.uniform(0.1, 0.9)
                    length = rng.uniform(0.02, 0.14)
                    gap = [
                        (
                            round(a[0] + (b[0] - a[0]) * f),
                            round(a[1] + (b[1] - a[1]) * f),
                        )
                        for f in (pos, pos + length)
                    ]
                    pen.line(gap, fill=0, width=width)
    else:
        a, b = edge(-1), edge(1)
        for i in range(len(path) - 1):
            pen.polygon([a[i], b[i], b[i + 1], a[i + 1]], fill=255)
        for x, y, u, v in path:
            r = math.hypot(u, v)
            if r >= 0.5:
                pen.ellipse(
                    (round(x - r), round(y - r), round(x + r), round(y + r)), fill=255
                )
        if mark.brush == "wash":
            radius = max(0.65, mark.width * 0.085)
            soft = mask.filter(ImageFilter.GaussianBlur(radius))
            rim = ImageChops.subtract(mask, soft)
            mask = ImageChops.add(
                soft.point(lambda v: round(v * 0.39)),
                rim.point(lambda v: min(255, round(v * 0.88))),
            )
            mask = mask.filter(ImageFilter.GaussianBlur(0.6))
        elif mark.brush == "gouache":
            for _ in range(mark.width):
                pen.line(
                    edge(rng.uniform(-0.95, 0.95)),
                    fill=rng.randint(172, 254),
                    width=max(1, mark.width // 32),
                    joint="curve",
                )
    if mark.opacity < 100:
        mask = mask.point(lambda v: round(v * mark.opacity / 100))
    paint = Image.new("RGBA", size, mark.color)
    paint.putalpha(mask)
    im.alpha_composite(paint, (left, top))
