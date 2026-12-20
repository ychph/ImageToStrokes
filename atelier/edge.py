"""One-sided paint bands. The original polyline is the protected edge."""

from itertools import pairwise
from math import ceil, hypot

from PIL import Image, ImageDraw


def paint_edge(image, mark):
    import numpy as np

    points = list(mark.points)
    pressure = mark.pressure or [100] * len(points)
    closed = mark.side in ("inside", "outside")
    if closed and points[0] != points[-1]:
        points.append(points[0])
        pressure = [*pressure, pressure[0]]
    width = mark.width
    # Bin short spans into tiles so even a long diagonal has bounded scratch space.
    tile = 128
    bins = {}
    for i, ((x, y), (u, v)) in enumerate(pairwise(points)):
        dx, dy = u - x, v - y
        length = hypot(dx, dy)
        if not length:
            continue
        count = ceil(length / tile)
        for k in range(count):
            a, b = k / count, (k + 1) / count
            xx = (x + dx * a, x + dx * b)
            yy = (y + dy * a, y + dy * b)
            for j in range(
                max(0, int(min(yy) - width) // tile),
                min(image.height - 1, ceil(max(yy) + width)) // tile + 1,
            ):
                for h in range(
                    max(0, int(min(xx) - width) // tile),
                    min(image.width - 1, ceil(max(xx) + width)) // tile + 1,
                ):
                    bins.setdefault((h, j), set()).add(i)
    protected = Image.new("L", image.size, 255 if mark.side == "inside" else 0)
    draw = ImageDraw.Draw(protected)
    if closed:
        draw.polygon(points, fill=255 if mark.side == "outside" else 0)
    draw.line(points, fill=255, width=1)
    rng = np.random.default_rng(mark.seed)
    bristles = rng.integers(0, 256, max(4, width * 2), dtype=np.uint8)
    for (h, j), indexes in bins.items():
        l, t = h * tile, j * tile
        r, b = min(l + tile, image.width), min(t + tile, image.height)
        yy, xx = np.ogrid[t:b, l:r]
        best = np.full((b - t, r - l), np.inf)
        radius = np.zeros_like(best)
        allowed = np.zeros(best.shape, dtype=bool)
        for i in sorted(indexes):
            x, y = points[i]
            dx, dy = points[i + 1][0] - x, points[i + 1][1] - y
            a = xx - x
            c = yy - y
            progress = (a * dx + c * dy) / (dx * dx + dy * dy)
            f = progress.clip(0, 1)
            distance = (a - f * dx) ** 2 + (c - f * dy) ** 2
            closer = distance < best
            if not closer.any():
                continue
            best[closer] = distance[closer]
            radius[closer] = (
                width
                * (pressure[i] + f[closer] * (pressure[i + 1] - pressure[i]))
                / 100
            )
            if not closed:
                cross = dx * c - dy * a
                ok = cross > 0 if mark.side == "right" else cross < 0
                if i == 0:
                    ok &= progress >= 0
                if i == len(points) - 2:
                    ok &= progress <= 1
                allowed[closer] = ok[closer]
        valid = (
            (best <= radius**2)
            & (radius > 0)
            & (np.asarray(protected.crop((l, t, r, b))) == 0)
        )
        if not closed:
            valid &= allowed
        if not valid.any():
            continue
        d = np.sqrt(best[valid]) / radius[valid]
        alpha = np.full(d.shape, 255.0)
        if mark.brush == "wash":
            alpha = 145 * (1 - d * 0.92)
        elif mark.brush in ("dry", "gouache"):
            grain = bristles[np.rint(d * (len(bristles) - 1)).astype(int)]
            if mark.brush == "dry":
                alpha = np.where(grain > 85, grain, 0)
            else:
                alpha = 174 + grain.astype(float) * 0.31
        mask = np.zeros(best.shape, dtype=np.uint8)
        mask[valid] = np.rint(alpha * mark.opacity / 100)
        patch = Image.new("RGBA", (r - l, b - t), mark.color)
        patch.putalpha(Image.fromarray(mask))
        image.alpha_composite(patch, (l, t))
