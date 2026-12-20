"""Automatic line-guided flats with signed source residual feedback."""

import json
from time import perf_counter

import cv2 as cv
import numpy as np
from flat_replay import project
from PIL import Image, ImageOps


def image(path):
    with Image.open(path) as src:
        rgba = ImageOps.exif_transpose(src).convert("RGBA")
        bg = Image.new("RGB", rgba.size, "white")
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg


def kernel(radius):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def regions(rgb, ink, wall, scale):
    # Closed lines restrict large cores. Recover narrow compartments separately.
    wall = cv.morphologyEx(wall.astype("uint8"), cv.MORPH_CLOSE, kernel(scale))
    dist = cv.distanceTransform(1 - wall, cv.DIST_L2, 5)
    markers = np.zeros(wall.shape, np.int32)
    last = 0
    for radius in [2.4 * scale, 0.9]:
        _n, labels, stats, _ = cv.connectedComponentsWithStats(
            (dist > radius).astype("uint8"), connectivity=4
        )
        valid = stats[:, cv.CC_STAT_AREA] >= max(5, round(5 * scale**2))
        valid[0] = False
        valid[labels[markers > 0]] = False
        lut = np.where(valid, np.cumsum(valid) + last, 0).astype("int32")
        markers += lut[labels]
        last += int(valid.sum())
    if not last:
        return np.zeros_like(markers)
    # Use gradients of the original and line contrast when growing seeds.
    guide = cv.GaussianBlur(rgb, (3, 3), 0).astype("f") * (1 - ink[:, :, None] * 0.65)
    cv.watershed(guide.astype("uint8"), markers)
    if markers.max() <= 0:
        return np.zeros_like(markers)
    missing = markers <= 0
    _, near = cv.distanceTransformWithLabels(
        missing.astype("uint8"), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    ids = np.zeros(near.max() + 1, "int32")
    ids[near[~missing]] = markers[~missing]
    markers[missing] = ids[near[missing]]
    return (
        np.unique(markers, return_inverse=True)[1].reshape(wall.shape).astype("int32")
    )


def representative(ids, ink, rgb):
    # Per-region robust interior colour, then downweight distant outliers.
    flat = ids.ravel()

    def mean(w):
        total = np.bincount(flat, w)
        return np.stack(
            [np.bincount(flat, w * c.ravel()) / total for c in rgb.transpose(2, 0, 1)],
            1,
        )

    w = 0.002 + (1 - ink.ravel()) ** 6
    colors = mean(w)
    for _ in range(3):
        residual = rgb.astype("f") - colors[ids]
        colors = mean(w / (1 + (residual**2).sum(2).ravel() / 1400))
    return colors.round().clip(0, 255).astype("uint8")


def boundaries(ids, res, scale):
    # Only trust steps measured inside one provisional fill. Reject slow ramps.
    field = cv.GaussianBlur(res.astype("f"), (0, 0), 0.8 * scale)
    err = np.linalg.norm(field, axis=2)
    wall = np.zeros(ids.shape, bool)
    for axis in (0, 1):
        a, b = [np.roll(field, d, axis) for d in (-2 * scale, 2 * scale)]
        step = np.linalg.norm(a - b, axis=2)
        valid = (np.roll(ids, 2 * scale, axis) == ids) & (
            np.roll(ids, -2 * scale, axis) == ids
        )
        peak = np.maximum(np.roll(err, 2 * scale, axis), np.roll(err, -2 * scale, axis))
        wall |= valid & (step > 58) & (peak > 50)
    wall[: 2 * scale] = wall[-2 * scale :] = False
    wall[:, : 2 * scale] = wall[:, -2 * scale :] = False
    return wall


def palette(colors, counts):
    lab = cv.cvtColor(colors[None].astype("f") / 255, cv.COLOR_RGB2Lab)[0]
    lab[:, 0] *= 0.66
    groups = []
    lut = np.zeros(len(colors), int)
    for index in np.argsort(-counts, kind="stable"):
        if groups:
            diff = np.linalg.norm(lab[groups] - lab[index], axis=1)
            j = diff.argmin()
            if diff[j] < 8:
                lut[index] = j
                continue
        lut[index] = len(groups)
        groups.append(int(index))
    return colors[groups], lut


def solve(rgb, ink):
    scale = max(1, round(min(ink.shape) / 900))
    wall = ink > 0.14
    first = regions(rgb, ink, wall, scale)
    guess = representative(first, ink, rgb)
    residual = rgb.astype("int16") - guess[first]
    extra = boundaries(first, residual, scale)
    ids = regions(rgb, ink, wall | extra, scale)
    colors = representative(ids, ink, rgb)
    counts = np.bincount(ids.ravel())
    swatches, choice = palette(colors, counts)
    return (
        ids,
        swatches,
        choice,
        {
            "initial_regions": len(guess),
            "residual_boundary_pixels": int((extra & ~wall).sum()),
        },
    )


def run(source, line, out):
    start = perf_counter()
    if out.exists():
        raise FileExistsError(out)
    src = image(source)
    if not 64 <= min(src.size) <= max(src.size) <= 4096:
        raise ValueError("Input dimensions must be 64..4096")
    if line:
        ref = image(line).convert("L")
        if abs(src.width * ref.height - src.height * ref.width) > max(src.size):
            raise ValueError("Aspect ratio mismatch")
        ref = ref.resize(src.size)
    else:
        from line_model import extract

        ref = extract(source, False).resize(src.size)
    rgb = np.asarray(src)
    ink = 1 - np.asarray(ref, dtype="f") / 255
    ids, swatches, choice, stats = solve(rgb, ink)
    if len(choice) > 65535:
        raise ValueError("Too many regions")
    out.mkdir()
    Image.fromarray(ids.astype("uint16")).save(out / "regions.png")
    ref.save(out / "line.png")
    recipe = {
        "palette": ["#{:02x}{:02x}{:02x}".format(*tuple(c)) for c in swatches],
        "fills": choice.tolist(),
    }
    (out / "fills.json").write_text(json.dumps(recipe, indent=2))
    base = project(out, out)
    if not np.array_equal(base, swatches[choice[ids]]):
        raise ValueError("Fill replay mismatch")
    signed = rgb.astype("int16") - base
    np.save(out / "residual.npy", signed, allow_pickle=False)
    Image.fromarray(np.uint8(np.clip(128 + signed, 0, 255))).save(out / "residual.png")
    stats.update(
        regions=len(choice),
        colors=len(swatches),
        size=src.size,
        seconds=round(perf_counter() - start, 2),
    )
    (out / "report.json").write_text(json.dumps(stats, indent=2))
    print(stats)
