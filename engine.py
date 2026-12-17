"""Stroke fitting and replay extracted from Atelier's inverse drawing experiment."""
import numpy as np
from PIL import Image, ImageDraw
from sweep import Sweep
N = 16
GRID = np.mgrid[-3:4, -3:4].reshape(2, 1, -1) / 3

def color(rgb):
    return bytes(np.clip(np.rint(rgb),0,255).astype("uint8")).hex()

def replay(plan):
    w,h = plan["size"]
    if not (type(w) is int and type(h) is int and 1 <= w <= 1024 and 1 <= h <= 1024):
        raise ValueError("Image dimensions must be in 1..1024")
    if plan.get("contours") or len(plan["ops"]) > 512:
        raise ValueError("Only up to 512 sweep strokes are supported")
    image = Image.new("RGBA", (w,h), plan["base"])
    for record in plan["ops"]:
        mark = Sweep.model_validate(record)
        item = mark.tile(image.size)
        if item:
            image.alpha_composite(item[1], item[0])
    return image.convert("RGB")

def generate(target, cur, rng, scale, rich=True):
    h, w = target.shape[:2]
    err = np.abs(target - cur).mean(2)
    if not err.any():
        return [], None
    prob = err.ravel() ** 2
    y, x = np.divmod(rng.choice(prob.size, N, p=prob / prob.sum()), w)
    radius = scale * rng.uniform(0.32, 1.6, (N, 1))

    def sample(x, y):
        return np.rint(x).astype(int).clip(0, w - 1), np.rint(y).astype(int).clip(
            0, h - 1
        )

    xx, yy = sample(x[:, None] + GRID[1] * radius, y[:, None] + GRID[0] * radius)
    patch = target[yy, xx]
    delta = np.abs(patch - target[y, x][:, None]).mean(2)
    weights = np.exp(-delta / rng.uniform(6, 26, (N, 1))) * (err[yy, xx] + 3)
    weights /= weights.sum(1, keepdims=True)

    def avg(v):
        return (v * weights).sum(1, keepdims=True)

    cx, cy = avg(xx), avg(yy)
    dx, dy = xx - cx, yy - cy
    angle = 0.5 * np.arctan2(2 * avg(dx * dy), avg(dx * dx - dy * dy))
    c, s = np.cos(angle), np.sin(angle)
    u, v = c * dx + s * dy, c * dy - s * dx
    factor = rng.uniform(1.25, 2.15, (N, 1))
    a = np.maximum(1, np.sqrt(avg(u * u)) * factor)
    b = np.maximum(0.7, np.sqrt(avg(v * v)) * factor)
    leaf = (np.arange(N)[:, None] % 2 == 1) & rich
    z = (u / a) ** 2
    k = np.where(leaf, (avg(z * v) / (avg(z * z) + 0.01)).clip(-b, b), 0)
    # Probe 35 locations in local coordinates; no full candidate raster here.
    uu, vv = np.meshgrid(np.linspace(-0.86, 0.86, 7), np.linspace(-0.81, 0.81, 5))
    uu, vv = uu.ravel(), vv.ravel()
    vf = vv * b * np.where(leaf, 1 - uu**2, np.sqrt(1 - uu**2)) + k * uu**2
    xx, yy = sample(cx + a * uu * c - vf * s, cy + a * uu * s + vf * c)
    rgb = target[yy, xx]
    mean = rgb.mean(1)
    slope = (rgb * uu[None, :, None]).sum(1) / (uu @ uu)
    pred = (mean[:, None] + slope[:, None] * uu[None, :, None]).clip(0, 255)
    old = err[yy, xx]
    new = np.abs(pred - rgb).mean(2)
    gain = old - new
    area = (a * b * np.where(leaf, 8 / 3, np.pi)).ravel()
    proxy = gain.mean(1) * area
    features = np.column_stack(
        [
            np.arcsinh(proxy / 200),
            np.log(area),
            b / a,
            leaf,
            k / b,
            old.mean(1) / 100,
            new.mean(1) / 100,
            gain.std(1) / 100,
            (gain > 0).mean(1),
            err[y, x] / 100,
            np.abs(slope).mean(1) / 100,
            np.log1p(old.sum(1)),
            (weights**2).sum(1),
        ]
    )
    ops = [
        Sweep(
            kind="leaf" if leaf[i, 0] else "oval",
            x=cx[i, 0],
            y=cy[i, 0],
            angle=angle[i, 0],
            length=2 * a[i, 0],
            width=2 * b[i, 0],
            bend=k[i, 0],
            start="#" + color(mean[i] - slope[i]),
            end="#" + color(mean[i] + slope[i]),
        )
        for i in range(N)
    ]
    return ops, features

def rollout(im, steps, seed, mode):
    if mode not in ('proxy','all') or not 1 <= steps <= 512:
        raise ValueError('Use proxy or all with a budget between 1 and 512')
    data = np.asarray(im, dtype=np.int32)
    base = "#" + color(np.median(data, axis=(0, 1)))
    plan = {"size": list(im.size), "base": base, "ops": []}
    cur = np.array(replay(plan))
    trials = 0
    rng = np.random.default_rng(seed)
    for step in range(steps):
        ops, features = generate(
            data, cur, rng, min(im.size) * 0.29 * 0.09 ** (step / steps)
        )
        if not ops:
            break
        indices = np.arange(N)
        if mode == "proxy":
            indices = np.argsort(-features[:, 0])[:4]
        best = 0
        for i in indices:
            pos, tile = ops[i].tile(im.size)
            x, y = pos
            key = np.s_[y : y + tile.height, x : x + tile.width]
            old = cur[key]
            after = Image.fromarray(old)
            after.paste(tile, mask=tile.getchannel("A"))
            arr = np.asarray(after)
            gain = int(np.abs(data[key] - old).sum() - np.abs(data[key] - arr).sum())
            trials += 1
            if gain > best:
                best, section, result, choice = gain, key, arr, ops[i]
        if best:
            cur[section] = result
            plan["ops"].append(choice.model_dump())
    output = replay(plan)
    if not np.array_equal(cur, np.asarray(output)):
        raise ValueError("replay mismatch")
    return plan, output, trials

def synthetic(seed):
    rng = np.random.default_rng(seed)
    rgb = lambda: tuple(map(int, rng.integers(0, 256, 3)))
    im = Image.new("RGB", (80, 80), rgb())
    pen = ImageDraw.Draw(im)
    for i in range(13):
        x, y = map(int, rng.integers(0, 66, 2))
        u, v = map(int, rng.integers(4, 34, 2))
        if i % 3 == 0:
            pen.ellipse((x, y, x + u, y + v), rgb())
        elif i % 3 == 1:
            pen.polygon([x, y, x + u, y + v, x - u, y + v], rgb())
        else:
            pen.line(
                [x, y, x + u, y + v, x + 2 * u, y - v],
                rgb(),
                width=int(rng.integers(1, 9)),
            )
    return im
