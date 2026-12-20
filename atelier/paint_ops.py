"""Shared paint/line primitives, composition, metrics, export, and project verification."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageChops

SHADING_KINDS = ("soft", "radial", "ramp", "elongated")


def bounds(size, op):
    x, y, r = op["x"], op["y"], op["radius"]
    return (
        max(0, x - r),
        max(0, y - r),
        min(size[0], x + r + 1),
        min(size[1], y + r + 1),
    )


def weight(x, y, op, ids):
    dx = (x - op["x"]) / op["radius"]
    dy = (y - op["y"]) / op["radius"]
    f = np.maximum(0, 1 - dx * dx - dy * dy)
    kind = op["kind"]
    if kind == "elongated":
        theta = op["angle"] * np.pi / 16
        across = -dx * np.sin(theta) + dy * np.cos(theta)
        f = np.maximum(0, f - (op["aspect"] ** 2 - 1) * across**2) ** 2
    elif kind == "soft":
        f = f * f
    elif kind == "radial":
        f = 1 - np.sqrt(1 - f)
    elif kind == "ramp":
        t = op["angle"] * np.pi / 4
        f = f * (1 + dx * np.cos(t) + dy * np.sin(t)) * 0.84
    else:
        raise ValueError("Unknown gradient")
    if op["region"] is not None:
        f = f * (ids == op["region"])
    return np.clip(f, 0, 1)


def op_params(op):
    """Return scalar parameter count used for complexity-adjusted scoring."""
    kind = op["kind"]
    region_extra = 1 if op.get("region") is not None else 0
    fixed = {"curve": 11, "taper_curve": 15}
    if kind in fixed:
        base = fixed[kind]
    elif kind == "shape":
        base = 2 * len(op["points"]) + 5 + (1 if op.get("smooth") else 0)
    elif kind == "line_tint":
        if op["shape"] == "global":
            return 4
        return 9 if op["shape"] in ("ramp", "elongated") else 8
    elif kind == "line_fade":
        if op["shape"] == "global":
            return 1
        return 6 if op["shape"] in ("ramp", "elongated") else 5
    else:
        if kind in ("soft", "radial"):
            base = 7 + region_extra
        elif kind == "ramp":
            base = 8 + region_extra
        elif kind == "elongated":
            base = 9 + region_extra
        elif kind == "bristle_dab":
            base = 11 + region_extra
        else:
            raise ValueError(f"Unknown op kind: {kind}")
    return base + (1 if op.get("blend", "normal") != "normal" else 0)


def expert_family(op):
    kind = op["kind"]
    if kind in SHADING_KINDS:
        return "shading"
    if kind == "shape":
        return "hard_shape"
    return kind


def is_line_op(op):
    return op["kind"] in ("line_tint", "line_fade")


def line_mask(size, op, ids):
    if op["shape"] == "global":
        return (0, 0, size[0], size[1]), float(op["alpha"] / 255.0)
    l, t, r, b = box = bounds(size, op)
    if r <= l or b <= t:
        return (l, t, l, t), np.zeros((0, 0), dtype=np.float32)
    w = weight(
        np.arange(l, r, dtype="f")[None, :],
        np.arange(t, b, dtype="f")[:, None],
        {**op, "kind": op["shape"]},
        ids[t:b, l:r],
    )
    m = np.clip(w * (op["alpha"] / 255.0), 0.0, 1.0).astype(np.float32)
    return box, m


def apply_line_op_array(arr, op, m):
    if op["kind"] == "line_tint":
        rgb = np.asarray(op["rgb"], dtype=np.float32)
        mf = m if np.isscalar(m) else m[:, :, None]
        arr[:, :, :3] = (
            np.rint(arr[:, :, :3].astype(np.float32) * (1.0 - mf) + rgb * mf)
            .clip(0, 255)
            .astype(np.uint8)
        )
    elif op["kind"] == "line_fade":
        arr[:, :, 3] = (
            np.rint(arr[:, :, 3].astype(np.float32) * (1.0 - m))
            .clip(0, 255)
            .astype(np.uint8)
        )
    else:
        raise ValueError("Unknown line op")


def apply_line_op(line, op, ids):
    box, m = line_mask(line.size, op, ids)
    l, t, r, b = box
    if r <= l or b <= t:
        return line.copy()
    out = line.copy()
    arr = np.asarray(out.crop(box), dtype=np.uint8).copy()
    apply_line_op_array(arr, op, m)
    out.paste(Image.fromarray(arr), box)
    return out


def _dab_taper_curve(size, op, _ids):
    pts = np.asarray(op["points"], float)
    widths = np.maximum(0.25, np.asarray(op["widths"], float))
    alphas = np.clip(np.asarray(op["alphas"], float), 0, 255)
    margin = int(np.ceil(float(widths.max()) * 0.5)) + 2
    l, t = np.maximum(0, np.floor(pts.min(0)).astype(int) - margin).tolist()
    r, b = np.minimum(size, np.ceil(pts.max(0)).astype(int) + margin + 1).tolist()
    if r <= l or b <= t:
        return (l, t, l, t), Image.new("RGBA", (0, 0))
    arc_len = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    steps = max(8, min(32, int(np.ceil(arc_len / 2.5)) + 1))
    u = np.linspace(0.0, 1.0, steps)[:, None]
    xy = (1 - u) ** 2 * pts[0] + 2 * (1 - u) * u * pts[1] + u**2 * pts[2]
    u1 = u[:, 0]
    wu = np.maximum(
        0.25,
        (1 - u1) ** 2 * widths[0] + 2 * (1 - u1) * u1 * widths[1] + u1**2 * widths[2],
    )
    au = np.clip(
        (1 - u1) ** 2 * alphas[0] + 2 * (1 - u1) * u1 * alphas[1] + u1**2 * alphas[2],
        0,
        255,
    )
    bw, bh = r - l, b - t
    mask = np.zeros((bh, bw), dtype=np.float32)
    gx_full = np.arange(bw, dtype=np.float32)
    gy_full = np.arange(bh, dtype=np.float32)

    xy_loc = xy.astype(np.float32) - np.array([l, t], dtype=np.float32)
    p0 = xy_loc[:-1]
    p1 = xy_loc[1:]
    r0_arr = (0.5 * wu[:-1]).astype(np.float32)
    r1_arr = (0.5 * wu[1:]).astype(np.float32)
    a0_arr = au[:-1].astype(np.float32)
    a1_arr = au[1:].astype(np.float32)
    rmax_arr = np.maximum(r0_arr, r1_arr) + 1.5

    n_seg = len(p0)
    chunk = 16 if bw * bh <= 16384 else 4
    for c0 in range(0, n_seg, chunk):
        c1 = min(n_seg, c0 + chunk)
        c_rmax = float(rmax_arr[c0:c1].max())
        xs_c = np.concatenate([p0[c0:c1, 0], p1[c0:c1, 0]])
        ys_c = np.concatenate([p0[c0:c1, 1], p1[c0:c1, 1]])
        x_lo = max(0, int(np.floor(float(xs_c.min()) - c_rmax)))
        x_hi = min(bw, int(np.ceil(float(xs_c.max()) + c_rmax)) + 1)
        y_lo = max(0, int(np.floor(float(ys_c.min()) - c_rmax)))
        y_hi = min(bh, int(np.ceil(float(ys_c.max()) + c_rmax)) + 1)
        if x_hi <= x_lo or y_hi <= y_lo:
            continue
        gx = gx_full[x_lo:x_hi][None, None, :]
        gy = gy_full[y_lo:y_hi][None, :, None]
        x0 = p0[c0:c1, 0][:, None, None]
        y0 = p0[c0:c1, 1][:, None, None]
        dx = (p1[c0:c1, 0] - p0[c0:c1, 0])[:, None, None]
        dy = (p1[c0:c1, 1] - p0[c0:c1, 1])[:, None, None]
        seg2 = dx * dx + dy * dy
        proj = (gx - x0) * dx + (gy - y0) * dy
        s = np.where(seg2 > 1e-6, np.clip(proj / np.maximum(seg2, 1e-6), 0.0, 1.0), 0.0)
        dist = np.hypot(gx - (x0 + s * dx), gy - (y0 + s * dy))
        r0 = r0_arr[c0:c1][:, None, None]
        r1 = r1_arr[c0:c1][:, None, None]
        rad = r0 + s * (r1 - r0)
        a0 = a0_arr[c0:c1][:, None, None]
        a1 = a1_arr[c0:c1][:, None, None]
        alp = a0 + s * (a1 - a0)
        cov = np.clip(rad + 0.5 - dist, 0.0, 1.0) * alp
        chunk_max = cov.max(axis=0)
        sub = mask[y_lo:y_hi, x_lo:x_hi]
        np.maximum(sub, chunk_max, out=sub)

    patch = Image.new("RGBA", (bw, bh), tuple(op["rgb"]))
    patch.putalpha(Image.fromarray(np.uint8(np.rint(np.clip(mask, 0, 255)))))
    return (l, t, r, b), patch


def _dab_curve(size, op, _ids):
    from PIL import ImageDraw

    pts = np.asarray(op["points"], float)
    width = op["width"]
    margin = int(np.ceil(width)) + 2
    l, t = np.maximum(0, np.floor(pts.min(0)).astype(int) - margin).tolist()
    r, b = np.minimum(size, np.ceil(pts.max(0)).astype(int) + margin + 1).tolist()
    k = 4
    mask = Image.new("L", ((r - l) * k, (b - t) * k))
    pen = ImageDraw.Draw(mask)
    u = np.linspace(
        0, 1, max(8, int(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) + 1)
    )[:, None]
    xy = (1 - u) ** 2 * pts[0] + 2 * (1 - u) * u * pts[1] + u**2 * pts[2]
    path = np.rint((xy - [l, t] + 0.5) * k - 0.5).astype(int).tolist()
    d = max(1, round(width * k))
    pen.line([tuple(pt) for pt in path], fill=op["alpha"], width=d, joint="curve")
    for x, y in (path[0], path[-1]):
        pen.ellipse(
            (x - d // 2, y - d // 2, x + (d - 1) // 2, y + (d - 1) // 2),
            fill=op["alpha"],
        )
    patch = Image.new("RGBA", (r - l, b - t), tuple(op["rgb"]))
    patch.putalpha(mask.resize(patch.size, Image.Resampling.BOX))
    return (l, t, r, b), patch


def _dab_bristle_dab(size, op, ids):
    hl = max(1.0, 0.5 * float(op["length"]))
    hw = max(0.75, 0.5 * float(op["width"]))
    margin = int(np.ceil(np.hypot(hl, hw))) + 3
    l = max(0, int(np.floor(op["x"])) - margin)
    t = max(0, int(np.floor(op["y"])) - margin)
    r = min(size[0], int(np.ceil(op["x"])) + margin + 1)
    b = min(size[1], int(np.ceil(op["y"])) + margin + 1)
    if r <= l or b <= t:
        return (l, t, l, t), Image.new("RGBA", (0, 0))
    dx = np.arange(l, r, dtype=np.float32)[None, :] - float(op["x"])
    dy = np.arange(t, b, dtype=np.float32)[:, None] - float(op["y"])
    theta = np.deg2rad(float(op["angle"]))
    c_th, s_th = float(np.cos(theta)), float(np.sin(theta))
    u = (dx * c_th + dy * s_th) / hl
    v = (-dx * s_th + dy * c_th) / hw
    d_shape = (np.abs(u) ** 3.0 + np.abs(v) ** 2.4) ** (1.0 / 2.6)
    edge = np.clip((1.0 - d_shape) * min(hl, hw) * 0.9 + 0.5, 0.0, 1.0)
    rough = float(op.get("rough", 0.0))
    if rough > 0.0:
        seed = int(op.get("seed", 0))
        phase = seed * 1.37
        freq = max(3.0, min(14.0, hw * 1.1))
        ridges = (
            0.5
            + 0.30 * np.sin(v * freq * np.pi + phase)
            + 0.20 * np.cos(v * freq * 1.73 * np.pi - phase * 0.7)
        )
        end_break = np.clip(1.0 - 0.45 * (u * u) * rough, 0.25, 1.0)
        tex = (1.0 - rough) + rough * np.clip(ridges * end_break * 1.25, 0.0, 1.0)
        a = edge * tex
    else:
        a = edge
    if op.get("region") is not None and ids is not None:
        a = a * (ids[t:b, l:r] == op["region"])
    patch = Image.new("RGBA", (r - l, b - t), tuple(op["rgb"]))
    patch.putalpha(
        Image.fromarray(np.uint8(np.rint(np.clip(a, 0.0, 1.0) * op["alpha"])))
    )
    return (l, t, r, b), patch


def _catmull_rom_closed(pts, steps=6):
    arr = np.asarray(pts, dtype=np.float32)
    n = len(arr)
    if n < 3:
        return pts
    p0 = np.roll(arr, 1, axis=0)
    p1 = arr
    p2 = np.roll(arr, -1, axis=0)
    p3 = np.roll(arr, -2, axis=0)
    t = np.linspace(0.0, 1.0, steps, endpoint=False, dtype=np.float32)[:, None, None]
    t2 = t * t
    t3 = t2 * t
    curve = 0.5 * (
        (2.0 * p1[None])
        + (-p0 + p2)[None] * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3)[None] * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3)[None] * t3
    )
    # Reorder (steps, n, 2) -> (n * steps, 2)
    return curve.transpose(1, 0, 2).reshape(-1, 2).tolist()


def _dab_shape(size, op, _ids):
    from PIL import ImageDraw, ImageFilter

    pts = op["points"]
    if op.get("smooth") and len(pts) >= 3:
        pts = _catmull_rom_closed(pts, steps=6)
    feather = float(op["feather"])
    margin = int(np.ceil(3.0 * feather)) + 2
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    l = max(0, int(np.floor(min(xs))) - margin)
    t = max(0, int(np.floor(min(ys))) - margin)
    r = min(size[0], int(np.ceil(max(xs))) + margin + 1)
    b = min(size[1], int(np.ceil(max(ys))) + margin + 1)
    if r <= l or b <= t:
        return (l, t, l, t), Image.new("RGBA", (0, 0))
    mask = Image.new("L", (r - l, b - t))
    ImageDraw.Draw(mask).polygon(
        [(float(x) - l, float(y) - t) for x, y in pts], fill=op["alpha"]
    )
    if feather > 0.0:
        mask = mask.filter(ImageFilter.GaussianBlur(feather))
    patch = Image.new("RGBA", mask.size, tuple(op["rgb"]))
    patch.putalpha(mask)
    return (l, t, r, b), patch


def _dab_shading(size, op, ids):
    l, t, r, b = box = bounds(size, op)
    a = weight(
        np.arange(l, r, dtype="f")[None, :],
        np.arange(t, b, dtype="f")[:, None],
        op,
        ids[t:b, l:r],
    )
    patch = Image.new("RGBA", (r - l, b - t), tuple(op["rgb"]))
    patch.putalpha(Image.fromarray(np.uint8(np.rint(a * op["alpha"]))))
    return box, patch


_DAB_RENDERERS = {
    "taper_curve": _dab_taper_curve,
    "curve": _dab_curve,
    "bristle_dab": _dab_bristle_dab,
    "shape": _dab_shape,
    **{k: _dab_shading for k in SHADING_KINDS},
}


def dab(size, op, ids):
    renderer = _DAB_RENDERERS.get(op["kind"])
    if renderer is None:
        raise ValueError(f"Unknown op kind: {op['kind']}")
    box, patch = renderer(size, op, ids)
    if (
        op.get("region") is not None
        and ids is not None
        and op["kind"] not in (*SHADING_KINDS, "bristle_dab")
        and box[2] > box[0]
        and box[3] > box[1]
    ):
        l, t, r, b = box
        a = np.asarray(patch.getchannel("A"), dtype=np.float32) * (
            ids[t:b, l:r] == op["region"]
        )
        patch = patch.copy()
        patch.putalpha(Image.fromarray(np.uint8(np.rint(a))))
    return box, patch


def stage_blend(group):
    blends = {op.get("blend", "normal") for op in group if not is_line_op(op)}
    if not blends:
        return "normal"
    if len(blends) > 1:
        raise ValueError(f"Mixed blend modes in one stage: {blends}")
    blend = next(iter(blends))
    if blend not in ("normal", "multiply", "screen"):
        raise ValueError(f"Unknown blend mode: {blend}")
    return blend


def over(base, layer, blend="normal"):
    result = base.copy()
    alpha = layer.getchannel("A")
    if blend == "normal":
        result.paste(layer, mask=alpha)
        return result
    box = alpha.getbbox()
    if not box:
        return result
    color = layer.crop(box).convert("RGB")
    if blend == "multiply":
        color = ImageChops.multiply(result.crop(box), color)
    elif blend == "screen":
        color = ImageChops.screen(result.crop(box), color)
    else:
        raise ValueError(f"Unknown blend mode: {blend}")
    result.paste(color, box, alpha.crop(box))
    return result


def replay(base, line, ids, levels, save=None):
    image = base
    current_line = line.copy()
    for i, ops in enumerate(levels):
        layer = Image.new("RGBA", base.size)
        has_paint = False
        for op in ops:
            if is_line_op(op):
                current_line = apply_line_op(current_line, op, ids)
            else:
                has_paint = True
                box, patch = dab(base.size, op, ids)
                layer.alpha_composite(patch, box[:2])
        if save is not None:
            layer.save(save / f"{i + 2}.png")
        if has_paint:
            image = over(image, layer, stage_blend(ops))
    if save is not None:
        current_line.save(save / f"{len(levels) + 2}.png")
    return over(image, current_line)


def small(im, size):
    import cv2 as cv

    return cv.resize(np.asarray(im), size, interpolation=cv.INTER_AREA).astype("f")


def blurred(a, sigma):
    import cv2 as cv

    return cv.GaussianBlur(a, (0, 0), max(0.5, sigma))


def scores(target, view):
    import cv2 as cv

    d = target.astype("f") - np.asarray(view)
    h, w = d.shape[:2]
    low = blurred(
        cv.resize(d, (max(1, w // 4), max(1, h // 4)), interpolation=cv.INTER_AREA),
        min(h, w) / 256,
    )
    return {
        "mae": float(abs(d).mean()),
        "rmse": float(np.sqrt((d * d).mean())),
        "low_rmse": float(np.sqrt((low * low).mean())),
    }


def local_metrics(old, new):
    """Measure local pixel regression fraction and L1 harm-to-gain ratio."""
    changed = np.any(old != new, axis=2)
    changed_n = int(changed.sum())
    if changed_n == 0:
        return 0.0, 0.0
    diff = np.abs(new).sum(axis=2) - np.abs(old).sum(axis=2)
    pos = diff > 0
    worsened_frac = float((pos & changed).sum() / changed_n)
    gain_l1 = float(-diff[diff < 0].sum())
    harm_l1 = float(diff[pos].sum())
    harm_ratio = harm_l1 / max(1.0, gain_l1)
    return worsened_frac, harm_ratio


def layer_group(i, group):
    blend = stage_blend(group)
    paint_ops = [op for op in group if not is_line_op(op)]
    is_focus = bool(paint_ops) and all(op.get("focus") for op in paint_ops)
    is_review = bool(paint_ops) and all(op.get("review") for op in paint_ops)
    if is_focus and blend == "screen":
        return "高光打光"
    if is_focus:
        return "局部精修"
    if blend == "multiply":
        return "阴影层"
    if blend == "screen":
        return "高光打光"
    if is_review:
        return "全局回顾"
    if not paint_ops and any(is_line_op(op) for op in group):
        return "线稿"
    return "色块塑形"


def _layer_name(i, group):
    blend = stage_blend(group)
    paint_ops = [op for op in group if not is_line_op(op)]
    is_focus = bool(paint_ops) and all(op.get("focus") for op in paint_ops)
    is_review = bool(paint_ops) and all(op.get("review") for op in paint_ops)
    if is_focus and blend == "screen":
        return f"分区点睛高光 {i + 1:02d}"
    if is_focus:
        return f"分区精修 {i + 1:02d}"
    if is_review:
        return f"全局回顾 {i + 1:02d}"
    if blend == "multiply":
        return f"正片叠底阴影 {i + 1:02d}"
    if blend == "screen":
        return f"滤色高光 {i + 1:02d}"
    kinds = {op["kind"] for op in group}
    shading = set(SHADING_KINDS)
    non_shading = kinds - shading
    has_line = any(is_line_op(op) for op in group)
    has_paint = bool(paint_ops)
    if (
        "bristle_dab" in kinds
        or (has_line and has_paint)
        or len(non_shading) > 1
        or (bool(kinds & shading) and bool(non_shading))
    ):
        return f"专家混合 {i + 1:02d}"
    if has_line:
        return f"线稿修正 {i + 1:02d}"
    if "taper_curve" in kinds:
        return f"变宽曲线 {i + 1:02d}"
    if "curve" in kinds:
        return f"曲线 {i + 1:02d}"
    if "shape" in kinds:
        return f"细节 {i + 1:02d}"
    return f"明暗 {i + 1:02d}"


def export(out, base, line, ids, levels, expected=None):
    from layers import Layer, Stack
    from scene import Node, Scene
    from studio import Plan, Subject, Task

    folder = out / "layers"
    folder.mkdir()
    Image.new("RGB", base.size, "white").save(folder / "0.png")
    base.convert("RGBA").save(folder / "1.png")
    if any(is_line_op(op) for group in levels for op in group):
        line.save(out / "line_source.png")
    final = replay(base, line, ids, levels, folder)
    if expected is not None and ImageChops.difference(final, expected).getbbox():
        raise ValueError("Replay mismatch")
    final.save(out / "preview.png")
    names = ["底色"] + [_layer_name(i, g) for i, g in enumerate(levels)] + ["提取线稿"]
    blends = ["normal"] + [stage_blend(g) for g in levels] + ["normal"]
    groups = ["底色色块"] + [layer_group(i, g) for i, g in enumerate(levels)] + ["线稿"]
    layers = [
        Layer(id=i, name=n, blend=b, group=g, medium="sealed")
        for i, (n, b, g) in enumerate(zip(names, blends, groups), 1)
    ]
    Stack(layers=layers, paper="classic").publish(out)
    plan = Plan(
        origin="inferred",
        title="多尺度明暗",
        intention="从大色调到局部明暗",
        reserve="保留原始线稿",
        width=base.width,
        height=base.height,
        subjects=[Subject(name="全图", role="插画", box=(0, 0, *base.size))],
        tasks=[
            Task(phase="逆向", subject="全图", action=n, layer=n, check="检查范围")
            for n in names
        ],
    )
    (out / "plan.json").write_text(plan.model_dump_json(indent=2), "utf8")
    scene = Scene(
        nodes=[
            Node(id=n, name=n, layers=[n], steps=[i]) for i, n in enumerate(names, 1)
        ]
    ).check(out)
    (out / "scene.json").write_text(scene.model_dump_json(indent=2), "utf8")
    stack = Stack.read(out)
    (out / "result.ora").write_bytes(stack.ora(out))
    with (
        ZipFile(out / "result.ora") as z,
        Image.open(BytesIO(z.read("mergedimage.png"))) as im,
    ):
        if ImageChops.difference(final, im.convert("RGB")).getbbox():
            raise ValueError("ORA mismatch")


def verify_project(project_dir, *, expected_hash=None):
    """Verify replay equivalence, ORA composite, and exact source residual hash."""
    project_dir = Path(project_dir)
    levels = json.loads((project_dir / "operations.json").read_bytes())
    base = Image.open(project_dir / "layers/1.png").convert("RGB")
    src_line = project_dir / "line_source.png"
    line_path = (
        src_line
        if src_line.is_file()
        else project_dir / f"layers/{len(levels) + 2}.png"
    )
    line = Image.open(line_path).convert("RGBA")
    ids = np.asarray(Image.open(project_dir / "regions.png"))

    preview = Image.open(project_dir / "preview.png").convert("RGB")
    replayed = replay(base, line, ids, levels)
    if ImageChops.difference(replayed, preview).getbbox():
        raise ValueError(f"Replay mismatch in {project_dir}")

    with (
        ZipFile(project_dir / "result.ora") as z,
        Image.open(BytesIO(z.read("mergedimage.png"))) as merged,
    ):
        if ImageChops.difference(preview, merged.convert("RGB")).getbbox():
            raise ValueError(f"ORA mismatch in {project_dir}")

    residual = np.load(project_dir / "residual.npy", allow_pickle=False)
    rec = np.asarray(preview, dtype="int32") + residual
    if rec.min() < 0 or rec.max() > 255:
        raise ValueError(f"Residual out of range in {project_dir}")

    digest = expected_hash
    if digest is None:
        for meta_name in ("detail.json", "report.json"):
            meta_path = project_dir / meta_name
            if meta_path.is_file():
                digest = json.loads(meta_path.read_bytes()).get("source_hash")
                if digest is not None:
                    break
    if digest is not None:
        actual = hashlib.sha256(rec.astype("uint8").tobytes()).hexdigest()
        if actual != digest:
            raise ValueError(f"Source hash mismatch in {project_dir}")

    return levels, preview, residual
