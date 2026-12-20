"""Non-destructive single-operation review of a residual_loop project."""

import hashlib
import json

import numpy as np
from paint_ops import (
    apply_line_op_array,
    dab,
    export,
    is_line_op,
    line_mask,
    over,
    replay,
    stage_blend,
)
from PIL import Image, ImageChops


def selected(levels, disabled):
    total = sum(map(len, levels))
    if any(type(i) is not int or not 1 <= i <= total for i in disabled):
        raise ValueError("Unknown operation number")
    order = iter(range(1, total + 1))
    return [[op for op in stage if next(order) not in disabled] for stage in levels]


def read(root):
    levels = json.loads((root / "operations.json").read_bytes())
    base = Image.open(root / "layers/1.png").convert("RGB")
    src_line = root / "line_source.png"
    line_path = (
        src_line if src_line.is_file() else root / f"layers/{len(levels) + 2}.png"
    )
    line = Image.open(line_path).convert("RGBA")
    ids = np.asarray(Image.open(root / "regions.png"))
    return levels, base, line, ids


def patches(levels, base, ids):
    out = []
    for group in levels:
        row = []
        for op in group:
            if is_line_op(op):
                box, m = line_mask(base.size, op, ids)
                row.append((box, {"op": op, "m": m}))
            else:
                row.append(dab(base.size, op, ids))
        out.append(row)
    return out


def trial(base, line, stamps, box, disabled, blends=None):
    # Recompose every overlapping layer in order, restricted to the changed area.
    l, t, r, b = box
    result = base.crop(box)
    line_ops = []
    k = 0
    for s, group in enumerate(stamps):
        blend = blends[s] if blends is not None else "normal"
        layer = None
        for (x, y, u, v), patch in group:
            k += 1
            if k in disabled or x >= r or u <= l or y >= b or v <= t:
                continue
            if isinstance(patch, dict):
                line_ops.append(((x, y, u, v), patch))
                continue
            if layer is None:
                layer = Image.new("RGBA", result.size)
            area = max(l, x) - x, max(t, y) - y, min(r, u) - x, min(b, v) - y
            layer.alpha_composite(patch.crop(area), (max(0, x - l), max(0, y - t)))
        if layer is not None:
            result = over(result, layer, blend)
    line_crop = line.crop(box)
    if line_ops:
        arr = np.asarray(line_crop, dtype=np.uint8).copy()
        for (x, y, u, v), info in line_ops:
            x0, y0 = max(l, x), max(t, y)
            x1, y1 = min(r, u), min(b, v)
            m = info["m"]
            if not np.isscalar(m):
                m = m[y0 - y : y1 - y, x0 - x : x1 - x]
            apply_line_op_array(arr[y0 - t : y1 - t, x0 - l : x1 - l], info["op"], m)
        line_crop = Image.fromarray(arr)
    return over(result, line_crop)


def audit(root, *, undo_out=None):
    """Without undo_out, each trial starts from the original canvas."""
    disabled = set()
    levels, base, line, ids = read(root)
    current = Image.open(root / "preview.png").convert("RGB")
    if ImageChops.difference(current, replay(base, line, ids, levels)).getbbox():
        raise ValueError("Preview is stale")
    ref = np.asarray(current, dtype="int32") + np.load(
        root / "residual.npy", allow_pickle=False
    )
    info = json.loads((root / "report.json").read_bytes())
    if (
        ref.min() < 0
        or ref.max() > 255
        or hashlib.sha256(ref.astype("uint8").tobytes()).hexdigest()
        != info["source_hash"]
    ):
        raise ValueError("Reference mismatch")
    stamps = patches(levels, base, ids)
    blends = [stage_blend(g) for g in levels]
    line_bbox = line.getbbox()
    rows = []
    for group in stamps:
        for box, patch in group:
            i = len(rows) + 1
            if isinstance(patch, dict):
                if line_bbox is None:
                    small = None
                else:
                    l = max(box[0], line_bbox[0])
                    t = max(box[1], line_bbox[1])
                    r = min(box[2], line_bbox[2])
                    b = min(box[3], line_bbox[3])
                    small = (l, t, r, b) if r > l and b > t else None
            else:
                bbox = patch.getbbox()
                small = (
                    (
                        box[0] + bbox[0],
                        box[1] + bbox[1],
                        box[0] + bbox[2],
                        box[1] + bbox[3],
                    )
                    if bbox is not None
                    else None
                )
            if small is None:
                row = {
                    "id": i,
                    "changed_pixels": 0,
                    "delta_absolute": 0,
                    "delta_squared": 0,
                }
                if undo_out is not None:
                    row["undo"] = False
                rows.append(row)
                continue
            l, t, r, b = small
            old = np.asarray(current.crop(small)) - ref[t:b, l:r]
            candidate = trial(base, line, stamps, small, disabled | {i}, blends=blends)
            new = np.asarray(candidate) - ref[t:b, l:r]
            rows.append(
                {
                    "id": i,
                    "changed_pixels": int(np.any(old != new, 2).sum()),
                    "delta_absolute": int((abs(new) - abs(old)).sum()),
                    "delta_squared": int((new**2 - old**2).sum()),
                }
            )
            if undo_out is not None:
                row = rows[-1]
                row["undo"] = row["delta_absolute"] < 0 and row["delta_squared"] < 0
                if row["undo"]:
                    current.paste(candidate, small)
                    disabled.add(i)
    if undo_out is not None:
        variant(root, undo_out, disabled, expected=current)
        signed = ref.astype("int16") - np.asarray(current)
        np.save(undo_out / "residual.npy", signed, allow_pickle=False)
        report = {
            "source_hash": info["source_hash"],
            "stage": "undo",
            "after_depth": len(levels),
            "order": "forward",
            "disabled": sorted(disabled),
            "trials": rows,
            "mae": float(abs(signed).mean()),
        }
        (undo_out / "report.json").write_text(json.dumps(report, indent=2))
    return rows


def variant(root, out, disabled, expected=None):
    levels, base, line, ids = read(root)
    active = selected(levels, disabled)
    out.mkdir()
    export(out, base, line, ids, active, expected=expected)
    (out / "regions.png").write_bytes((root / "regions.png").read_bytes())
    (out / "operations.json").write_text(json.dumps(active, indent=2))
    (out / "selection.json").write_text(
        json.dumps({"parent": root.name, "disabled": sorted(disabled)})
    )
