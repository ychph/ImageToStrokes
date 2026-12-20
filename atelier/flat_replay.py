"""Replay indexed region fills with no neural model and no source RGB dependency."""

import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from layers import Layer, Stack
from PIL import Image, ImageChops, ImageColor
from scene import Node, Scene
from studio import Plan, Subject, Task


def flat(root, edits=None):
    recipe = json.loads((root / "fills.json").read_bytes())
    ids = np.asarray(Image.open(root / "regions.png"))
    if ids.ndim != 2 or ids.max() >= len(recipe["fills"]):
        raise ValueError("Invalid region map")
    colors = np.array([ImageColor.getrgb(c) for c in recipe["palette"]], dtype="uint8")
    assigned = colors[recipe["fills"]]
    for region, color in (edits or {}).items():
        if not 0 <= region < len(assigned):
            raise ValueError("Unknown region")
        assigned[region] = ImageColor.getrgb(color)
    return Image.fromarray(assigned[ids])


def project(root, out, edits=None):
    base = flat(root, edits)
    line = Image.open(root / "line.png").convert("L")
    if line.size != base.size:
        raise ValueError("Line image size mismatch")
    folder = out / "layers"
    folder.mkdir(parents=True)
    paper = Image.new("RGB", base.size, "white")
    paper.save(folder / "0.png")
    base.convert("RGBA").save(folder / "1.png")
    overlay = Image.new("RGBA", base.size, "black")
    overlay.putalpha(ImageChops.invert(line))
    overlay.save(folder / "2.png")
    names = ["底色", "提取线稿"]
    stack = Stack(
        paper="classic",
        layers=[
            Layer(id=i, name=name, medium="sealed") for i, name in enumerate(names, 1)
        ],
    )
    stack.publish(out)
    bounds = (0, 0, *base.size)
    tasks = [
        Task(
            phase="平涂",
            subject="全图",
            action=name,
            layer=name,
            check="检查边界与串色",
        )
        for name in names
    ]
    plan = Plan(
        origin="inferred",
        title="自动铺底色",
        intention="按区域推测底色",
        reserve="光影另存",
        width=base.width,
        height=base.height,
        subjects=[Subject(name="全图", role="插画", box=bounds)],
        tasks=tasks,
    )
    (out / "plan.json").write_text(plan.model_dump_json(indent=2), "utf8")
    scene = Scene(
        nodes=[
            Node(id=name, name=name, layers=[name], steps=[i])
            for i, name in enumerate(names, 1)
        ]
    ).check(out)
    (out / "scene.json").write_text(scene.model_dump_json(indent=2), "utf8")
    base.save(out / "flat.png")
    preview = Stack.read(out).composite(out)
    preview.save(out / "preview.png")
    (out / "flat.ora").write_bytes(stack.ora(out))
    with (
        ZipFile(out / "flat.ora") as z,
        Image.open(BytesIO(z.read("mergedimage.png"))) as merged,
    ):
        if ImageChops.difference(merged.convert("RGB"), preview).getbbox():
            raise ValueError("ORA mismatch")
    return np.asarray(base)
