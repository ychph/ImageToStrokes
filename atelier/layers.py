"""Independent ink layers, non-destructive mixing and OpenRaster exchange."""

import hashlib
import io
import math
import os
import tempfile
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from paper import MARGIN, Medium, Paper, sheet
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter
from pydantic import BaseModel, ConfigDict, Field, model_validator

Coord = Annotated[int, Field(strict=True, ge=0, lt=4096)]
FloatCoord = Annotated[float, Field(ge=-4096.0, le=8192.0)]
ByteVal = Annotated[int, Field(ge=0, le=255)]


@contextmanager
def writing(root):
    with (root / ".layers.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


class Selection(BaseModel):
    """Inclusive pixel coordinates. The last operation affects only its footprint."""

    model_config = ConfigDict(extra="forbid")
    shape: Literal["rect", "ellipse", "lasso"]
    points: list[tuple[Coord, Coord]] = Field(min_length=2, max_length=512)
    feather: int = Field(default=0, strict=True, ge=0, le=128)
    action: Literal["hide", "keep", "restore"] = "hide"
    strength: int = Field(default=100, strict=True, ge=1, le=100)

    @model_validator(mode="after")
    def check_points(self):
        if self.shape == "lasso":
            if len(set(self.points)) < 3:
                raise ValueError("套索至少需要三个不同的点")
        elif len(self.points) != 2:
            raise ValueError("矩形或椭圆使用一对对角点")
        return self

    def coverage(self, size: tuple[int, int]) -> Image.Image:
        area = Image.new("L", size)
        pen = ImageDraw.Draw(area)
        xs, ys = zip(*self.points, strict=True)
        box = (min(xs), min(ys), max(xs), max(ys))
        if box[2] >= size[0] or box[3] >= size[1]:
            raise ValueError("选区超出画布")
        if self.shape == "lasso":
            pen.polygon(self.points, fill=255)
        elif self.shape == "ellipse":
            pen.ellipse(box, fill=255)
        else:
            pen.rectangle(box, fill=255)
        if self.feather:
            area = area.filter(ImageFilter.GaussianBlur(self.feather))
        return area


Edits = Annotated[list[Selection], Field(max_length=48)]


def local_mask(size: tuple[int, int], edits: list[Selection]) -> Image.Image:
    mask = Image.new("L", size, 255)
    for edit in edits:
        weight = edit.coverage(size)
        if edit.action == "keep":
            weight = ImageChops.invert(weight)
        if edit.strength < 100:
            weight = weight.point(lambda v, s=edit.strength: round(v * s / 100))
        mask.paste(255 if edit.action == "restore" else 0, (0, 0, *size), weight)
    return mask


class Transform(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    dx: int = Field(default=0, ge=-8192, le=8192)
    dy: int = Field(default=0, ge=-8192, le=8192)
    scale_x: int = Field(default=100, ge=1, le=800)
    scale_y: int = Field(default=100, ge=1, le=800)
    angle: int = Field(default=0, ge=-360, le=360)
    flip_x: bool = False
    flip_y: bool = False

    def apply(self, im: Image.Image, *, pivot_box=None) -> Image.Image:
        if self == Transform() or not (box := pivot_box or im.getbbox()):
            return im
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        theta = math.radians(self.angle)
        sx = (-100 if self.flip_x else 100) / self.scale_x
        sy = (-100 if self.flip_y else 100) / self.scale_y
        a, b = sx * math.cos(theta), sx * math.sin(theta)
        d, e = -sy * math.sin(theta), sy * math.cos(theta)
        x, y = cx + self.dx, cy + self.dy
        matrix = (a, b, cx - a * x - b * y, d, e, cy - d * x - e * y)
        return im.transform(
            im.size, Image.Transform.AFFINE, matrix, Image.Resampling.BICUBIC
        )


class Grade(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    brightness: int = Field(default=0, ge=-100, le=100)
    contrast: int = Field(default=0, ge=-100, le=100)
    saturation: int = Field(default=0, ge=-100, le=100)
    warmth: int = Field(default=0, ge=-100, le=100)
    region: Selection | None = None

    def apply(self, im: Image.Image) -> None:
        mask = self.region.coverage(im.size) if self.region else None
        box = mask.getbbox() if mask else im.getbbox()
        if not box:
            return
        rgb = im.crop(box).convert("RGB")
        for value, enhance in (
            (self.brightness, ImageEnhance.Brightness),
            (self.contrast, ImageEnhance.Contrast),
            (self.saturation, ImageEnhance.Color),
        ):
            if value:
                rgb = enhance(rgb).enhance(1 + value / 100)
        if self.warmth:
            rgb = rgb.point(
                [
                    max(0, min(255, v + delta))
                    for delta in (self.warmth, 0, -self.warmth)
                    for v in range(256)
                ]
            )
        alpha = im.getchannel("A").crop(box)
        rgb.putalpha(alpha)
        if mask:
            mask = mask.crop(box)
            if self.region.strength != 100:
                mask = mask.point(lambda v: round(v * self.region.strength / 100))
        im.paste(rgb, box, mask)


class Mark(BaseModel):
    model_config = ConfigDict(extra="forbid")
    points: list[tuple[Coord, Coord]] = Field(min_length=2, max_length=512)
    color: str = Field(pattern="^#[0-9A-Fa-f]{6}$")
    width: int = Field(default=3, strict=True, ge=1, le=128)
    fill: bool = False
    side: Literal["left", "right", "inside", "outside"] | None = None
    brush: Literal["plain", "round", "dry", "wash", "gouache"] = "plain"
    opacity: int = Field(default=100, strict=True, ge=1, le=100)
    seed: int = Field(default=1, strict=True, ge=0, le=2147483647)
    pressure: list[Annotated[int, Field(strict=True, ge=0, le=100)]] = Field(
        default_factory=list, max_length=512
    )

    @model_validator(mode="after")
    def brush_options(self):
        if self.side:
            if self.fill or len(set(self.points)) < (
                3 if self.side in ("inside", "outside") else 2
            ):
                raise ValueError("贴边画需要开放线或闭合轮廓，不能同时填充")
            if self.brush == "plain":
                self.brush = "round"
        if self.brush == "plain" and (self.pressure or self.opacity != 100):
            raise ValueError("压力和透明度请用 round、dry、wash 或 gouache")
        if self.brush != "plain" and self.fill:
            raise ValueError("填充多边形仅支持 plain")
        if self.pressure and (
            len(self.pressure) != len(self.points) or not any(self.pressure)
        ):
            raise ValueError("每个路径点需要一个压力值，且不能全部为零")
        return self


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    return (int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16))


class PaintOp(BaseModel):
    """Unified semantic paint/line operation backed by paint_ops primitives."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal[
        "soft",
        "radial",
        "ramp",
        "elongated",
        "bristle_dab",
        "shape",
        "curve",
        "taper_curve",
        "line_tint",
        "line_fade",
    ]
    color: str | None = Field(default=None, pattern="^#[0-9A-Fa-f]{6}$")
    rgb: tuple[ByteVal, ByteVal, ByteVal] | None = None
    opacity: int | None = Field(default=None, ge=0, le=100)
    alpha: ByteVal | None = None

    x: FloatCoord | None = None
    y: FloatCoord | None = None
    radius: float | None = Field(default=None, ge=1.0, le=4096.0)
    angle: float = Field(default=0.0, ge=-360.0, le=360.0)
    aspect: float = Field(default=2.0, gt=0.0, le=16.0)
    length: float | None = Field(default=None, gt=0.0, le=4096.0)
    width: float | None = Field(default=None, gt=0.0, le=512.0)
    rough: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int = Field(default=0, ge=0, le=2147483647)

    points: list[tuple[FloatCoord, FloatCoord]] | None = Field(
        default=None, max_length=512
    )
    smooth: bool = True
    feather: float = Field(default=0.0, ge=0.0, le=128.0)
    widths: tuple[float, float, float] | None = None
    alphas: tuple[float, float, float] | None = None
    shape: Literal["global", "soft", "radial", "ramp", "elongated"] = "global"

    clip_seed: tuple[Coord, Coord] | None = None
    clip_layer: str | None = Field(
        default=None, min_length=1, max_length=100, pattern=r"^[^\x00-\x1f]+$"
    )
    region: int | None = Field(default=None, ge=0)
    blend: Literal["normal", "multiply", "screen"] | None = None

    @model_validator(mode="after")
    def check_fields(self):
        if self.color is not None and self.rgb is not None:
            if _hex_to_rgb(self.color) != self.rgb:
                raise ValueError("color 与 rgb 颜色不一致")
        if self.kind != "line_fade" and self.color is None and self.rgb is None:
            raise ValueError("需要指定 color 或 rgb")
        if self.opacity is not None and self.alpha is not None:
            if round(self.opacity * 255 / 100) != self.alpha:
                raise ValueError("opacity 与 alpha 不一致")
        if self.clip_layer is not None and self.clip_seed is None:
            raise ValueError("指定 clip_layer 时需要同时提供 clip_seed")

        if self.kind in ("soft", "radial", "ramp", "elongated"):
            if self.x is None or self.y is None or self.radius is None:
                raise ValueError(f"{self.kind} 需要 x、y 和 radius")
        elif self.kind == "bristle_dab":
            if (
                self.x is None
                or self.y is None
                or self.length is None
                or self.width is None
            ):
                raise ValueError("bristle_dab 需要 x、y、length 和 width")
        elif self.kind == "shape":
            if not self.points or len(self.points) < 3:
                raise ValueError("shape 至少需要 3 个顶点")
        elif self.kind == "curve":
            if not self.points or len(self.points) != 3 or self.width is None:
                raise ValueError("curve 需要 3 个控制点和 width")
        elif self.kind == "taper_curve":
            if not self.points or len(self.points) != 3 or self.widths is None:
                raise ValueError("taper_curve 需要 3 个控制点和 widths")
            if any(w <= 0.0 or w > 512.0 for w in self.widths):
                raise ValueError("taper_curve widths 应在 (0, 512]")
            if self.alphas is not None and any(
                a < 0.0 or a > 255.0 for a in self.alphas
            ):
                raise ValueError("taper_curve alphas 应在 [0, 255]")
        elif self.kind in ("line_tint", "line_fade"):
            if self.shape != "global" and (
                self.x is None or self.y is None or self.radius is None
            ):
                raise ValueError("局部线稿调整需要 x、y 和 radius")
        return self

    def resolved_rgb(self) -> list[int]:
        if self.rgb is not None:
            return list(self.rgb)
        if self.color is not None:
            return list(_hex_to_rgb(self.color))
        return [0, 0, 0]

    def resolved_alpha(self) -> int:
        if self.alpha is not None:
            return int(self.alpha)
        if self.opacity is not None:
            return int(round(self.opacity * 255 / 100))
        return 255

    def to_engine_op(self, *, region_id: int | None = None) -> dict:
        rgb = self.resolved_rgb()
        alpha = self.resolved_alpha()
        if self.kind in ("soft", "radial", "ramp", "elongated"):
            d: dict = {
                "kind": self.kind,
                "x": int(round(self.x)),
                "y": int(round(self.y)),
                "radius": max(1, int(round(self.radius))),
                "rgb": rgb,
                "alpha": alpha,
                "region": region_id,
            }
            if self.kind == "ramp":
                d["angle"] = float(self.angle)
            elif self.kind == "elongated":
                d["angle"] = float(self.angle)
                d["aspect"] = float(self.aspect)
            return d
        if self.kind == "bristle_dab":
            return {
                "kind": "bristle_dab",
                "x": float(self.x),
                "y": float(self.y),
                "length": float(self.length),
                "width": float(self.width),
                "angle": float(self.angle),
                "rough": float(self.rough),
                "seed": int(self.seed),
                "rgb": rgb,
                "alpha": alpha,
                "region": region_id,
            }
        if self.kind == "shape":
            return {
                "kind": "shape",
                "points": [list(p) for p in self.points],
                "smooth": bool(self.smooth),
                "feather": float(self.feather),
                "rgb": rgb,
                "alpha": alpha,
                "region": region_id,
            }
        if self.kind == "curve":
            return {
                "kind": "curve",
                "points": [list(p) for p in self.points],
                "width": float(self.width),
                "rgb": rgb,
                "alpha": alpha,
                "region": region_id,
            }
        if self.kind == "taper_curve":
            alphas = (
                list(self.alphas)
                if self.alphas is not None
                else [float(alpha), float(alpha), float(alpha)]
            )
            return {
                "kind": "taper_curve",
                "points": [list(p) for p in self.points],
                "widths": list(self.widths),
                "alphas": alphas,
                "rgb": rgb,
                "region": region_id,
            }
        # line_tint / line_fade
        d = {
            "kind": self.kind,
            "shape": self.shape,
            "alpha": alpha,
            "region": region_id,
        }
        if self.kind == "line_tint":
            d["rgb"] = rgb
        if self.shape != "global":
            d["x"] = int(round(self.x))
            d["y"] = int(round(self.y))
            d["radius"] = max(1, int(round(self.radius)))
            if self.shape == "ramp":
                d["angle"] = float(self.angle)
            elif self.shape == "elongated":
                d["angle"] = float(self.angle)
                d["aspect"] = float(self.aspect)
        return d


@lru_cache(maxsize=12)
def _decode(path: Path, mtime: int, size: int, mode: str):
    with Image.open(path) as im:
        return im.convert(mode)


def source(path: Path, mode: str, crop=None, expected=None):
    stat = path.stat()
    # Keep the decoded cache bounded even when working on 4K canvases.
    with Image.open(path) as im:
        if expected and im.size != expected:
            raise ValueError("图层尺寸不一致")
        if im.width * im.height > 2_100_000:
            return im.crop(crop).convert(mode) if crop else im.convert(mode)
    decoded = _decode(path, stat.st_mtime_ns, stat.st_size, mode)
    return decoded.crop(crop) if crop else decoded.copy()


class Layer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)
    id: int = Field(ge=1, le=256)
    name: str = Field(min_length=1, max_length=100, pattern=r"^[^\x00-\x1f]+$")
    visible: bool = True
    opacity: int = Field(default=100, ge=0, le=100)
    blend: Literal["normal", "multiply", "screen"] = "normal"
    masked: bool = False
    use_mask: bool = True
    edits: Edits = Field(default_factory=list)
    transform: Transform = Field(default_factory=Transform)
    clip_below: bool = False
    group: str = Field(default="", max_length=32, pattern=r"^[^\x00-\x1f]*$")
    muted: bool = False
    grades: list[Grade] = Field(default_factory=list, max_length=16)
    marks: list[Mark] = Field(default_factory=list, max_length=256)
    ops: list[PaintOp] = Field(default_factory=list, max_length=512)
    medium: Medium = "auto"

    def response(self):
        if self.medium != "auto":
            return self.medium
        if self.ops and not self.marks:
            return "sealed"
        if self.marks and all(m.brush in ("dry", "gouache") for m in self.marks):
            return "dry"
        if self.marks and all(m.brush == "plain" or m.side for m in self.marks):
            return "sealed"
        return "wet"

    def regions(self):
        yield from self.edits
        yield from (g.region for g in self.grades if g.region)
        yield from self.marks

    def original(
        self,
        folder: Path,
        size: tuple[int, int],
        *,
        clip_sources: dict[str, Image.Image] | None = None,
    ) -> Image.Image:
        im = source(folder / f"{self.id}.png", "RGBA")
        if im.size != size:
            raise ValueError("图层尺寸不一致")
        if self.marks:
            pen = ImageDraw.Draw(im)
            for mark in self.marks:
                if mark.brush != "plain":
                    from brushes import apply

                    apply(im, mark)
                elif mark.fill:
                    pen.polygon(mark.points, fill=mark.color)
                else:
                    pen.line(
                        mark.points, fill=mark.color, width=mark.width, joint="curve"
                    )
        if self.ops:
            from paint_ops import apply_line_op, dab, is_line_op

            reg_path = folder.parent / "regions.png"
            reg_ids = None
            flood_cache: dict[tuple[str, int, int], np.ndarray] = {}
            blank_ids = np.zeros((size[1], size[0]), dtype=np.int32)

            def _load_regions():
                nonlocal reg_ids
                if reg_ids is None and reg_path.is_file():
                    with Image.open(reg_path) as rim:
                        if rim.size == size:
                            reg_ids = np.asarray(rim, dtype=np.int32)
                return reg_ids

            def _barrier_mask(ref_im: Image.Image) -> np.ndarray:
                arr = np.asarray(ref_im)
                alpha = arr[:, :, 3]
                if bool((alpha < 32).any()):
                    return (alpha >= 80).astype(np.uint8) * 255
                lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
                return (lum < 180).astype(np.uint8) * 255

            def _resolve(op: PaintOp):
                if op.clip_seed is not None:
                    sx, sy = op.clip_seed
                    if op.clip_layer is not None:
                        if not clip_sources or op.clip_layer not in clip_sources:
                            raise ValueError("未找到剪贴参考层")
                        key = (op.clip_layer, sx, sy)
                        mask_ids = flood_cache.get(key)
                        if mask_ids is None:
                            bar_arr = _barrier_mask(clip_sources[op.clip_layer])
                            if bar_arr[sy, sx] != 0:
                                mask_ids = blank_ids
                            else:
                                bar = Image.frombytes("L", size, bar_arr.tobytes())
                                ImageDraw.floodfill(bar, (sx, sy), 128)
                                mask_ids = (np.asarray(bar) == 128).astype(np.int32)
                            flood_cache[key] = mask_ids
                        return mask_ids, 1
                    rids = _load_regions()
                    if rids is not None:
                        return rids, int(rids[sy, sx])
                    # Fallback: clip inside current layer's closed transparent contour if present
                    cur_arr = np.asarray(im)
                    if bool((cur_arr[:, :, 3] < 32).any()) and bool(
                        (cur_arr[:, :, 3] >= 80).any()
                    ):
                        bar_arr = _barrier_mask(im)
                        if bar_arr[sy, sx] != 0:
                            return blank_ids, 1
                        bar = Image.frombytes("L", size, bar_arr.tobytes())
                        ImageDraw.floodfill(bar, (sx, sy), 128)
                        return (np.asarray(bar) == 128).astype(np.int32), 1
                    return blank_ids, None
                if op.region is not None:
                    rids = _load_regions()
                    if rids is not None:
                        return rids, op.region
                return blank_ids, None

            for op in self.ops:
                ids_for_op, reg_id = _resolve(op)
                eng_op = op.to_engine_op(region_id=reg_id)
                if is_line_op(eng_op):
                    im = apply_line_op(im, eng_op, ids_for_op)
                else:
                    box, patch = dab(size, eng_op, ids_for_op)
                    if box[2] > box[0] and box[3] > box[1]:
                        im.alpha_composite(patch, box[:2])
        if self.masked and self.use_mask:
            mask = source(folder / f"{self.id}-mask.png", "L")
            if mask.size != size:
                raise ValueError("蒙版尺寸不一致")
            im.putalpha(ImageChops.multiply(im.getchannel("A"), mask))
        return im

    def placed(self, raw, folder, surface):
        """Apply the paper in canvas coordinates while keeping masked pixels hidden."""
        im = self.transform.apply(raw)
        if surface:
            limit = None
            if self.masked and self.use_mask and self.response() == "wet":
                mask = source(folder / f"{self.id}-mask.png", "L")
                limit = self.transform.apply(mask, pivot_box=raw.getbbox())
            surface.apply(im, self.response())
            if limit is not None:
                im.putalpha(ImageChops.darker(im.getchannel("A"), limit))
        return im

    def render(
        self,
        folder: Path,
        size: tuple[int, int],
        crop=None,
        surface=None,
        *,
        clip_sources: dict[str, Image.Image] | None = None,
    ) -> Image.Image:
        if (
            crop
            and not (self.edits or self.grades or self.marks or self.ops)
            and self.transform == Transform()
        ):
            x, y, r, b = crop
            pad = MARGIN if surface else 0
            area = (
                max(0, x - pad),
                max(0, y - pad),
                min(size[0], r + pad),
                min(size[1], b + pad),
            )
            tile = source(folder / f"{self.id}.png", "RGBA", area, size)
            if self.masked and self.use_mask:
                mask = source(folder / f"{self.id}-mask.png", "L", area, size)
                tile.putalpha(ImageChops.multiply(tile.getchannel("A"), mask))
            if surface:
                surface.apply(tile, self.response(), area[:2])
                if self.masked and self.use_mask:
                    tile.putalpha(ImageChops.darker(tile.getchannel("A"), mask))
                return tile.crop((x - area[0], y - area[1], r - area[0], b - area[1]))
            return tile
        im = self.placed(
            self.original(folder, size, clip_sources=clip_sources), folder, surface
        )
        if self.edits:
            im.putalpha(
                ImageChops.multiply(im.getchannel("A"), local_mask(size, self.edits))
            )
        for grade in self.grades:
            grade.apply(im)
        return im.crop(crop) if crop else im


class Stack(BaseModel):
    """Layers are always in bottom-to-top order. File names only use integers."""

    model_config = ConfigDict(extra="forbid")
    layers: list[Layer] = Field(min_length=1, max_length=256)
    revision: str = ""
    paper: Paper = "classic"
    paper_seed: int = Field(default=1, ge=0, strict=True)

    @model_validator(mode="after")
    def valid(self):
        if {x.id for x in self.layers} != set(range(1, len(self.layers) + 1)):
            raise ValueError("图层编号缺失或重复")
        if len({x.name for x in self.layers}) != len(self.layers):
            raise ValueError("图层名称重复")
        names = {x.name for x in self.layers}
        for layer in self.layers:
            for op in layer.ops:
                if op.clip_layer is not None:
                    if op.clip_layer == layer.name:
                        raise ValueError("剪贴参考层不能是自身")
                    if op.clip_layer not in names:
                        raise ValueError("没有找到剪贴参考层")
        total_pts = sum(
            len(e.points) for layer in self.layers for e in layer.regions()
        ) + sum(
            len(op.points) for layer in self.layers for op in layer.ops if op.points
        )
        if total_pts > 24000:
            raise ValueError("选区控制点过多")
        if self.layers[0].clip_below:
            raise ValueError("最底层不能剪贴")
        return self

    def check_size(self, root: Path):
        with Image.open(root / "layers" / "0.png") as im:
            w, h = im.size
        if any(
            x >= w or y >= h
            for layer in self.layers
            for edit in layer.regions()
            for x, y in edit.points
        ):
            raise ValueError("选区超出画布")
        if any(
            op.clip_seed[0] >= w or op.clip_seed[1] >= h
            for layer in self.layers
            for op in layer.ops
            if op.clip_seed is not None
        ):
            raise ValueError("剪贴种子超出画布")

    @classmethod
    def read(cls, root: Path):
        return cls.model_validate_json((root / "layers.json").read_bytes())

    def previous(self, root: Path):
        path = root / ".previous.json"
        if not path.is_file():
            raise ValueError("尚无可撤回的图层修改")
        prior = Stack.model_validate_json(path.read_bytes())
        prior.validate_edit(self)
        prior.check_size(root)
        return prior

    def publish(self, root: Path, *, expected: str | None = None):
        self.check_size(root)
        with writing(root):
            revision = hashlib.sha256(os.urandom(32)).hexdigest()
            if expected is not None:
                old = Stack.read(root)
                if old.revision != expected:
                    raise ValueError("图层版本已变化，需重新读取")
                old.revision = revision
                with tempfile.NamedTemporaryFile(dir=root, delete=False) as backup:
                    backup.write(old.model_dump_json().encode())
                os.replace(backup.name, root / ".previous.json")
            self.revision = revision
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
                f.write(self.model_dump_json(indent=2).encode())
            os.replace(f.name, root / "layers.json")

    def validate_edit(self, old):
        if self.revision != old.revision or {
            x.id: (x.name, x.masked) for x in self.layers
        } != {x.id: (x.name, x.masked) for x in old.layers}:
            raise ValueError("图层已更新，请刷新后再试")

    def inherit(self, prior: "Stack") -> None:
        """Carry adjustments by name; leave new layers in their original slots."""
        self.paper, self.paper_seed = prior.paper, prior.paper_seed
        items = {layer.name: layer for layer in self.layers}
        matched = []
        for old in prior.layers:
            if old.name not in items:
                continue
            target = items[old.name]
            target.medium = old.medium
            target.visible, target.opacity, target.blend = (
                old.visible,
                old.opacity,
                old.blend,
            )
            if target.masked and old.masked:
                target.use_mask = old.use_mask
            target.edits = [e.model_copy(deep=True) for e in old.edits]
            target.group, target.muted = old.group, old.muted
            target.transform = old.transform.model_copy(deep=True)
            target.grades = [g.model_copy(deep=True) for g in old.grades]
            target.marks = [m.model_copy(deep=True) for m in old.marks]
            target.ops = [o.model_copy(deep=True) for o in old.ops]
            target.clip_below = old.clip_below
            matched.append(target)
        names = {x.name for x in matched}
        ordered = iter(matched)
        self.layers = [next(ordered) if x.name in names else x for x in self.layers]
        self.layers[0].clip_below = False

    def composite(
        self, root: Path, archive: ZipFile | None = None, *, crop=None
    ) -> Image.Image:
        folder = root / "layers"
        with Image.open(folder / "0.png") as paper:
            size = paper.size
        if crop is not None and (
            archive is not None
            or len(crop) != 4
            or not (
                0 <= crop[0] < crop[2] <= size[0] and 0 <= crop[1] < crop[3] <= size[1]
            )
        ):
            raise ValueError("裁剪框应为左、上、右、下，右下边界不计入，仅用于预览")
        surface = sheet(self.paper, size, self.paper_seed)
        base = surface.base(crop) if surface else source(folder / "0.png", "RGB", crop)
        xml = ET.Element(
            "image", w=str(base.width), h=str(base.height), version="0.0.3"
        )
        stack = ET.SubElement(xml, "stack")

        def add(img, name, num, opacity, visible, blend):
            if archive is None:
                return
            path = f"data/{num}.png"
            archive.writestr(path, png(img))
            node = ET.Element(
                "layer",
                name=name,
                src=path,
                x="0",
                y="0",
                opacity=str(opacity / 100),
                visibility="visible" if visible else "hidden",
            )
            node.set(
                "composite-op", "svg:" + ("src-over" if blend == "normal" else blend)
            )
            stack.insert(0, node)

        add(base, "纸张", 0, 100, True, "normal")
        by_name = {x.name: x for x in self.layers}
        clip_sources: dict[str, Image.Image] = {}
        visiting: set[str] = set()

        def _get_clip_source(name: str) -> Image.Image:
            if name in clip_sources:
                return clip_sources[name]
            if name in visiting:
                raise ValueError("剪贴参考层存在循环")
            visiting.add(name)
            ref = by_name[name]
            sub = {}
            for op in ref.ops:
                if op.clip_layer is not None:
                    sub[op.clip_layer] = _get_clip_source(op.clip_layer)
            img = ref.original(folder, size, clip_sources=sub or None)
            visiting.remove(name)
            clip_sources[name] = img
            return img

        previous = None
        for item in self.layers:
            shown = item.visible and not (item.group and item.muted)
            if archive is None and (not shown or not item.opacity):
                previous = Image.new("L", base.size)
                continue
            item_clips = {
                op.clip_layer: _get_clip_source(op.clip_layer)
                for op in item.ops
                if op.clip_layer is not None
            }
            layer = item.render(
                folder, size, crop, surface, clip_sources=item_clips or None
            )
            alpha = layer.getchannel("A")
            if item.clip_below:
                if previous is None:
                    raise ValueError("最底层不能剪贴")
                alpha = ImageChops.multiply(alpha, previous)
                layer.putalpha(alpha)
            add(layer, item.name, item.id, item.opacity, shown, item.blend)
            if not shown or not item.opacity:
                previous = Image.new("L", base.size)
                continue
            previous = (
                alpha
                if item.opacity == 100
                else alpha.point(
                    lambda x, opacity=item.opacity: round(x * opacity / 100)
                )
            )
            box = previous.getbbox()
            if not box:
                continue
            color = layer.crop(box).convert("RGB")
            if item.blend == "multiply":
                color = ImageChops.multiply(base.crop(box), color)
            elif item.blend == "screen":
                color = ImageChops.screen(base.crop(box), color)
            base.paste(color, box, previous.crop(box))
        if archive is not None:
            archive.writestr(
                "stack.xml", ET.tostring(xml, encoding="utf-8", xml_declaration=True)
            )
            archive.writestr("mergedimage.png", png(base))
            thumb = base.copy()
            thumb.thumbnail((256, 256))
            archive.writestr("Thumbnails/thumbnail.png", png(thumb))
        return base

    def ora(self, root: Path) -> bytes:
        out = io.BytesIO()
        with ZipFile(out, "w", compression=ZIP_STORED) as archive:
            archive.writestr("mimetype", "image/openraster")
            self.composite(root, archive)
        return out.getvalue()


def png(img: Image.Image) -> bytes:
    data = io.BytesIO()
    img.save(data, format="PNG")
    return data.getvalue()
