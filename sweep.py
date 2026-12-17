"""Shared local, antialiased, two-colour shapes for direct drawing and fitting."""

from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field


class Sweep(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    kind: Literal["oval", "leaf"]
    x: float
    y: float
    angle: float
    length: float = Field(gt=0, le=4096)
    width: float = Field(gt=0, le=4096)
    bend: float = Field(default=0, ge=-4096, le=4096)
    start: str = Field(pattern="^#[0-9a-fA-F]{6}$")
    end: str = Field(pattern="^#[0-9a-fA-F]{6}$")

    @property
    def cost(self):
        return {
            "calls": 1,
            "scalars": 5
            + int(self.kind == "leaf")
            + 3
            + 3 * int(self.start != self.end),
        }

    def tile(self, size):
        a, b = self.length / 2, self.width / 2
        c, s = np.cos(self.angle), np.sin(self.angle)
        k = self.bend if self.kind == "leaf" else 0
        rx, ry = (
            abs(c) * a + abs(s) * (b + abs(k)) + 2,
            abs(s) * a + abs(c) * (b + abs(k)) + 2,
        )
        l, t = max(0, int(self.x - rx)), max(0, int(self.y - ry))
        r, d = min(size[0], int(self.x + rx) + 1), min(size[1], int(self.y + ry) + 1)
        if l >= r or t >= d:
            return None
        yy, xx = np.ogrid[t:d, l:r]
        dx, dy = xx - self.x, yy - self.y
        u = (dx * c + dy * s) / a
        v = dy * c - dx * s - k * u * u
        taper = (1 - u * u).clip(0)
        half = b * (taper if self.kind == "leaf" else np.sqrt(taper))
        alpha = np.minimum(half - abs(v), a * (1 - abs(u)))
        rgba = np.empty((*alpha.shape, 4), dtype=np.uint8)
        lo, hi = (
            np.array(list(bytes.fromhex(col[1:])), float)
            for col in (self.start, self.end)
        )
        rgba[:, :, :3] = np.rint(lo + ((u + 1) / 2).clip(0, 1)[:, :, None] * (hi - lo))
        rgba[:, :, 3] = np.rint(255 * (alpha + 0.5).clip(0, 1))
        return (l, t), Image.fromarray(rgba)

    def draw(self, canvas):
        if canvas.pigment is None:
            canvas.pigment = Image.new("RGBA", (canvas.W, canvas.H))
        item = self.tile(canvas.pigment.size)
        if item:
            pos, tile = item
            canvas.pigment.alpha_composite(tile, pos)
            canvas.materials.add("sealed")
