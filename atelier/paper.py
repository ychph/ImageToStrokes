"""Static paper response. Height and fibre fields stay in canvas coordinates."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, get_args

from PIL import Image, ImageChops, ImageFilter

Paper = Literal["classic", "hotpress", "coldpress", "rough", "xuan"]
Medium = Literal["auto", "wet", "dry", "sealed"]
MODES = get_args(Paper)
MARGIN = 20


@dataclass(frozen=True)
class Profile:
    tone: tuple[int, int, int]
    scale: int
    relief: float
    tooth: float
    granulation: float
    spread: float
    pickup: float
    directional: bool = False


PROFILES = {
    "hotpress": Profile((250, 248, 242), 2, 0.035, 0.08, 0.07, 0.65, 0.14),
    "coldpress": Profile((245, 242, 232), 5, 0.105, 0.34, 0.39, 1.3, 0.34),
    "rough": Profile((239, 235, 223), 9, 0.18, 0.72, 0.64, 1.8, 0.44),
    "xuan": Profile((244, 238, 221), 4, 0.072, 0.19, 0.22, 3.6, 0.84, True),
}


@dataclass(frozen=True)
class Sheet:
    profile: Profile
    height: Image.Image
    fibre: Image.Image
    light: Image.Image

    def base(self, crop=None):
        light = self.light.crop(crop) if crop else self.light
        return Image.merge(
            "RGB",
            tuple(
                light.point(lambda v, c=c: round(c + v - 128))
                for c in self.profile.tone
            ),
        )

    def apply(self, im, medium, origin=(0, 0)):
        """Dry pigment touches peaks. Wet pigment disperses and pools in valleys."""
        if medium == "sealed" or not (bounds := im.getbbox()):
            return im
        profile = self.profile
        pad = 0 if medium == "dry" else MARGIN
        x, y, r, b = bounds
        box = (
            max(0, x - pad),
            max(0, y - pad),
            min(im.width, r + pad),
            min(im.height, b + pad),
        )
        l, t = origin
        area = (box[0] + l, box[1] + t, box[2] + l, box[3] + t)
        z = self.height.crop(area)
        patch = im.crop(box)
        alpha = patch.getchannel("A")
        if medium == "dry":
            contact = z.point(
                lambda h: round(
                    255 * (1 - profile.tooth * min(1, max(0, (154 - h) / 84)))
                )
            )
            alpha = ImageChops.multiply(alpha, contact)
        else:
            absorb = self.fibre.crop(area).point(
                lambda h: round(255 * min(1, profile.pickup * (0.20 + h / 166)))
            )
            # Blur premultiplied colour to carry local pigment into transparent paper.
            raw = patch.convert("RGBa")
            if profile.directional:
                # Two fibre orientations, with a spatially varying mixture.
                long, short = profile.spread * 1.35, profile.spread * 0.55
                diffuse = Image.composite(
                    raw.filter(ImageFilter.GaussianBlur((long, short))),
                    raw.filter(ImageFilter.GaussianBlur((short, long))),
                    self.fibre.crop(area),
                )
            else:
                diffuse = raw.filter(ImageFilter.GaussianBlur(profile.spread))
            patch = Image.composite(diffuse, raw, absorb).convert("RGBA")
            mixed = patch.getchannel("A")
            # Immobilised pigment remains on the original footprint.
            mixed = ImageChops.lighter(mixed, alpha.point(lambda a: round(a * 0.80)))
            low = z.point(
                lambda h: max(0, round((128 - h) * profile.granulation * 1.8))
            )
            high = z.point(
                lambda h: max(0, round((h - 128) * profile.granulation * 1.6))
            )
            alpha = ImageChops.subtract(
                ImageChops.add(mixed, ImageChops.multiply(mixed, low)),
                ImageChops.multiply(mixed, high),
            )
        patch.putalpha(alpha)
        im.paste(patch, box)
        return im


@lru_cache(maxsize=2)
def sheet(mode: Paper, size: tuple[int, int], seed: int = 1):
    if mode == "classic":
        return None
    import numpy as np

    profile = PROFILES[mode]
    w, h = size
    rng = np.random.default_rng(seed)

    def field(x, y):
        shape = ((h + y - 1) // y, (w + x - 1) // x)
        noise = Image.fromarray(rng.integers(0, 256, shape, dtype=np.uint8))
        return noise.resize(size, Image.Resampling.BICUBIC)

    grain = field(1, 1)
    relief = field(profile.scale, profile.scale)
    fibre = Image.blend(field(13, 1), field(2, 9), 0.38)
    if mode == "xuan":
        relief = Image.blend(relief, fibre, 0.65)
    height = Image.blend(Image.blend(relief, grain, 0.32), field(2, 2), 0.27)
    # Directional shading makes the same relief visible on unpainted paper.
    slope = height.filter(
        ImageFilter.Kernel((3, 3), (-1, -1, 0, -1, 0, 1, 0, 1, 1), scale=3, offset=128)
    )
    light = Image.blend(slope, height, 0.28).point(
        lambda v: 128 + round((v - 128) * profile.relief)
    )
    return Sheet(profile, height, fibre, light)
