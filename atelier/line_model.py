"""CPU inference for the optional Annotators fine line weights."""

import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image

SHA256 = "c686ced2a666b4850b4bb6ccf0748031c3eda9f822de73a34b8979970d90f0c6"
MODEL = Path(__file__).resolve().parent / "models" / "sk_model.pth"


def extract(source, lineart=False):
    from flat_inverse import image

    white = image(source)
    if lineart:
        return white.convert("L")
    path = Path(os.environ.get("ATELIER_LINE_MODEL", MODEL))
    if not path.is_file():
        raise FileNotFoundError(
            "Run python atelier/fetch_model.py or supply --line FILE."
        )
    import torch

    torch.set_num_threads(4)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected sk_model.pth checksum")
        f.seek(0)
        weights = torch.load(f, weights_only=True, map_location="cpu")
    white.thumbnail((1536, 1536))
    size = tuple(max(1, round(u / 256)) * 256 for u in white.size)
    with torch.inference_mode():
        x = (
            torch.tensor(np.array(white.resize(size)))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            / 255
        )
        z = ink(x, weights)[0, 0]
        return Image.fromarray(np.uint8(z.numpy() * 255)).resize(white.size)


def ink(x, d):
    import torch.nn.functional as F

    def conv(x, k, reflect=0, stride=1):
        if reflect:
            x = F.pad(x, [reflect] * 4, "reflect")
        return F.conv2d(
            x, d[k + ".weight"], d[k + ".bias"], stride=stride, padding=int(not reflect)
        )

    x = F.relu(F.instance_norm(conv(x, "model0.1", 3)))
    for k in ("model1.0", "model1.3"):
        x = F.relu(F.instance_norm(conv(x, k, stride=2)))
    for i in range(3):
        prefix = f"model2.{i}.conv_block."
        y = F.relu(F.instance_norm(conv(x, prefix + "1", 1)))
        x = x + F.instance_norm(conv(y, prefix + "5", 1))
    for k in ("model3.0.", "model3.3."):
        x = F.relu(
            F.instance_norm(
                F.conv_transpose2d(x, d[k + "weight"], d[k + "bias"], 2, 1, 1)
            )
        )
    return conv(x, "model4.1", 3).sigmoid()
