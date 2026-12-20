"""Optional single-stroke proposals from thinning, local orientation and a tiny MLP."""

import numpy as np


def skeleton(mask):
    # Zhang-Suen thinning. Preserve endpoints and connections.
    a = np.pad(mask.astype(np.uint8), 1)
    c = a[1:-1, 1:-1]
    p = [
        a[:-2, 1:-1],
        a[:-2, 2:],
        a[1:-1, 2:],
        a[2:, 2:],
        a[2:, 1:-1],
        a[2:, :-2],
        a[1:-1, :-2],
        a[:-2, :-2],
    ]
    while True:
        removed = False
        for k in (0, 1):
            n = sum(p)
            rise = sum((p[i] > p[i - 1]).astype(np.uint8) for i in range(8))
            u, v, w, z = p[::2]
            block = (u * v * w + v * w * z) if k == 0 else (u * v * z + u * w * z)
            drop = (c == 1) & (n >= 2) & (n <= 6) & (rise == 1) & (block == 0)
            if drop.any():
                c[drop] = 0
                removed = True
        if not removed:
            return c.astype(bool)
