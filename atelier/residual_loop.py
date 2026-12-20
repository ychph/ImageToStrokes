"""Recurrent coarse-to-fine digital shading. Only the fitter sees the target."""

import numpy as np
from paint_ops import (
    blurred,
    weight,
)


def candidates(view, target, trans, labels, radius, stride, avoid):
    # Estimate weights and colour from the current composite on a small grid.
    h, w = view.shape[:2]
    error = target - view
    field = blurred(error, radius / (3 * stride))
    power = (field * field).sum(2)
    d = max(2, round(radius / stride * 0.65))

    def block(x, y):
        power[max(0, y - d) : y + d + 1, max(0, x - d) : x + d + 1] = -1

    for place in avoid:
        block(*place)
    for _ in range(5):
        y, x = map(int, np.unravel_index(power.argmax(), power.shape))
        if power[y, x] <= 0:
            return
        block(x, y)
        half = int(np.ceil(radius / stride)) + 2
        t, b = max(0, y - half), min(h, y + half + 1)
        l, r = max(0, x - half), min(w, x + half + 1)
        gx = (np.arange(l, r, dtype="f")[None, :] + 0.5) * stride - 0.5
        gy = (np.arange(t, b, dtype="f")[:, None] + 0.5) * stride - 0.5
        cx, cy = round((x + 0.5) * stride - 0.5), round((y + 0.5) * stride - 0.5)
        delta = error[t:b, l:r]
        val = view[t:b, l:r]
        tau = trans[t:b, l:r]
        ids = labels[t:b, l:r]
        # Point a feathered ramp along the dominant signed residual slope.
        v = field[y, x]
        align = (field[t:b, l:r] * v).sum(2)
        angle = (
            round(
                4
                / np.pi
                * np.arctan2(((gy - cy) * align).sum(), ((gx - cx) * align).sum())
            )
            % 8
        )
        # The weak gradient axis is the local long direction, including at canvas edges.
        gy1, gx1 = np.gradient(align)
        tensor = np.array(
            [
                [(gx1 * gx1).sum(), (gy1 * gx1).sum()],
                [(gy1 * gx1).sum(), (gy1 * gy1).sum()],
            ]
        )
        _, axes = np.linalg.eigh(tensor)
        axis = round(16 / np.pi * np.arctan2(axes[1, 0], axes[0, 0])) % 16
        for clipped in (False, True):
            reg = int(labels[y, x]) if clipped else None
            for kind in ("soft", "radial", "ramp", "elongated"):
                op = {"kind": kind, "x": cx, "y": cy, "radius": radius, "region": reg}
                if kind == "ramp":
                    op["angle"] = angle
                if kind == "elongated":
                    op.update(angle=axis, aspect=3)
                f = weight(gx, gy, op, ids).astype("f")
                a = f * tau
                den = (a * a).sum()
                if den < 1:
                    continue
                ea = (delta * a[:, :, None]).sum((0, 1))
                va = (val * (f * a)[:, :, None]).sum((0, 1))
                # Analytic least squares at each opacity, then score clipped colours.
                cross = float((f * (delta * val).sum(2)).sum())
                energy = float((f * f * (val * val).sum(2)).sum())
                best = 0
                for opacity in (32, 80, 160, 240):
                    k = opacity / 255
                    color = np.rint((ea / k + va) / den).clip(0, 255).astype("float64")
                    gain = 2 * k * (ea @ color - cross) - k * k * (
                        den * (color @ color) - 2 * va @ color + energy
                    )
                    if gain > best:
                        best = gain
                        winner = {
                            **op,
                            "alpha": opacity,
                            "rgb": color.astype(int).tolist(),
                        }
                if best > 0:
                    yield best, winner, (x, y)
