"""Non-destructive top-layer line art editing (tint and fade) on residual errors."""

import numpy as np
from paint_ops import (
    blurred,
    op_params,
    weight,
)


def op_param_count(op):
    return op_params(op)


def _global_candidates(under_arr, cur_line, target_f):
    cur_arr = np.asarray(cur_line, dtype=np.float32)
    nz = cur_arr[:, :, 3] > 0
    if not nz.any():
        return
    a = cur_arr[:, :, 3][nz] / 255.0
    l_rgb = cur_arr[:, :, :3][nz]
    u_rgb = under_arr[nz]
    t_rgb = target_f[nz]
    err = t_rgb - (u_rgb * (1.0 - a[:, None]) + l_rgb * a[:, None])

    a2 = a * a
    den_a = float(a2.sum())
    if den_a >= 1.0:
        s_ew = a @ err
        s_lw = a2 @ l_rgb
        s_elw = float(((a[:, None] * l_rgb) * err).sum())
        s_llw = float((a2[:, None] * (l_rgb * l_rgb)).sum())
        for alpha in (64, 128, 192, 255):
            k = alpha / 255.0
            rgb = np.rint((s_ew / k + s_lw) / den_a).clip(0, 255)
            gain = 2.0 * k * (float(rgb @ s_ew) - s_elw) - (k * k) * (
                den_a * float(rgb @ rgb) - 2.0 * float(rgb @ s_lw) + s_llw
            )
            if gain > 0:
                yield (
                    gain,
                    {
                        "kind": "line_tint",
                        "shape": "global",
                        "alpha": alpha,
                        "rgb": rgb.astype(int).tolist(),
                    },
                )

    d_base = (u_rgb - l_rgb) * a[:, None]
    a_fade = float((d_base * err).sum())
    b_fade = float((d_base * d_base).sum())
    for alpha in (32, 64, 96, 128, 160):
        k = alpha / 255.0
        gain = 2.0 * k * a_fade - (k * k) * b_fade
        if gain > 0:
            yield (
                gain,
                {
                    "kind": "line_fade",
                    "shape": "global",
                    "alpha": alpha,
                },
            )


def _local_candidates(
    under_s, cur_lrgb, cur_a, view_s, goal_s, labels, radius, stride, avoid
):
    h, w = view_s.shape[:2]
    error = goal_s - view_s
    ink_err = error * cur_a[:, :, None]
    field = blurred(ink_err, radius / (3 * stride))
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
        a_2d = cur_a[t:b, l:r]
        nz_a = a_2d > 0
        if not nz_a.any():
            continue
        gx = (np.arange(l, r, dtype="f")[None, :] + 0.5) * stride - 0.5
        gy = (np.arange(t, b, dtype="f")[:, None] + 0.5) * stride - 0.5
        cx, cy = round((x + 0.5) * stride - 0.5), round((y + 0.5) * stride - 0.5)
        err_loc = error[t:b, l:r]
        l_loc = cur_lrgb[t:b, l:r]
        u_loc = under_s[t:b, l:r]
        ids = labels[t:b, l:r]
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
        gy1, gx1 = np.gradient(align)
        tensor = np.array(
            [
                [(gx1 * gx1).sum(), (gy1 * gx1).sum()],
                [(gy1 * gx1).sum(), (gy1 * gy1).sum()],
            ]
        )
        _, axes = np.linalg.eigh(tensor)
        axis = round(16 / np.pi * np.arctan2(axes[1, 0], axes[0, 0])) % 16

        reg_id = int(labels[y, x])
        reg_mask = ids == reg_id

        for shape in ("soft", "radial", "ramp", "elongated"):
            base_common = {
                "shape": shape,
                "x": cx,
                "y": cy,
                "radius": radius,
            }
            if shape == "ramp":
                base_common["angle"] = angle
            if shape == "elongated":
                base_common.update(angle=axis, aspect=3)
            w_full = weight(
                gx, gy, {**base_common, "kind": shape, "region": None}, ids
            ).astype("f")

            for clipped in (False, True):
                if clipped:
                    w_sp = w_full * reg_mask
                    reg = reg_id
                else:
                    w_sp = w_full
                    reg = None
                aw_2d = a_2d * w_sp
                nz = nz_a & (aw_2d > 0)
                if not nz.any():
                    continue
                aw = aw_2d[nz]
                aw2 = aw * aw
                den_aw = float(aw2.sum())
                if den_aw < 0.5:
                    continue

                err_nz = err_loc[nz]
                l_nz = l_loc[nz]
                u_nz = u_loc[nz]
                s_ew = aw @ err_nz
                s_lw = aw2 @ l_nz
                s_elw = float(((aw[:, None] * l_nz) * err_nz).sum())
                s_llw = float((aw2[:, None] * (l_nz * l_nz)).sum())

                base_op = {**base_common, "region": reg}
                best_tint = (0.0, None)
                for opacity in (64, 128, 192, 255):
                    k = opacity / 255.0
                    rgb = np.rint((s_ew / k + s_lw) / den_aw).clip(0, 255)
                    gain = 2.0 * k * (float(rgb @ s_ew) - s_elw) - (k * k) * (
                        den_aw * float(rgb @ rgb) - 2.0 * float(rgb @ s_lw) + s_llw
                    )
                    if gain > best_tint[0]:
                        best_tint = (
                            gain,
                            {
                                **base_op,
                                "kind": "line_tint",
                                "alpha": opacity,
                                "rgb": rgb.astype(int).tolist(),
                            },
                        )
                if best_tint[1] is not None:
                    yield best_tint[0], best_tint[1], (x, y)

                d_base = (u_nz - l_nz) * aw[:, None]
                a_fade = float((d_base * err_nz).sum())
                b_fade = float((d_base * d_base).sum())
                best_fade = (0.0, None)
                for opacity in (64, 128, 192, 255):
                    k = opacity / 255.0
                    gain = 2.0 * k * a_fade - (k * k) * b_fade
                    if gain > best_fade[0]:
                        best_fade = (
                            gain,
                            {
                                **base_op,
                                "kind": "line_fade",
                                "alpha": opacity,
                            },
                        )
                if best_fade[1] is not None:
                    yield best_fade[0], best_fade[1], (x, y)
