"""Residual-driven dynamic action router for Atelier reverse painting."""

import numpy as np
from paint_ops import blurred


def diagnose_residual(goal_s, view_s, cur_a, grad_mag, *, use_line=True):
    """Compute lightweight residual diagnostics for closed-loop action routing."""
    err_s = goal_s.astype(np.float32) - view_s.astype(np.float32)
    err_sq = (err_s * err_s).sum(axis=2)
    total_sq = max(1e-6, float(err_sq.sum()))
    abs_err = np.abs(err_s).mean(axis=2)
    mae_s = float(abs_err.mean())

    if use_line:
        line_mask = cur_a > 0.08
        line_energy_frac = (
            float(err_sq[line_mask].sum() / total_sq) if line_mask.any() else 0.0
        )
    else:
        line_energy_frac = 0.0

    err_lum = 0.299 * err_s[:, :, 0] + 0.587 * err_s[:, :, 1] + 0.114 * err_s[:, :, 2]
    dark_bias = float(err_sq[err_lum < -8.0].sum() / total_sq)
    bright_bias = float(err_sq[err_lum > 8.0].sum() / total_sq)

    g90 = max(1.0, float(np.percentile(grad_mag, 90)))
    g_norm = np.clip(grad_mag.astype(np.float32) / g90, 0.0, 1.0)
    edge_sharpness = float((err_sq * g_norm).sum() / total_sq)

    p98 = float(np.percentile(abs_err, 98))
    p995 = float(np.percentile(abs_err, 99.5))
    hotspot_concentration = float(max(p98, 0.6 * p995) / max(0.5, mae_s))

    b_coarse = blurred(err_s, 6.0)
    b_fine = blurred(err_s, 1.5)
    coarse_ratio = float(
        (b_coarse * b_coarse).sum() / max(1e-3, float((b_fine * b_fine).sum()))
    )

    return {
        "mae_s": round(mae_s, 3),
        "line_energy_frac": round(line_energy_frac, 4),
        "dark_bias": round(dark_bias, 4),
        "bright_bias": round(bright_bias, 4),
        "edge_sharpness": round(edge_sharpness, 4),
        "hotspot_concentration": round(hotspot_concentration, 3),
        "coarse_ratio": round(coarse_ratio, 4),
    }


def choose_next_action(
    diag,
    state,
    *,
    side,
    use_line=True,
    allow_focus=True,
    allow_bristle=True,
):
    """Select next stage action, blend mode, scale, active experts, and rationale."""
    ops_done = int(state.get("ops_done", 0))
    total_budget = max(1, int(state.get("total_budget", 240)))
    total_remaining = int(state.get("total_remaining", max(0, total_budget - ops_done)))
    focus_remaining = int(state.get("focus_remaining", 0))
    stalls = state.get("stalls", {})
    recent = list(state.get("recent", []))

    progress = min(1.0, ops_done / total_budget)
    coarse_ratio = float(diag.get("coarse_ratio", 0.5))
    scale_fac = float(
        np.clip(0.55 * coarse_ratio + 0.45 * (1.0 - progress), 0.08, 0.95)
    )
    last_action = recent[-1] if recent else None
    mul_bursts = sum(1 for a in recent if a == "global_multiply")
    scr_bursts = sum(1 for a in recent if a == "global_screen")
    since_mul = (
        len(recent)
        - 1
        - max((i for i, a in enumerate(recent) if a == "global_multiply"), default=-99)
    )
    since_scr = (
        len(recent)
        - 1
        - max((i for i, a in enumerate(recent) if a == "global_screen"), default=-99)
    )

    if ops_done == 0:
        action = "global_normal"
        reason = f"init anchor burst (coarse_ratio={coarse_ratio:.2f})"
    elif (
        allow_focus
        and focus_remaining > 0
        and total_remaining <= focus_remaining + 8
        and stalls.get("focus_normal", 0) < 2
    ):
        action = "focus_normal"
        reason = f"focus reserve (rem={focus_remaining}, conc={diag['hotspot_concentration']:.2f})"
    elif (
        allow_focus
        and focus_remaining > 0
        and progress >= 0.42
        and diag.get("hotspot_concentration", 0.0) >= 2.2
        and last_action != "focus_normal"
        and stalls.get("focus_normal", 0) < 2
    ):
        action = "focus_normal"
        reason = f"hotspot_conc={diag['hotspot_concentration']:.2f} -> micro-ROI focus"
    else:
        dark_b = float(diag.get("dark_bias", 0.0))
        bright_b = float(diag.get("bright_bias", 0.0))
        cand_order = []
        if (
            stalls.get("global_multiply", 0) < 2
            and last_action != "global_multiply"
            and since_mul >= 3
            and dark_b >= 0.30
            and (dark_b >= bright_b or (mul_bursts == 0 and progress >= 0.15))
        ):
            cand_order.append(
                ("global_multiply", f"dark_bias={dark_b:.2f} -> multiply shadow pass")
            )
        elif (
            stalls.get("global_screen", 0) < 2
            and last_action != "global_screen"
            and since_scr >= 3
            and bright_b >= 0.28
            and (bright_b >= dark_b or (scr_bursts == 0 and progress >= 0.25))
        ):
            cand_order.append(
                (
                    "global_screen",
                    f"bright_bias={bright_b:.2f} -> screen highlight pass",
                )
            )
        cand_order.append(
            (
                "global_normal",
                f"coarse_ratio={coarse_ratio:.2f} -> normal block refinement",
            )
        )
        if last_action != "global_multiply":
            cand_order.append(
                ("global_multiply", f"fallback multiply (dark_bias={dark_b:.2f})")
            )
        if last_action != "global_screen":
            cand_order.append(
                ("global_screen", f"fallback screen (bright_bias={bright_b:.2f})")
            )
        if allow_focus and focus_remaining > 0:
            cand_order.append(
                ("focus_normal", f"fallback micro-ROI focus (rem={focus_remaining})")
            )

        action, reason = cand_order[0]
        for cand_act, cand_reason in cand_order:
            if stalls.get(cand_act, 0) < 2:
                action, reason = cand_act, cand_reason
                break

    if action == "focus_normal":
        blend = "normal"
        r_hi = max(5, round(0.014 * side))
        r_lo = max(2, round(0.005 * side))
        burst_cap = min(max(1, focus_remaining), 45)
    elif action == "global_multiply":
        blend = "multiply"
        r_hi = max(6, round((0.05 + 0.24 * scale_fac) * side))
        r_lo = max(4, round(r_hi * 0.60))
        burst_cap = 18
    elif action == "global_screen":
        blend = "screen"
        r_hi = max(6, round((0.05 + 0.24 * scale_fac) * side))
        r_lo = max(4, round(r_hi * 0.60))
        burst_cap = 18
    else:
        blend = "normal"
        if ops_done == 0:
            r_hi = max(10, round(0.42 * side))
            r_lo = max(8, round(0.24 * side))
            burst_cap = 26
        else:
            r_hi = max(8, round((0.06 + 0.36 * scale_fac) * side))
            r_lo = max(4, round(r_hi * 0.58))
            burst_cap = 20

    active_experts = {"shading"}
    if use_line and float(diag.get("line_energy_frac", 0.0)) >= 0.04:
        active_experts.add("line")
    if float(diag.get("edge_sharpness", 0.0)) >= 0.30 or progress >= 0.15:
        active_experts.add("shape")
    if (
        blend == "normal"
        and r_lo <= max(20, 0.16 * side)
        and float(diag.get("edge_sharpness", 0.0)) >= 0.32
    ):
        active_experts.add("taper")
    if (
        allow_bristle
        and blend == "normal"
        and float(diag.get("edge_sharpness", 0.0)) >= 0.25
    ):
        active_experts.add("bristle")

    return {
        "action": action,
        "blend": blend,
        "r_hi": int(r_hi),
        "r_lo": int(r_lo),
        "active_experts": sorted(active_experts),
        "burst_cap": int(max(1, burst_cap)),
        "reason": reason,
    }
