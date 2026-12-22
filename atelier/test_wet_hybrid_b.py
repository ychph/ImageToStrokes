"""Unit tests for Arch B-Hybrid: analytic gradients and deterministic JSON replay."""

from __future__ import annotations

import json
import unittest

import numpy as np

from wet_hybrid_b.metrics import (
    hf_grad_loss_and_grad,
    local_texture_std,
    patch_grad_mag,
    stat_texture_loss_and_grad,
)
from wet_hybrid_b.primitives import replay_wet_hybrid
from wet_hybrid_b.refit import refit_wet_hybrid_ops
from wet_wash_d import _make_soft_sheet, build_wash_mesh, compute_soft_edge_gate


class TestWetHybridB(unittest.TestCase):
    def test_hf_grad_loss_finite_difference(self):
        rng = np.random.default_rng(123)
        img = rng.uniform(0.1, 0.9, size=(12, 14, 3)).astype(np.float32)
        target = rng.uniform(0.1, 0.9, size=(12, 14, 3)).astype(np.float32)
        t_mag = patch_grad_mag(target)

        _loss, analytic = hf_grad_loss_and_grad(img, t_mag)
        eps = 1e-3
        max_err = 0.0
        for y, x, c in [(2, 3, 0), (5, 7, 1), (9, 10, 2), (0, 0, 1), (11, 13, 0)]:
            p_plus = img.copy()
            p_minus = img.copy()
            p_plus[y, x, c] += eps
            p_minus[y, x, c] -= eps
            lp, _ = hf_grad_loss_and_grad(p_plus, t_mag)
            lm, _ = hf_grad_loss_and_grad(p_minus, t_mag)
            num = (lp - lm) / (2.0 * eps)
            max_err = max(max_err, abs(num - float(analytic[y, x, c])))
        self.assertLess(max_err, 5e-4, f"HF grad mismatch: {max_err}")

    def test_stat_texture_loss_finite_difference(self):
        rng = np.random.default_rng(321)
        img = rng.uniform(0.15, 0.85, size=(36, 40, 3)).astype(np.float32)
        target = rng.uniform(0.15, 0.85, size=(36, 40, 3)).astype(np.float32)
        t_std = local_texture_std(target, hp_sigma=1.4, env_sigma=3.0)

        _loss, analytic = stat_texture_loss_and_grad(img, t_std, hp_sigma=1.4, env_sigma=3.0)
        eps = 1e-3
        max_err = 0.0
        # Check interior points where symmetric Gaussian blur is strictly self-adjoint
        for y, x, c in [(14, 16, 0), (18, 20, 1), (22, 24, 2), (16, 22, 1)]:
            p_plus = img.copy()
            p_minus = img.copy()
            p_plus[y, x, c] += eps
            p_minus[y, x, c] -= eps
            lp, _ = stat_texture_loss_and_grad(p_plus, t_std, hp_sigma=1.4, env_sigma=3.0)
            lm, _ = stat_texture_loss_and_grad(p_minus, t_std, hp_sigma=1.4, env_sigma=3.0)
            num = (lp - lm) / (2.0 * eps)
            max_err = max(max_err, abs(num - float(analytic[y, x, c])))
        self.assertLess(max_err, 1e-4, f"Stat texture grad mismatch: {max_err}")

    def test_two_tone_granulation_analytic_gradients(self):
        rng = np.random.default_rng(42)
        h, w = 10, 12
        prev = rng.uniform(0.15, 0.85, size=(h, w, 3)).astype(np.float64)
        target = rng.uniform(0.15, 0.85, size=(h, w, 3)).astype(np.float64)
        u1 = rng.uniform(0.0, 0.45, size=(h, w)).astype(np.float64)
        u2 = rng.uniform(0.0, 0.45, size=(h, w)).astype(np.float64)
        rv = np.array([0.25, 0.40, 0.65], dtype=np.float64)
        rp = np.array([0.80, 0.72, 0.55], dtype=np.float64)
        sc = 0.62

        def fwd(blend: str, rv_v, rp_v, sc_v):
            av = (u1 * sc_v)[:, :, None]
            ap = (u2 * sc_v)[:, :, None]
            a3 = av + ap
            c_mix = av * rv_v[None, None, :] + ap * rp_v[None, None, :]
            if blend == "multiply":
                out = prev * (1.0 - a3) + prev * c_mix
            elif blend == "screen":
                out = prev + (1.0 - prev) * c_mix
            else:
                out = prev * (1.0 - a3) + c_mix
            diff = out - target
            return float((diff * diff).mean()), out

        eps = 1e-5
        for blend in ("normal", "multiply", "screen"):
            _loss, out = fwd(blend, rv, rp, sc)
            d_sub = 2.0 * (out - target) / float(out.size)
            av = (u1 * sc)[:, :, None]
            ap = (u2 * sc)[:, :, None]
            u1_3 = u1[:, :, None]
            u2_3 = u2[:, :, None]
            if blend == "multiply":
                g_rv = (d_sub * av * prev).sum(axis=(0, 1))
                g_rp = (d_sub * ap * prev).sum(axis=(0, 1))
                g_s = float((d_sub * prev * (u1_3 * (rv - 1.0) + u2_3 * (rp - 1.0))).sum())
            elif blend == "screen":
                om = 1.0 - prev
                g_rv = (d_sub * av * om).sum(axis=(0, 1))
                g_rp = (d_sub * ap * om).sum(axis=(0, 1))
                g_s = float((d_sub * om * (u1_3 * rv + u2_3 * rp)).sum())
            else:
                g_rv = (d_sub * av).sum(axis=(0, 1))
                g_rp = (d_sub * ap).sum(axis=(0, 1))
                g_s = float((d_sub * (u1_3 * (rv - prev) + u2_3 * (rp - prev))).sum())

            for c in range(3):
                e = np.zeros(3)
                e[c] = eps
                num_rv = (fwd(blend, rv + e, rp, sc)[0] - fwd(blend, rv - e, rp, sc)[0]) / (2 * eps)
                num_rp = (fwd(blend, rv, rp + e, sc)[0] - fwd(blend, rv, rp - e, sc)[0]) / (2 * eps)
                self.assertAlmostEqual(num_rv, float(g_rv[c]), places=5)
                self.assertAlmostEqual(num_rp, float(g_rp[c]), places=5)
            num_s = (fwd(blend, rv, rp, sc + eps)[0] - fwd(blend, rv, rp, sc - eps)[0]) / (2 * eps)
            self.assertAlmostEqual(num_s, g_s, places=5)

    def test_km_glaze_analytic_gradient(self):
        rng = np.random.default_rng(99)
        h, w = 8, 10
        prev = rng.uniform(0.10, 0.90, size=(h, w, 3)).astype(np.float64)
        target = rng.uniform(0.10, 0.90, size=(h, w, 3)).astype(np.float64)
        u1 = rng.uniform(0.0, 0.70, size=(h, w)).astype(np.float64)
        c = np.array([0.20, 0.45, 0.80], dtype=np.float64)
        sc = 0.58
        eps_k = 1.0 / 255.0

        def fwd(c_v, sc_v):
            a3 = (u1 * sc_v)[:, :, None]
            out = np.exp((1.0 - a3) * np.log(np.maximum(eps_k, prev)) + a3 * np.log(np.maximum(eps_k, c_v[None, None, :])))
            diff = out - target
            return float((diff * diff).mean()), out

        _loss, out = fwd(c, sc)
        d_sub = 2.0 * (out - target) / float(out.size)
        a3 = (u1 * sc)[:, :, None]
        g_c = (d_sub * out * (a3 / c[None, None, :])).sum(axis=(0, 1))
        da = (d_sub * out * (np.log(c[None, None, :]) - np.log(prev))).sum(axis=2)
        g_s = float((da * u1).sum())

        eps = 1e-5
        for ch in range(3):
            e = np.zeros(3)
            e[ch] = eps
            num_c = (fwd(c + e, sc)[0] - fwd(c - e, sc)[0]) / (2 * eps)
            self.assertAlmostEqual(num_c, float(g_c[ch]), places=5)
        num_s = (fwd(c, sc + eps)[0] - fwd(c, sc - eps)[0]) / (2 * eps)
        self.assertAlmostEqual(num_s, g_s, places=5)

    def test_deterministic_replay_all_op_kinds_and_border(self):
        w_full, h_full = 96, 72
        bl, bt, br, bb = 4, 5, 4, 6
        iw, ih = w_full - bl - br, h_full - bt - bb
        rng = np.random.default_rng(7)
        inner_rgb = rng.integers(80, 210, size=(ih, iw, 3), dtype=np.uint8)
        sheet = _make_soft_sheet((iw, ih), seed=3)
        gate = compute_soft_edge_gate(inner_rgb)
        _base_im, mesh_op = build_wash_mesh(inner_rgb, grid_w=8, grid_h=6)
        mesh_op = {**mesh_op, "border_crop": [bl, bt, br, bb], "border_rgb": [244, 240, 230]}

        ops = [
            mesh_op,
            {
                "kind": "two_tone_granulation",
                "layer": 2,
                "points": [[10, 10], [60, 12], [58, 42], [12, 40]],
                "sigma_tight": 0.9,
                "sigma_wide": 3.5,
                "edge_pooling": 0.25,
                "tooth_mix": 0.18,
                "granulation": 0.35,
                "gran_contrast": 0.85,
                "grad_angle": 0.65,
                "rgb_grad": [18, -12, 8],
                "blend": "multiply",
                "rgb_valley": [70, 95, 140],
                "rgb_peak": [130, 145, 165],
                "alpha": 140,
            },
            {
                "kind": "broad_scumble",
                "layer": 2,
                "strokes": [
                    [[15.0, 20.0], [24.0, 22.0], [34.0, 23.0]],
                    [[18.0, 28.0], [28.0, 30.0], [38.0, 31.0]],
                ],
                "seed": 303,
                "width": 5.5,
                "bristles": 4,
                "soft_sigma": 0.28,
                "tooth_mode": "dry",
                "tooth_mix": 0.42,
                "granulation": 0.30,
                "blend": "normal",
                "rgb": [125, 145, 175],
                "alpha": 140,
            },
            {
                "kind": "hatch_cluster",
                "layer": 2,
                "mode": "hatch",
                "items": [
                    [12.0, 14.0, 18.0, 15.2, 24.0, 18.0, 1],
                    [16.0, 20.0, 28.0, 24.0, 2],
                ],
                "groups": [0, 1],
                "seed": 101,
                "tooth_mix": 0.34,
                "granulation": 0.25,
                "blend": "normal",
                "rgb": [90, 110, 150],
                "rgb2": [145, 160, 185],
                "alpha": 150,
            },
            {
                "kind": "hatch_cluster",
                "layer": 2,
                "mode": "stipple",
                "items": [[40.0, 22.0, 2.2, 1.3, 18.0], [46.0, 26.0, 1.8, 1.1, -25.0]],
                "seed": 202,
                "tooth_mix": 0.34,
                "granulation": 0.25,
                "blend": "screen",
                "rgb": [235, 225, 195],
                "alpha": 130,
            },
            {
                "kind": "sable_line",
                "layer": 3,
                "arcs": [{"points": [[8.0, 30.0], [28.0, 22.0], [50.0, 34.0]], "widths": [1.0, 2.4, 0.8]}],
                "tooth_mix": 0.12,
                "granulation": 0.15,
                "blend": "multiply",
                "rgb": [45, 55, 75],
                "alpha": 180,
            },
            {
                "kind": "scratch_line",
                "layer": 3,
                "arcs": [{"points": [[18.0, 12.0], [32.0, 28.0], [44.0, 44.0]], "widths": [0.8, 1.8, 0.7]}],
                "tooth_mix": 0.10,
                "granulation": 0.10,
                "blend": "screen",
                "rgb": [250, 242, 220],
                "alpha": 165,
            },
            {
                "kind": "fine_shape",
                "layer": 3,
                "points": [[25, 25], [40, 26], [38, 38], [24, 36]],
                "sigma_tight": 0.35,
                "sigma_wide": 0.35,
                "tooth_mix": 0.08,
                "granulation": 0.15,
                "blend": "normal",
                "rgb": [165, 125, 90],
                "alpha": 170,
            },
            {
                "kind": "micro_dab",
                "layer": 4,
                "points": [[30.0, 40.0], [34.0, 41.0], [38.0, 42.5]],
                "width": 2.0,
                "bristles": 2,
                "soft_sigma": 0.12,
                "tooth_mode": "dry",
                "tooth_mix": 0.22,
                "granulation": 0.20,
                "blend": "km_glaze",
                "rgb": [195, 160, 110],
                "alpha": 190,
            },
        ]

        im1 = replay_wet_hybrid((w_full, h_full), ops, sheet=sheet, edge_soft_gate=gate)
        roundtrip = json.loads(json.dumps(ops))
        im2 = replay_wet_hybrid((w_full, h_full), roundtrip, sheet=sheet, edge_soft_gate=gate)
        max_diff = int(np.abs(np.asarray(im1, dtype=np.int16) - np.asarray(im2, dtype=np.int16)).max())
        self.assertEqual(max_diff, 0)

        # Smoke test refit on interior ops (without border_crop)
        inner_ops = [dict(op) for op in ops]
        inner_ops[0].pop("border_crop", None)
        inner_ops[0].pop("border_rgb", None)
        _refit_ops, stats = refit_wet_hybrid_ops(
            (iw, ih), inner_ops, inner_rgb, sheet=sheet, edge_soft_gate=gate, steps=8, hf_weight=0.15
        )
        self.assertIn("before_mae", stats)
        self.assertIn("after_mae", stats)


if __name__ == "__main__":
    unittest.main()
