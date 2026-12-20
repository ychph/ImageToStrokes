import hashlib
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from loop_review import audit, read
from moe_experts import bristle_candidates, refit_colors, refit_ops
from moe_loop import (
    cached_extract,
    clean_line_valleys,
    coarse_clusters,
    fit_moe,
    route_line_mode,
    run_moe,
    select_focus_rois,
)
from paint_ops import dab, op_params, replay, scores, verify_project
from PIL import Image, ImageChops, ImageDraw
from residual_router import choose_next_action, diagnose_residual


class MoeTests(unittest.TestCase):
    def test_bristle_dab_and_params(self):
        ids = np.zeros((80, 100), np.int32)
        ids[:, 50:] = 1
        op_smooth = {
            "kind": "bristle_dab",
            "x": 45,
            "y": 40,
            "length": 34.0,
            "width": 12.0,
            "angle": 25.0,
            "rough": 0.0,
            "seed": 3,
            "region": 0,
            "alpha": 200,
            "rgb": [190, 110, 60],
        }
        op_rough = {**op_smooth, "rough": 0.45}
        self.assertEqual(op_params(op_rough), 12)
        box, p_smooth = dab((100, 80), op_smooth, ids)
        box2, p_rough = dab((100, 80), op_rough, ids)
        self.assertEqual(box, box2)
        a_s = np.asarray(p_smooth.getchannel("A"))
        a_r = np.asarray(p_rough.getchannel("A"))
        self.assertGreater(int(a_s.max()), 150)
        self.assertFalse(np.array_equal(a_s, a_r))
        # Region clip respected
        if box[2] > 50:
            self.assertFalse(a_s[:, (50 - box[0]) :].any())

    def test_route_line_mode(self):
        # True dark line art on bright canvas
        src1 = np.full((80, 80, 3), 235, dtype=np.float32)
        src1[20:60, 38:42] = 20.0
        ink1 = np.zeros((80, 80), dtype=np.float32)
        ink1[20:60, 38:42] = 0.95
        r1 = route_line_mode(src1, ink1)
        self.assertTrue(r1["use_line"])

        # Smooth gradient with hallucinated line mask
        grad = np.tile(
            np.linspace(80, 220, 80, dtype=np.float32)[None, :, None], (80, 1, 3)
        )
        ink2 = np.zeros((80, 80), dtype=np.float32)
        ink2[20:60, 38:42] = 0.9
        r2 = route_line_mode(grad, ink2)
        self.assertFalse(r2["use_line"])

    def test_fit_moe_mixed_ops_and_run_moe_e2e(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src_path = root / "src.png"
            line_path = root / "line.png"
            im = Image.new("RGB", (96, 80), (225, 220, 210))
            draw = ImageDraw.Draw(im)
            draw.rectangle((10, 10, 86, 70), fill=(90, 130, 195))
            draw.line((15, 40, 80, 40), fill=(110, 40, 120), width=3)
            im.save(src_path)

            line_im = Image.new("L", (96, 80), 255)
            ImageDraw.Draw(line_im).line((15, 40, 80, 40), fill=20, width=3)
            line_im.save(line_path)

            out = root / "moe"
            out.mkdir()
            summary = run_moe(src_path, out, "toy", budget=18, line_override=line_path)
            self.assertTrue(summary["route"]["use_line"])
            self.assertLess(summary["final_mae"], summary["flat_mae"])
            rev = out / "review/toy"
            lvls, b, l, ids = read(rev)
            prv = Image.open(rev / "preview.png").convert("RGB")
            np.testing.assert_array_equal(replay(b, l, ids, lvls), prv)
            with (
                ZipFile(rev / "result.ora") as z,
                Image.open(BytesIO(z.read("mergedimage.png"))) as m,
            ):
                np.testing.assert_array_equal(prv, m.convert("RGB"))
            # Fit directly with mixed ops in one level check
            levels, view, _ = fit_moe(
                b, l, ids, np.asarray(im), use_line=True, depth=4, rounds=4, budget=12
            )
            np.testing.assert_array_equal(replay(b, l, ids, levels), view)
            self.assertFalse(
                any(
                    r["delta_absolute"] < 0 and r["delta_squared"] < 0
                    for r in audit(rev)
                )
            )

    def test_bristle_texture_gate(self):
        # Smooth linear gradient -> grad_mag is small everywhere, so rough > 0 is suppressed.
        view_s = np.full((64, 64, 3), 120.0, dtype=np.float32)
        ramp = np.linspace(110.0, 145.0, 64, dtype=np.float32)[None, :, None]
        goal_smooth = np.tile(ramp, (64, 1, 3))
        trans = np.ones((64, 64), dtype=np.float32)
        labels = np.zeros((64, 64), dtype=np.int32)
        gy, gx = np.gradient(goal_smooth.mean(2))
        grad_mag_smooth = np.hypot(gx, gy)
        smooth_ops = [
            op
            for _, op, _ in bristle_candidates(
                view_s,
                goal_smooth,
                trans,
                labels,
                gx,
                gy,
                grad_mag_smooth,
                16,
                1,
                [],
                0,
                False,
            )
        ]
        self.assertTrue(smooth_ops)
        self.assertTrue(all(op["rough"] == 0.0 for op in smooth_ops))

        # High-frequency textured target -> rough > 0 candidates are allowed.
        goal_tex = np.full((64, 64, 3), 80.0, dtype=np.float32)
        goal_tex[::2, ::2] = 220.0
        gy2, gx2 = np.gradient(goal_tex.mean(2))
        grad_mag_tex = np.hypot(gx2, gy2)
        tex_ops = [
            op
            for _, op, _ in bristle_candidates(
                view_s,
                goal_tex,
                trans,
                labels,
                gx2,
                gy2,
                grad_mag_tex,
                16,
                1,
                [],
                0,
                False,
            )
        ]
        self.assertTrue(any(op["rough"] > 0.0 for op in tex_ops))

    def test_refit_colors_exact_and_non_worsening(self):
        base = Image.new("RGB", (64, 64), (240, 240, 240))
        line = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        ids = np.zeros((64, 64), dtype=np.int32)
        target = np.full((64, 64, 3), 240, dtype=np.uint8)
        target[16:48, 16:48] = np.array([90, 140, 200], dtype=np.uint8)

        levels = [
            [
                {
                    "kind": "soft",
                    "x": 32,
                    "y": 32,
                    "radius": 22,
                    "region": None,
                    "alpha": 160,
                    "rgb": [220, 190, 160],
                }
            ],
            [
                {
                    "kind": "soft",
                    "x": 32,
                    "y": 32,
                    "radius": 18,
                    "region": None,
                    "alpha": 160,
                    "rgb": [210, 180, 150],
                }
            ],
        ]
        old_view = replay(base, line, ids, levels)
        new_levels, new_view, count = refit_colors(base, line, ids, levels, target)
        self.assertGreater(count, 0)
        self.assertIsNone(
            ImageChops.difference(
                replay(base, line, ids, new_levels), new_view
            ).getbbox()
        )
        self.assertLess(
            scores(target, new_view)["rmse"], scores(target, old_view)["rmse"]
        )

    def test_lineless_soft_wash_and_line_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src_path = root / "grad.png"
            # Smooth two-tone gradient with zero sharp ink lines
            xs = np.linspace(40, 210, 96, dtype=np.float32)[None, :, None]
            ys = np.linspace(20, 100, 80, dtype=np.float32)[:, None, None]
            arr = np.dstack(
                [
                    np.broadcast_to(xs, (80, 96, 1)),
                    np.broadcast_to(ys, (80, 96, 1)),
                    np.full((80, 96, 1), 160.0, dtype=np.float32),
                ]
            ).astype(np.uint8)
            Image.fromarray(arr).save(src_path)

            # Populate disk cache manually -> cached_extract must return without PyTorch
            cache_dir = root / "line_cache"
            cache_dir.mkdir()
            digest = hashlib.sha256(arr.tobytes()).hexdigest()[:16]
            cached_line = Image.new("L", (96, 80), 255)
            ImageDraw.Draw(cached_line).line((10, 40, 85, 40), fill=40, width=3)
            cached_line.save(cache_dir / f"{digest}_96x80.png")

            extracted = cached_extract(
                src_path, Image.fromarray(arr), cache_dir=cache_dir
            )
            np.testing.assert_array_equal(
                np.asarray(extracted), np.asarray(cached_line)
            )

            # Lineless image with cached hallucinated line routes into soft_wash + verifies cleanly
            out = root / "moe"
            out.mkdir()
            summary = run_moe(src_path, out, "grad", budget=12, line_cache=cache_dir)
            self.assertFalse(summary["route"]["use_line"])
            self.assertEqual(summary["base_mode"], "soft_wash")
            self.assertEqual(summary["regions"], 1)
            self.assertTrue((out / "flat/grad/wash_grid.json").is_file())
            self.assertLessEqual(summary["final_mae"], summary["flat_mae"])
            verify_project(out / "review/grad")

    def test_refit_ops_geom_blend_and_focus_rois(self):
        base = Image.new("RGB", (96, 96), (210, 200, 190))
        line = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
        ids = np.zeros((96, 96), dtype=np.int32)
        target = np.full((96, 96, 3), 210, dtype=np.uint8)
        target[:, :, 1] = 200
        target[:, :, 2] = 190
        # Target darkened shadow at (54, 48) and bright spot at (24, 24)
        for y in range(28, 68):
            for x in range(34, 74):
                w = max(0.0, 1.0 - ((x - 54) ** 2 + (y - 48) ** 2) / 400.0) ** 2
                target[y, x] = np.clip(target[y, x] * (1.0 - 0.5 * w), 0, 255).astype(
                    np.uint8
                )
        target[18:30, 18:30] = [255, 255, 255]

        # Off-center multiply op that geometry+color refit should slide closer to (54, 48)
        levels = [
            [
                {
                    "kind": "soft",
                    "x": 50,
                    "y": 48,
                    "radius": 18,
                    "region": None,
                    "blend": "multiply",
                    "alpha": 160,
                    "rgb": [150, 150, 150],
                }
            ]
        ]
        old_view = replay(base, line, ids, levels)
        new_levels, new_view, count = refit_ops(
            base, line, ids, levels, target, refine_geom=True
        )
        self.assertGreater(count, 0)
        self.assertIsNone(
            ImageChops.difference(
                replay(base, line, ids, new_levels), new_view
            ).getbbox()
        )
        self.assertLess(
            scores(target, new_view)["rmse"], scores(target, old_view)["rmse"]
        )

        rois = select_focus_rois(target, old_view, max_rois=2)
        self.assertTrue(rois)
        f_levels, f_view, rep = fit_moe(
            base,
            line,
            ids,
            target,
            use_line=False,
            depth=4,
            rounds=4,
            budget=10,
            focus_budget=8,
        )
        self.assertIsNone(
            ImageChops.difference(replay(base, line, ids, f_levels), f_view).getbbox()
        )
        self.assertLess(rep["after"]["mae"], rep["before"]["mae"])

    def test_coarse_clusters_and_cluster_rois(self):
        h, w = 192, 128
        base = Image.new("RGB", (w, h), (180, 180, 190))
        line = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ids = np.zeros((h, w), dtype=np.int32)
        target = np.full((h, w, 3), 180, dtype=np.uint8)
        target[:, :, 2] = 190
        # Distinct upper small high-contrast eye-like hotspot + large lower shaded zone
        target[:96, :] = [215, 200, 185]
        target[28:46, 48:76] = [40, 220, 90]
        target[110:182, 12:116] = [110, 115, 135]

        clusters = coarse_clusters(target, ids, k=6)
        self.assertEqual(clusters.shape, (h, w))
        self.assertGreaterEqual(int(clusters.max()), 1)

        rois = select_focus_rois(target, base, ids=ids, max_rois=6, clusters=clusters)
        self.assertGreaterEqual(len(rois), 2)
        # Ensure upper small hotspot got its own ROI rather than being monopolized by bottom mass
        self.assertTrue(any(rt <= 35 and rb >= 42 for _l, rt, _r, rb, _m in rois))

        levels, view, rep = fit_moe(
            base,
            line,
            ids,
            target,
            use_line=False,
            depth=6,
            rounds=8,
            budget=18,
            focus_budget=8,
        )
        self.assertLessEqual(len(levels), 9)
        self.assertIsNone(
            ImageChops.difference(replay(base, line, ids, levels), view).getbbox()
        )
        self.assertLess(rep["after"]["mae"], rep["before"]["mae"])

    def test_clean_line_valleys_strips_step_edge_keeps_ridge(self):
        src = np.full((80, 80, 3), 230, dtype=np.uint8)
        src[:, 40:] = 115  # sharp step edge at x=40 (no line ridge)
        src[15:65, 20:22] = 30  # real 2px dark ink ridge at x=20..21
        raw_line = Image.new("L", (80, 80), 255)
        draw = ImageDraw.Draw(raw_line)
        draw.rectangle((20, 15, 21, 64), fill=20)
        draw.rectangle((39, 15, 40, 64), fill=20)
        cleaned = np.asarray(clean_line_valleys(src, raw_line))
        self.assertLess(float(cleaned[25:55, 20:22].mean()), 90.0)
        self.assertGreater(float(cleaned[25:55, 39:41].mean()), 215.0)

    def test_select_focus_rois_captures_tiny_micro_detail_hotspot(self):
        h, w = 256, 256
        base = Image.new("RGB", (w, h), (160, 160, 160))
        target = np.full((h, w, 3), 185, dtype=np.uint8)
        # Giant lower shading error inside cluster 0 + 4 extra distinct cluster errors at corners/edges
        clusters = np.zeros((h, w), dtype=np.int32)
        clusters[140:250, 20:240] = 1
        target[150:245, 30:230] = [100, 110, 120]
        # Tiny <1% high-contrast detail hotspot inside background cluster 0 far from (130, 195)
        target[38:52, 42:56] = [20, 240, 40]  # 14x14 = 196 px (~0.3% of canvas)

        rois = select_focus_rois(target, base, max_rois=6, clusters=clusters)
        self.assertLessEqual(len(rois), 6)
        self.assertTrue(any(l <= 49 <= r and t <= 45 <= b for l, t, r, b, _m in rois))

    def test_residual_router_diagnosis_and_decision(self):
        h, w = 64, 64
        grad = np.zeros((h, w), dtype=np.float32)
        cur_a = np.zeros((h, w), dtype=np.float32)
        view_s = np.full((h, w, 3), 160.0, dtype=np.float32)

        goal_dark = np.full((h, w, 3), 100.0, dtype=np.float32)
        diag_dark = diagnose_residual(goal_dark, view_s, cur_a, grad, use_line=True)
        self.assertGreater(diag_dark["dark_bias"], 0.9)
        self.assertEqual(diag_dark["line_energy_frac"], 0.0)
        plan_dark = choose_next_action(
            diag_dark,
            {
                "ops_done": 30,
                "total_budget": 100,
                "total_remaining": 70,
                "focus_remaining": 0,
            },
            side=256,
            use_line=True,
            allow_focus=False,
        )
        self.assertEqual(plan_dark["action"], "global_multiply")
        self.assertNotIn("line", plan_dark["active_experts"])

        goal_bright = np.full((h, w, 3), 220.0, dtype=np.float32)
        diag_bright = diagnose_residual(goal_bright, view_s, cur_a, grad, use_line=True)
        self.assertGreater(diag_bright["bright_bias"], 0.9)
        plan_bright = choose_next_action(
            diag_bright,
            {
                "ops_done": 30,
                "total_budget": 100,
                "total_remaining": 70,
                "focus_remaining": 0,
            },
            side=256,
            use_line=True,
            allow_focus=False,
        )
        self.assertEqual(plan_bright["action"], "global_screen")

        goal_hot = view_s.copy()
        goal_hot[10:16, 10:16] = 20.0
        diag_hot = diagnose_residual(goal_hot, view_s, cur_a, grad, use_line=False)
        self.assertGreater(diag_hot["hotspot_concentration"], 2.2)
        plan_hot = choose_next_action(
            diag_hot,
            {
                "ops_done": 60,
                "total_budget": 100,
                "total_remaining": 40,
                "focus_remaining": 20,
            },
            side=256,
            use_line=False,
            allow_focus=True,
        )
        self.assertEqual(plan_hot["action"], "focus_normal")

    def test_fit_moe_dynamic_router_end_to_end(self):
        base = Image.new("RGB", (96, 96), (170, 170, 175))
        line = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
        ids = np.zeros((96, 96), dtype=np.int32)
        target = np.full((96, 96, 3), 170, dtype=np.uint8)
        target[16:56, 16:56] = [80, 110, 190]
        target[56:84, 48:86] = [235, 225, 190]
        levels, view, rep = fit_moe(
            base,
            line,
            ids,
            target,
            use_line=False,
            budget=18,
            focus_budget=8,
            dynamic_router=True,
        )
        self.assertIsNone(
            ImageChops.difference(replay(base, line, ids, levels), view).getbbox()
        )
        self.assertLess(rep["after"]["mae"], rep["before"]["mae"])
        self.assertTrue(rep.get("decision_log"))

    def test_clean_moe_thresholds_and_no_bristle_no_audit(self):
        # Balanced shadow+highlight residuals trigger both multiply and screen, skip bristle & focus_screen
        diag_bal = {
            "dark_bias": 0.38,
            "bright_bias": 0.36,
            "edge_sharpness": 0.55,
            "line_energy_frac": 0.05,
            "hotspot_concentration": 1.5,
            "coarse_ratio": 0.45,
        }
        p_mul = choose_next_action(
            diag_bal,
            {
                "ops_done": 30,
                "total_budget": 100,
                "total_remaining": 70,
                "focus_remaining": 15,
                "recent": ["global_normal"],
            },
            side=256,
            use_line=True,
            allow_focus=True,
            allow_bristle=False,
        )
        self.assertEqual(p_mul["action"], "global_multiply")
        self.assertNotIn("bristle", p_mul["active_experts"])

        p_scr = choose_next_action(
            diag_bal,
            {
                "ops_done": 50,
                "total_budget": 100,
                "total_remaining": 50,
                "focus_remaining": 15,
                "recent": ["global_normal", "global_multiply", "global_normal"],
            },
            side=256,
            use_line=True,
            allow_focus=True,
            allow_bristle=False,
        )
        self.assertEqual(p_scr["action"], "global_screen")
        self.assertNotEqual(p_scr["action"], "focus_screen")

        # End-to-end run_moe with dynamic_router=True, allow_bristle=False, audit_review=False
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src_path = root / "toy.png"
            im = Image.new("RGB", (96, 80), (225, 220, 210))
            d = ImageDraw.Draw(im)
            d.rectangle(
                (14, 14, 82, 66), fill=(95, 130, 195), outline=(25, 25, 35), width=2
            )
            im.save(src_path)
            line_path = root / "toy_line.png"
            lim = Image.new("L", (96, 80), 255)
            ImageDraw.Draw(lim).rectangle((14, 14, 82, 66), outline=20, width=2)
            lim.save(line_path)

            out = root / "run"
            out.mkdir()
            summary = run_moe(
                src_path,
                out,
                "toy",
                budget="16",
                focus_budget=6,
                line_override=line_path,
                dynamic_router=True,
                allow_bristle=False,
                audit_review=False,
            )
            self.assertFalse((out / "fit").exists())
            self.assertEqual(summary["removed"], [])
            self.assertEqual(summary["expert_counts"].get("bristle_dab", 0), 0)
            verify_project(out / "review" / "toy")
