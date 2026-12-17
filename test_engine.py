import json
import unittest

import numpy as np

from engine import replay, rollout, synthetic
from demo import mae


class EngineTests(unittest.TestCase):
    def test_roundtrip_and_budget(self):
        target = synthetic(72)
        for mode, expected in (("proxy", 96), ("all", 384)):
            with self.subTest(mode=mode):
                plan, rendered, trials = rollout(target, 24, 38, mode)
                self.assertEqual(trials, expected)
                self.assertLessEqual(len(plan["ops"]), 24)
                self.assertEqual(rendered.tobytes(), replay(json.loads(json.dumps(plan))).tobytes())
                self.assertLess(mae(target, rendered), mae(target, replay({**plan, "ops": []})))

    def test_constant_image_needs_no_strokes(self):
        from PIL import Image
        plan, _, trials = rollout(Image.new("RGB", (8, 8), "#112233"), 4, 38, "proxy")
        self.assertEqual((plan["ops"], trials), ([], 0))

    def test_replay_rejects_bad_dimensions(self):
        with self.assertRaises(ValueError):
            replay({"size": [999999, 1], "base": "#000000", "ops": []})


if __name__ == "__main__":
    unittest.main()
