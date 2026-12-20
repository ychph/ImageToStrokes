"""Exercise the public CLI on a small fixture without downloading a model."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent


class CommandTests(unittest.TestCase):
    def test_offline_reconstruct_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "test & sample.png"
            shutil.copyfile(HERE.parent / "example/target.png", src)
            with Image.open(src) as image:
                Image.new("L", image.size, 255).save(root / "ink.png")

            def command(script, *args):
                return subprocess.run(
                    [sys.executable, str(HERE / script), *args],
                    cwd=root,
                    capture_output=True,
                    check=True,
                )

            command(
                "reconstruct.py",
                src,
                "--line",
                "ink.png",
                "--out",
                "demo",
                "--budget",
                "8",
                "--audit",
            )
            html = (root / "demo/Atelier-MoE.html").read_text(encoding="utf8")
            self.assertIn("test &amp; sample", html)
            self.assertEqual(html.count("data:image/png;base64,"), 3)
            project = root / "demo/review/image-1"
            command("replay_project.py", project, "--verify", "--out", "full.png")
            with (
                Image.open(root / "full.png") as result,
                Image.open(project / "preview.png") as preview,
            ):
                self.assertIsNone(ImageChops.difference(result, preview).getbbox())
            # Replaying only needs the saved drawing data.
            src.unlink()
            (project / "residual.npy").unlink()
            command("replay_project.py", project, "--steps", "0", "--out", "start.png")
            with (
                Image.open(root / "start.png") as start,
                Image.open(root / "demo/flat/image-1/flat.png") as base,
            ):
                self.assertIsNone(ImageChops.difference(start, base).getbbox())
