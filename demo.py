import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from engine import replay, rollout, synthetic


def mae(target, result):
    a, b = (np.asarray(im, dtype=np.int16) for im in (target, result))
    return round(float(np.abs(a - b).mean()), 4)


def main():
    parser = argparse.ArgumentParser(description="Image to Strokes: fit and replay strokes for a synthetic image")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--steps", type=int, default=24, choices=range(1, 129), metavar="1..128")
    parser.add_argument("--seed", type=int, default=38)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.out.exists():
        parser.error("output directory already exists; use a new name")
    target = synthetic(72)
    args.out.mkdir(parents=True)
    target.save(args.out / "target.png")
    summary = {}
    for mode in ("proxy", "all"):
        plan, result, trials = rollout(target, args.steps, args.seed, mode)
        plan_file = args.out / f"{mode}.json"
        plan_file.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        restored = replay(json.loads(plan_file.read_text(encoding="utf-8")))
        if restored.tobytes() != result.tobytes():
            raise AssertionError(f"{mode}: serialized replay differs")
        restored.save(args.out / f"{mode}.png")
        summary[mode] = {
            "accepted_strokes": len(plan["ops"]),
            "raster_trials": trials,
            "rgb_mae": mae(target, restored),
            "pixel_exact_replay": True,
        }
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
