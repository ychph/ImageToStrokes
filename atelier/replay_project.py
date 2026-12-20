"""Replay an Atelier project from its saved layers, region IDs and operations."""

import argparse
from pathlib import Path

from loop_review import read, selected
from paint_ops import replay, verify_project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New PNG file")
    parser.add_argument("--steps", type=int, help="Number of operations after the base")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Also check full preview, ORA and source digest",
    )
    args = parser.parse_args()
    if args.verify:
        verify_project(args.project)
    levels, base, line, ids = read(args.project)
    count = sum(map(len, levels))
    steps = count if args.steps is None else args.steps
    if not 0 <= steps <= count:
        parser.error(f"--steps must be 0..{count}")
    result = replay(base, line, ids, selected(levels, range(steps + 1, count + 1)))
    with args.out.open("xb") as stream:
        result.save(stream, format="PNG")
    print(f"{args.out}: {steps}/{count} operations")


if __name__ == "__main__":
    main()
