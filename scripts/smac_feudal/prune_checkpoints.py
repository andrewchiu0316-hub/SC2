"""Preview or remove excess periodic checkpoint snapshots in existing runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from checkpoint_retention import periodic_checkpoints_to_prune, prune_periodic_checkpoints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Run directories to inspect")
    parser.add_argument("--keep-last", type=int, default=2)
    parser.add_argument("--apply", action="store_true", help="Delete the listed old episode checkpoints")
    args = parser.parse_args()
    if args.keep_last < 1:
        parser.error("--keep-last must be at least 1")
    for run_dir in args.runs:
        checkpoint_dir = run_dir / "checkpoints"
        if not checkpoint_dir.is_dir():
            parser.error(f"No checkpoints directory in {run_dir}")
        obsolete = periodic_checkpoints_to_prune(checkpoint_dir, args.keep_last)
        bytes_reclaimed = sum(path.stat().st_size for path in obsolete)
        print(f"{run_dir}: {len(obsolete)} old episode checkpoints, "
              f"{bytes_reclaimed / 1024**3:.2f} GiB reclaimable")
        if args.apply:
            prune_periodic_checkpoints(checkpoint_dir, args.keep_last)
            print("  Removed old episode checkpoints; best/final files kept.")
        else:
            print("  Preview only. Add --apply to remove them.")


if __name__ == "__main__":
    main()
