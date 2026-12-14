"""Run a fresh multi-task training batch after existing SC2 jobs exit."""

import argparse
from pathlib import Path

from compare_mappo import compare, wait_for_batch
from train_and_duel import TASK_MAPS, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-pid", type=int, action="append", default=[])
    parser.add_argument("--steps", type=int, default=15_000_000)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--then-comparison", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or any(pid < 1 for pid in args.wait_pid):
        parser.error("Steps and process IDs must be positive")
    if args.threads < len(TASK_MAPS):
        parser.error("MT needs at least one environment per map")
    comparison = args.then_comparison.resolve(strict=True) if args.then_comparison else None

    root = args.output.resolve()
    root.mkdir(parents=True)
    for pid in args.wait_pid:
        print(f"Waiting for existing batch PID {pid}", flush=True)
        wait_for_batch(pid)

    checkpoint = train(
        root, "feudal_haa2cmt", args.steps, threads=args.threads,
        environment_options=[
            "--seed", 1, "--difficulty", 7, "--step-mul", 8,
            "--rollout-steps", 200, "--random-spawn",
            "--spawn-surround-probability", 0.5,
        ],
    )
    print(f"Completed: {checkpoint}", flush=True)
    if comparison is not None:
        train(comparison, "feudal_haa2c", 3_000_000, threads=3)
        compare(comparison)


if __name__ == "__main__":
    main()
