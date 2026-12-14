"""Run one MT training job, two single-map baselines, then a paired duel."""

import argparse
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch

from duel import MAPS_DIR
from train import PROJECT_ROOT


TASK_MAPS = ("8m", "3s5z", "3s5z_vs_3s6z")
BASELINE_MAP = "3s5z"
SCRIPTS = Path(__file__).resolve().parent


def run_script(script, args):
    subprocess.run(
        [sys.executable, "-u", str(SCRIPTS / script), *map(str, args)],
        cwd=PROJECT_ROOT,
        check=True,
    )


def train(root, algorithm, steps, threads, initial_checkpoint=None, environment_options=()):
    run_dir = root / algorithm
    checkpoints = run_dir / "checkpoints"
    final = checkpoints / "final.pt"
    options = [
        "--algorithm", algorithm, "--total-steps", steps, "--map", BASELINE_MAP,
        "--maps", *TASK_MAPS, "--n-rollout-threads", threads,
        "--sc2-startup-batch-size", 1, "--run-dir", run_dir,
        *environment_options,
    ]
    for attempt in range(1, 4):
        run_dir.mkdir(exist_ok=True)
        print(f"Training {algorithm} to {steps:,} steps (attempt {attempt}/3)", flush=True)
        try:
            resume = resume_args(checkpoints, initial_checkpoint)
            run_script("train.py", options + resume)
            checkpoint = torch.load(final, map_location="cpu", weights_only=True)
            if checkpoint["environment_steps"] < steps:
                raise RuntimeError(f"{final} did not reach {steps} environment steps")
        except subprocess.CalledProcessError:
            if attempt == 3:
                raise
        else:
            return final


def resume_args(checkpoints, initial_checkpoint=None):
    periodic = []
    for path in checkpoints.glob("episode_*.pt"):
        match = re.fullmatch(r"episode_(\d+)\.pt", path.name)
        if match:
            periodic.append((int(match[1]), path))
    checkpoint = max(periodic)[1] if periodic else initial_checkpoint
    return ["--resume", checkpoint] if checkpoint else ["--fresh"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mt-steps", type=int, required=True)
    parser.add_argument("--mt-threads", type=int, default=3)
    parser.add_argument("--mt-resume", type=Path)
    parser.add_argument("--baseline-steps", type=int, default=3_000_000)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.mt_steps, args.baseline_steps, args.pairs) < 1:
        parser.error("Steps and pairs must be positive.")
    if args.mt_threads < len(TASK_MAPS):
        parser.error("MT needs at least one environment per map.")
    if args.mt_resume is not None:
        args.mt_resume = args.mt_resume.resolve(strict=True)
    if not (MAPS_DIR / f"{BASELINE_MAP}.SC2Map").is_file():
        parser.error(f"Missing multiplayer map for {BASELINE_MAP}: {MAPS_DIR}")

    default_root = Path("E:/SC2-runs") if Path("E:/").exists() else PROJECT_ROOT / "runs"
    root = (args.output or default_root / f"comparison_{datetime.now():%Y%m%d_%H%M%S}").resolve()
    root.mkdir(parents=True)
    if not os.environ.get("SC2PATH") and Path("E:/StarCraft II/Versions").is_dir():
        os.environ["SC2PATH"] = "E:/StarCraft II"
    print(f"Output: {root}", flush=True)
    train(root, "feudal_haa2cmt", args.mt_steps, args.mt_threads, args.mt_resume)
    left = train(root, "feudal", args.baseline_steps, threads=3)
    right = train(root, "feudal_haa2c", args.baseline_steps, threads=3)
    run_script("duel.py", [
        "--left", left, "--right", right, "--map", BASELINE_MAP,
        "--pairs", args.pairs, "--csv", root / "duel.csv",
    ])
    print(f"Completed: {root / 'duel.csv'}", flush=True)


if __name__ == "__main__":
    main()
