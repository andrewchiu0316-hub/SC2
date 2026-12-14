"""Wait for FeUdal HAA2C, then train and evaluate the MAPPO baseline."""

import argparse
import ctypes
import json
from ctypes import wintypes
from pathlib import Path

import torch

from train_and_duel import BASELINE_MAP, run_script, train


def wait_for_batch(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle:
        if ctypes.get_last_error() == 87:  # The batch already exited.
            return
        raise OSError(ctypes.get_last_error(), f"Cannot open batch process {pid}")
    try:
        while (status := kernel.WaitForSingleObject(handle, 15_000)) == 0x102:
            continue
        if status != 0:
            raise OSError(ctypes.get_last_error(), f"Cannot wait for batch process {pid}")
    finally:
        kernel.CloseHandle(handle)


def compare(root):
    checkpoint = root / "feudal_haa2c" / "checkpoints" / "final.pt"
    result = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if result["environment_steps"] < 3_000_000:
        raise RuntimeError("FeUdal HAA2C checkpoint did not reach 3,000,000 steps")

    config = json.loads((checkpoint.parent.parent / "config.json").read_text(encoding="utf-8"))
    if config["map"] != BASELINE_MAP:
        raise ValueError(f"Expected {BASELINE_MAP}, found {config['map']}")
    options = [
        "--seed", config["seed"], "--difficulty", config["difficulty"],
        "--step-mul", config["step_mul"], "--rollout-steps", config["rollout_steps"],
        "--spawn-surround-probability", config["spawn_surround_probability"],
        "--random-spawn" if config["random_spawn"] else "--no-random-spawn",
    ]
    mappo = train(root, "mappo", 3_000_000, threads=config["n_rollout_threads"],
                  environment_options=options)
    output = root / "mappo_vs_feudal_haa2c.csv"
    run_script("duel.py", [
        "--left", mappo, "--right", checkpoint, "--map", BASELINE_MAP,
        "--pairs", 5, "--csv", output, "--step-mul", config["step_mul"],
    ])
    print(f"Completed: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--wait-pid", type=int, required=True)
    args = parser.parse_args()
    root = args.run.resolve(strict=True)
    print(f"Waiting for {root / 'feudal_haa2c' / 'checkpoints' / 'final.pt'}", flush=True)
    wait_for_batch(args.wait_pid)
    compare(root)


if __name__ == "__main__":
    main()
