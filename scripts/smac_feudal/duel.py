"""Evaluate two frozen policies head to head on a local multiplayer map."""

import argparse
import csv
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch

from train import PROJECT_ROOT, load_algorithm_class
from smac.env import StarCraft2Env

from scripts.smac_feudal.duel_env import DuelEnv, UNIT_TYPES
from scripts.smac_feudal.parallel_env import _pad_task_snapshot, _padded_env_info


ALGORITHMS = ("feudal", "feudal_haa2c", "feudal_haa2cmt", "feudal_haa2c_test", "haa2c", "mappo")
MAPS_DIR = PROJECT_ROOT / "vendor/smac-hard/previous-versions/v1/SMAC_HARD_maps"


class Policy:
    def __init__(self, checkpoint_path, algorithm, map_name, info):
        run_config_path = checkpoint_path.parent.parent / "config.json"
        run_config = (
            json.loads(run_config_path.read_text(encoding="utf-8"))
            if run_config_path.is_file() else {}
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if "mappo_actor" in checkpoint:
            inferred = "mappo"
        elif "task_maps" in checkpoint:
            inferred = "feudal_haa2cmt"
        elif "actors" in checkpoint:
            inferred = "haa2c"
        elif "worker" in checkpoint:
            inferred = "feudal"
        else:
            inferred = "feudal_haa2c"
        algorithm = (algorithm or run_config.get("algorithm") or inferred).lower()
        if algorithm not in ALGORITHMS:
            raise ValueError(f"{checkpoint_path}: unsupported duel algorithm {algorithm}")
        self.task_maps = checkpoint.get("task_maps") if algorithm == "feudal_haa2cmt" else None
        self.info = info
        kwargs = {}
        if algorithm == "feudal_haa2cmt":
            if not self.task_maps or map_name not in self.task_maps:
                raise ValueError(f"{checkpoint_path}: {map_name} is not in the checkpoint's task maps")
            self.task_id = self.task_maps.index(map_name)
            task_info = [StarCraft2Env(map_name=name).get_env_info() for name in self.task_maps]
            self.info = _padded_env_info(task_info, len(self.task_maps))
            kwargs.update(task_maps=self.task_maps, n_tasks=len(self.task_maps))
        algorithm_class = load_algorithm_class(algorithm)
        self.agent = algorithm_class(
            action_num=self.info["n_actions"],
            n_agents=self.info["n_agents"],
            state_dim=self.info["obs_shape"],
            state_g_dim=self.info["state_shape"],
            episode_limit=self.info["episode_limit"],
            **kwargs,
        )
        # A duel uses network weights only.
        weights = {
            key: value for key, value in checkpoint.items()
            if "optimizer" not in key and not key.endswith("_opt")
        }
        try:
            self.agent.load_model(weights)
        except (ValueError, RuntimeError, KeyError) as error:
            raise ValueError(f"{checkpoint_path}: incompatible with {algorithm} on {map_name}") from error

    def reset(self):
        self.agent.episode_reset()
        if hasattr(self.agent, "_init_parallel_state"):
            self.agent._init_parallel_state(1)

    def act(self, snapshot):
        n_agents = snapshot[0].shape[0]
        if self.task_maps:
            snapshot = _pad_task_snapshot(snapshot, self.info, self.task_id, len(self.task_maps))
        obs, state, available = snapshot
        alive = available[:, 1:].any(axis=-1)
        with torch.no_grad():
            actions = self.agent.sample_actions_batch(
                obs[None], state[None], alive[None], available[None], deterministic=True
            )
        if hasattr(self.agent, "advance_evaluation_step"):
            self.agent.advance_evaluation_step()
        return actions[0, :n_agents]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True, help="First policy checkpoint")
    parser.add_argument("--right", type=Path, required=True, help="Second policy checkpoint")
    parser.add_argument("--left-algorithm", choices=ALGORITHMS, type=str.lower)
    parser.add_argument("--right-algorithm", choices=ALGORITHMS, type=str.lower)
    parser.add_argument("--map", choices=UNIT_TYPES, default="8m")
    parser.add_argument("--maps-dir", type=Path, default=MAPS_DIR, help="SMAC-Hard v1 maps")
    parser.add_argument("--pairs", type=int, default=5, help="Each seed plays twice with sides swapped")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--step-mul", type=int, default=8)
    parser.add_argument("--csv", type=Path, help="Optional output file for match-by-match results")
    args = parser.parse_args()
    if args.csv and args.csv.with_suffix(".skip").is_file():
        print(f"Skipped superseded comparison: {args.csv}", flush=True)
        return
    if args.pairs < 1 or args.step_mul < 1 or not 0 <= args.seed <= 2**32 - args.pairs:
        parser.error("pairs and step-mul must be positive and every seed must fit in uint32")
    map_file = args.maps_dir / f"{args.map}.SC2Map"
    if not map_file.is_file():
        parser.error(f"Missing multiplayer map {map_file}. See README.md for setup.")

    env = DuelEnv(args.map, map_file, args.step_mul)
    info = env.views[0].get_env_info()
    policies = [
        Policy(path, algorithm, args.map, info)
        for path, algorithm in ((args.left, args.left_algorithm), (args.right, args.right_algorithm))
    ]
    counts = Counter()
    output = args.csv.open("x", newline="", encoding="utf-8") if args.csv else nullcontext()
    with output as stream, env:
        writer = csv.writer(stream) if stream else None
        if writer:
            writer.writerow(("map", "seed", "player_1_policy", "player_2_policy", "winner", "steps"))
        for seed in range(args.seed, args.seed + args.pairs):
            for sides in ((0, 1), (1, 0)):
                snapshots = env.reset(seed)
                for policy in policies:
                    policy.reset()
                winner = None
                while winner is None:
                    actions = [
                        policies[index].act(snapshot) for index, snapshot in zip(sides, snapshots)
                    ]
                    winner, snapshots = env.step(actions)
                labels = ("A", "B")
                result = "draw" if winner == -1 else labels[sides[winner]]
                counts[result] += 1
                print(f"{args.map} seed={seed} P1={labels[sides[0]]} winner={result} steps={env.steps}", flush=True)
                if writer:
                    writer.writerow((args.map, seed, labels[sides[0]], labels[sides[1]], result, env.steps))
                    stream.flush()
    played = args.pairs * 2
    print(f"A: {args.left}\nB: {args.right}")
    print(f"A wins {counts['A']}/{played} ({counts['A'] / played:.1%}), "
          f"B wins {counts['B']}/{played} ({counts['B'] / played:.1%}), draws {counts['draw']}/{played}")


if __name__ == "__main__":
    main()
