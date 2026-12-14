"""Periodic checkpoint retention leaves valuable named checkpoints intact."""

import shutil
import unittest
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from scripts.smac_feudal.checkpoint_retention import (
    periodic_checkpoints_to_prune,
    prune_periodic_checkpoints,
)


@contextmanager
def checkpoint_test_directory():
    workspace = Path(__file__).resolve().parents[1]
    directory = workspace / "tests" / f"checkpoint_case_{uuid4().hex}"
    directory.mkdir()
    resolved = directory.resolve()
    if not resolved.is_relative_to(workspace):
        raise RuntimeError("Test directory escaped the workspace")
    try:
        yield resolved
    finally:
        shutil.rmtree(resolved)


class CheckpointRetentionTests(unittest.TestCase):
    def test_keeps_two_newest_per_replica_and_named_checkpoints(self):
        with checkpoint_test_directory() as directory:
            for name in (
                "episode_100.pt", "episode_200.pt", "episode_300.pt",
                "replica_0_episode_100.pt", "replica_0_episode_300.pt",
                "replica_0_episode_200.pt", "replica_1_episode_100.pt",
                "best_win_rate.pt", "final.pt", "replica_0_best_win_rate.pt",
            ):
                (directory / name).write_bytes(b"checkpoint")
            expected = {"episode_100.pt", "replica_0_episode_100.pt"}
            preview = periodic_checkpoints_to_prune(directory, 2)
            self.assertEqual({path.name for path in preview}, expected)
            self.assertTrue(all(path.exists() for path in preview))
            removed = prune_periodic_checkpoints(directory, 2)
            self.assertEqual({path.name for path in removed}, expected)
            self.assertFalse(any(path.exists() for path in removed))
            for name in ("best_win_rate.pt", "final.pt", "replica_0_best_win_rate.pt"):
                self.assertTrue((directory / name).exists())

    def test_invalid_retention_is_rejected_before_deletion(self):
        with checkpoint_test_directory() as directory:
            path = directory / "episode_100.pt"
            path.write_bytes(b"checkpoint")
            with self.assertRaisesRegex(ValueError, "keep_last"):
                prune_periodic_checkpoints(directory, 0)
            self.assertTrue(path.exists())


if __name__ == "__main__":
    unittest.main()
