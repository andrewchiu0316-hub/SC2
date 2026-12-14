"""Goal-concatenation worker checks without starting StarCraft II."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from module.Algorithm.FeUdal_HAA2C_test.algorithm import Algorithm
from module.Algorithm.FeUdal_HAA2C_test.model import ConcatGoalWorkerActor
from Tools import utils


class ConcatGoalWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_goal_enters_policy_and_observation_latent_stays_goal_free(self):
        worker = ConcatGoalWorkerActor(5, 8, 8, 4)
        self.assertFalse(hasattr(worker, "film"))
        self.assertEqual(worker.state_encoder.network[0].in_features, 13)
        obs = torch.randn(1, 1, 5)
        goal = torch.randn(1, 1, 8, requires_grad=True)
        torch.testing.assert_close(
            worker.state_encoder(obs),
            worker.state_encoder(obs, torch.zeros_like(goal)),
        )
        logits, _ = worker(obs, goal, worker.init_hidden(1, torch.device("cpu")))
        logits.sum().backward()
        self.assertGreater(goal.grad.abs().sum().item(), 0)
        self.assertGreater(
            worker.state_encoder.network[0].weight.grad[:, :5].abs().sum().item(), 0
        )

    def test_parallel_rollout_updates_concat_workers(self):
        config = utils.load_config(
            Path(__file__).resolve().parents[1]
            / "module/Algorithm/FeUdal_HAA2C_test/config.yaml"
        )
        config.update(
            worker_hidden_dim=8,
            manager_hidden_dim=12,
            intrinsic_hidden_dim=8,
            manager_c_steps=2,
            worker_update_steps=2,
            a2c_epoch=1,
            critic_epoch=1,
            intrinsic_critic_epoch=1,
        )
        with patch(
            "module.Algorithm.FeUdal_HAA2C.algorithm.utils.load_config",
            return_value=config,
        ), patch("torch.cuda.is_available", return_value=False):
            agent = Algorithm(
                4, n_agents=2, state_dim=5, state_g_dim=7, rollout_steps=2
            )
        self.assertTrue(all(isinstance(worker, ConcatGoalWorkerActor) for worker in agent.workers))
        obs = np.zeros((2, 2, 5), dtype=np.float32)
        state = np.zeros((2, 7), dtype=np.float32)
        alive = np.ones((2, 2), dtype=np.bool_)
        available = np.ones((2, 2, 4), dtype=np.bool_)
        for _ in range(2):
            agent.sample_actions_batch(obs, state, alive, available)
            agent.store_transition_batch(
                np.array([1.0, 0.5], dtype=np.float32),
                np.array([False, False]),
                next_global_states=state,
                next_local_states=obs,
                next_alive_masks=alive,
            )
        agent.train(next_global_state=state)
        self.assertEqual(agent.worker_update_count, 1)
        self.assertTrue(np.isfinite(agent.last_loss_worker))


if __name__ == "__main__":
    unittest.main()
