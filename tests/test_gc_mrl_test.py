"""FiLM worker conditioning and GC-MRL training without StarCraft II."""

import math
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from module.Algorithm.GC_MRL_test.algorithm import Algorithm
from module.Algorithm.GC_MRL.algorithm import Algorithm as OriginalAlgorithm
from module.Algorithm.GC_MRL_test.model import FiLMNonSharedWorkers
from Tools import utils


class GCMRLFiLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config = utils.load_config(
            Path(__file__).resolve().parents[1] / "module/Algorithm/GC_MRL_test/config.yaml"
        )

    def agent(self):
        config = dict(self.config)
        config.update(hidden_dim=8, batch_size=1, epochs=1, c_step=2)
        with patch("module.Algorithm.GC_MRL.algorithm.utils.load_config", return_value=config), \
                patch("torch.cuda.is_available", return_value=False):
            return Algorithm(3, n_agents=2, state_dim=4, state_g_dim=6,
                             episode_limit=2, rollout_steps=2)

    def test_goal_modulates_features_without_concatenating_inputs(self):
        workers = FiLMNonSharedWorkers(2, 4, 4, 8, 3, True)
        self.assertIsInstance(workers.agents[0].rnn, torch.nn.LSTMCell)
        self.assertEqual(workers.agents[0].obs_encoder.in_features, 4)
        observation = torch.tensor([[[0.2, -0.1, 0.4, 0.3],
                                     [0.1, 0.3, -0.2, 0.5]]])
        goal_a = torch.zeros(1, 2, 4)
        goal_b = torch.ones(1, 2, 4)
        # Learned FiLM parameters must be able to change the same observation's output.
        with torch.no_grad():
            for worker in workers.agents:
                worker.goal_affine.weight.fill_(0.3)
        logits_a, values_a, hidden_a = workers(observation, goal_a)
        logits_b, values_b, _ = workers(observation, goal_b)
        self.assertEqual(tuple(logits_a.shape), (1, 2, 3))
        self.assertEqual(tuple(values_a.shape), (1, 2, 1))
        self.assertEqual(tuple(hidden_a.shape), (1, 2, 2, 8))
        self.assertFalse(torch.allclose(logits_a, logits_b))
        self.assertFalse(torch.allclose(values_a, values_b))
        logits_with_memory, _, _ = workers(observation, goal_a, hidden_a)
        self.assertFalse(torch.allclose(logits_a, logits_with_memory))

    def test_rollout_update_trains_film_and_syncs_old_workers(self):
        torch.manual_seed(19)
        agent = self.agent()
        obs = np.array([[[0.2, -0.1, 0.4, 0.3],
                         [0.1, 0.3, -0.2, 0.5]]], dtype=np.float32)
        state = np.arange(6, dtype=np.float32)[None] * 0.1
        available = np.ones((1, 2, 3), dtype=np.bool_)
        alive = np.ones((1, 2), dtype=np.float32)
        before = agent.workers.agents[0].goal_affine.weight.detach().clone()
        for step in range(2):
            actions = agent.sample_actions_batch(obs, state, alive, available)
            self.assertEqual(actions.shape, (1, 2))
            next_obs = obs + 0.2
            next_state = state + 0.1
            agent.store_transition_batch(
                [1.0 - step * 0.5], [step == 1],
                next_global_states=next_state, next_local_states=next_obs,
            )
            obs, state = next_obs, next_state
        self.assertEqual(agent.update_count, 1)
        self.assertTrue(torch.count_nonzero(agent._worker_hidden) == 0)
        self.assertTrue(math.isfinite(agent.last_actor_loss))
        self.assertFalse(torch.equal(before, agent.workers.agents[0].goal_affine.weight))
        for current, old in zip(agent.workers.parameters(), agent.old_workers.parameters()):
            torch.testing.assert_close(current, old)
        checkpoint = agent.save_model({})
        self.assertEqual(checkpoint["gc_mrl_worker_conditioning"], "film_lstm")

    def test_original_gc_mrl_keeps_concat_worker_path(self):
        config = dict(self.config)
        config.update(hidden_dim=8, use_rnn=False)
        with patch("module.Algorithm.GC_MRL.algorithm.utils.load_config", return_value=config), \
                patch("torch.cuda.is_available", return_value=False):
            original = OriginalAlgorithm(3, n_agents=2, state_dim=4,
                                         state_g_dim=6, episode_limit=2)
        obs = torch.randn(1, 2, 4)
        goals = torch.randn(1, 2, 4)
        hidden = original.workers.initial_hidden(1, original.device)
        actual = original._worker_forward(original.workers, obs, goals, hidden)
        expected = original.workers(torch.cat([obs, goals], dim=-1), hidden)
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference)


if __name__ == "__main__":
    unittest.main()
