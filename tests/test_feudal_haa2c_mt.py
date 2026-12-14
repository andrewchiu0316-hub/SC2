"""Multi-map FeUdal checks that do not need a StarCraft II process."""

import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from module.Algorithm.FeUdal_HAA2CMT.algorithm import Algorithm
from module.Algorithm.FeUdal_HAA2CMT.model import TaskFiLMManager
from Tools import utils
from scripts.smac_feudal.parallel_env import SubprocSMACVecEnv


class FakeRemote:
    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = []

    def send(self, value):
        self.sent.append(value)

    def recv(self):
        return "ok", self.responses.pop(0)


class MultiTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config = utils.load_config(
            Path(__file__).resolve().parents[1]
            / "module/Algorithm/FeUdal_HAA2CMT/config.yaml"
        )

    def test_map_padding_and_reset_keeps_task(self):
        first = {"n_agents": 2, "n_actions": 5, "obs_shape": 6,
                 "state_shape": 8, "episode_limit": 20}
        second = {"n_agents": 1, "n_actions": 4, "obs_shape": 3,
                  "state_shape": 5, "episode_limit": 10}
        next_snapshot = (
            np.ones((1, 3), dtype=np.float32),
            np.ones(5, dtype=np.float32),
            np.ones((1, 4), dtype=np.bool_),
        )
        first_snapshot = (
            np.ones((2, 6), dtype=np.float32),
            np.ones(8, dtype=np.float32),
            np.ones((2, 5), dtype=np.bool_),
        )
        env = object.__new__(SubprocSMACVecEnv)
        env.remotes = [FakeRemote([first, first_snapshot]), FakeRemote([second])]
        env.task_maps = env.task_ids = env.task_infos = env.padded_info = None
        env.configure_tasks(["3s5z", "8m"], ["3s5z", "8m"])
        self.assertEqual(env.get_env_info()["state_shape"], 10)
        padded = env._pad_snapshot(1, next_snapshot)
        self.assertEqual(padded[0].shape, (2, 6))
        self.assertEqual(padded[2].shape, (2, 5))
        self.assertEqual(padded[1][-2:].tolist(), [0.0, 1.0])
        self.assertFalse(padded[2][1, 1:].any())
        reset = env.reset_at([0])[0]
        self.assertEqual(env.remotes[0].sent[-1], ("reset", None))
        self.assertEqual(env.task_ids, [0, 1])
        self.assertEqual(reset[1][-2:].tolist(), [1.0, 0.0])

    def test_task_film_changes_manager_input_and_receives_gradient(self):
        manager = TaskFiLMManager(7, 2, 2, 8, 8)
        states = torch.zeros(1, 2, 9)
        states[..., :7] = 0.5
        states[0, 0, -2] = 1.0
        states[0, 1, -1] = 1.0
        with torch.no_grad():
            manager.task_film.weight[7, 0] = 2.0
        hidden = manager.init_hidden(2, torch.device("cpu"))
        goals, values, _ = manager(states, hidden)
        self.assertFalse(torch.allclose(values[0, 0], values[0, 1]))
        (values.sum() + goals.sum()).backward()
        self.assertGreater(manager.task_film.weight.grad.abs().sum().item(), 0)

    def test_chart_gui_separates_and_filters_map_returns_and_wins(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from scripts.smac_feudal import chart_gui

        run = Path("synthetic_mt_run")
        rows = [
            {"episode": 1, "environment_steps": 10, "return": 2, "rolling_win_rate": 0},
            {"episode": 2, "environment_steps": 20, "return": 8, "rolling_win_rate": 0.5},
        ]
        grouped = {
            "3s5z": [{"environment_steps": 10, "return": 2, "rolling_win_rate": 0}],
            "8m": [{"environment_steps": 20, "return": 8, "rolling_win_rate": 1}],
        }
        app = object.__new__(chart_gui.ChartApp)
        app.checked = {run}
        app.plot_options = {
            key: SimpleNamespace(get=lambda key=key: key in {"return", "rolling_win_rate"})
            for key, _ in chart_gui.PLOT_OPTIONS
        }
        app.figure = Figure()
        app.canvas = FigureCanvasAgg(app.figure)
        app.status = SimpleNamespace(config=lambda **kwargs: None)
        with patch.object(chart_gui, "read_rows", return_value=rows), patch.object(
            chart_gui, "read_task_rows", return_value=grouped
        ), patch.object(chart_gui.messagebox, "showerror", side_effect=AssertionError):
            app.map_filter = SimpleNamespace(get=lambda: chart_gui.ALL_MAPS_LABEL)
            app.show_selected()
            for axis in app.figure.axes:
                labels = {line.get_label() for line in axis.lines}
                self.assertIn("3s5z", labels)
                self.assertIn("8m", labels)
            app.map_filter = SimpleNamespace(get=lambda: "8m")
            app.show_selected()
            for axis in app.figure.axes:
                labels = {line.get_label() for line in axis.lines}
                self.assertIn("8m", labels)
                self.assertNotIn("3s5z", labels)

    def test_shared_model_trains_mixed_task_rollout_and_checks_checkpoint(self):
        config = copy.deepcopy(self.config)
        config.update(worker_hidden_dim=8, manager_hidden_dim=12,
                      intrinsic_hidden_dim=8, manager_c_steps=2,
                      worker_update_steps=2, a2c_epoch=1,
                      critic_epoch=1, intrinsic_critic_epoch=1)
        with patch(
            "module.Algorithm.FeUdal_HAA2C.algorithm.utils.load_config",
            return_value=config,
        ), patch("torch.cuda.is_available", return_value=False):
            agent = Algorithm(
                4, n_agents=2, state_dim=5, state_g_dim=9,
                n_tasks=2, task_maps=["3s5z", "8m"], rollout_steps=2,
            )
            obs = np.zeros((2, 2, 5), dtype=np.float32)
            state = np.zeros((2, 9), dtype=np.float32)
            state[:, :7] = 0.25
            state[0, -2] = state[1, -1] = 1.0
            available = np.ones((2, 2, 4), dtype=np.bool_)
            alive = np.ones((2, 2), dtype=np.bool_)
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
            saved = agent.save_model({})
            agent.load_model(saved)
            saved["task_maps"] = ["8m", "3s5z"]
            with self.assertRaisesRegex(ValueError, "order"):
                agent.load_model(saved)


if __name__ == "__main__":
    unittest.main()
