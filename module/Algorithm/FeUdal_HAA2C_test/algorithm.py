"""FeUdal HAA2C variant with concatenated worker goal inputs."""

import os

from module.Algorithm.FeUdal_HAA2C.algorithm import Algorithm as BaseFeudalAlgorithm
from module.Algorithm.FeUdal_HAA2C_test.model import ConcatGoalWorkerActor


class Algorithm(BaseFeudalAlgorithm):
    CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")

    def _make_worker(self, obs_dim, goal_dim, hidden_dim, n_actions):
        return ConcatGoalWorkerActor(obs_dim, goal_dim, hidden_dim, n_actions)
