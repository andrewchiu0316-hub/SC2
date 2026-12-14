"""GC-MRL with FiLM worker goal conditioning instead of concatenation."""

import os

from module.Algorithm.GC_MRL.algorithm import Algorithm as BaseGCMRLAlgorithm
from module.Algorithm.GC_MRL_test.model import FiLMNonSharedWorkers


class Algorithm(BaseGCMRLAlgorithm):
    CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")

    def _make_workers(self):
        return FiLMNonSharedWorkers(
            self.n_agents,
            self.obs_dim,
            self.goal_dim,
            int(self.cfg["hidden_dim"]),
            self.n_actions,
            bool(self.cfg["use_rnn"]),
        )

    def _worker_forward(self, workers, obs, goals, hidden):
        return workers(obs, goals, hidden)

    def save_model(self, checkpoint):
        checkpoint = super().save_model(checkpoint)
        checkpoint["gc_mrl_worker_conditioning"] = "film_lstm"
        return checkpoint

    def load_model(self, checkpoint):
        if checkpoint.get("gc_mrl_worker_conditioning") != "film_lstm":
            raise ValueError("Checkpoint is not from GC_MRL_test FiLM-LSTM workers")
        return super().load_model(checkpoint)
