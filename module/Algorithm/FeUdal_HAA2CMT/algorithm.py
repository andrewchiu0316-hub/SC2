import os

from module.Algorithm.FeUdal_HAA2C.algorithm import Algorithm as BaseFeudalAlgorithm
from module.Algorithm.FeUdal_HAA2CMT.model import TaskFiLMManager


class Algorithm(BaseFeudalAlgorithm):
    """Shared FeUdal workers and critics, with a task-FiLM manager."""

    CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")

    def __init__(self, action_num, **kwargs):
        self.n_tasks = int(kwargs.pop("n_tasks"))
        self.task_maps = list(kwargs.pop("task_maps"))
        if self.n_tasks < 2:
            raise ValueError("feudal_haa2cMT requires at least two maps")
        if len(self.task_maps) != self.n_tasks:
            raise ValueError("Task map count does not match n_tasks")
        super().__init__(action_num, **kwargs)

    def _make_manager(self, state_dim, n_agents, hidden_dim, goal_dim):
        return TaskFiLMManager(
            state_dim=state_dim - self.n_tasks,
            n_tasks=self.n_tasks,
            n_agents=n_agents,
            hidden_dim=hidden_dim,
            goal_dim=goal_dim,
        )

    def save_model(self, checkpoint):
        checkpoint = super().save_model(checkpoint)
        checkpoint["n_tasks"] = self.n_tasks
        checkpoint["task_maps"] = self.task_maps
        return checkpoint

    def load_model(self, checkpoint):
        if int(checkpoint.get("n_tasks", -1)) != self.n_tasks:
            raise ValueError("Checkpoint task count differs from this run")
        if checkpoint.get("task_maps") != self.task_maps:
            raise ValueError("Checkpoint task map order differs from this run")
        return super().load_model(checkpoint)
