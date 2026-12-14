import torch
import torch.nn as nn

from module.Algorithm.FeUdal_HAA2C.model.model import FeudalManager


class TaskFiLMManager(FeudalManager):
    """Apply task-specific affine modulation to the global state before its MLP."""

    def __init__(self, state_dim, n_tasks, n_agents, hidden_dim, goal_dim):
        super().__init__(state_dim, n_agents, hidden_dim, goal_dim)
        self.state_dim = int(state_dim)
        self.n_tasks = int(n_tasks)
        self.task_film = nn.Linear(self.n_tasks, 2 * self.state_dim, bias=False)
        # At initialization every task sees the same raw state; training learns
        # the task-dependent scale and shift.
        nn.init.zeros_(self.task_film.weight)

    def forward(self, state_with_task, hidden):
        if state_with_task.shape[-1] != self.state_dim + self.n_tasks:
            raise ValueError("Expected padded global state followed by task one-hot")
        state = state_with_task[..., : self.state_dim]
        task = state_with_task[..., self.state_dim :]
        gamma, beta = torch.chunk(self.task_film(task), 2, dim=-1)
        modulated_state = state * (1.0 + gamma) + beta
        return super().forward(modulated_state, hidden)
