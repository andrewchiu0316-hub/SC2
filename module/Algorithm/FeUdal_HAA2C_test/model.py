"""Worker policy conditioned by concatenating observation and goal."""

import torch
import torch.nn as nn


class GoalConcatEncoder(nn.Module):
    """Share an observation encoder between the policy and intrinsic reward."""

    def __init__(self, obs_dim: int, goal_dim: int, hidden_dim: int):
        super().__init__()
        self.goal_dim = goal_dim
        self.network = nn.Sequential(
            nn.Linear(obs_dim + goal_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

    def forward(self, observation, goal=None):
        # A zero goal gives the intrinsic reward an observation-only z.
        # The same encoder weights receive gradients from the worker policy.
        if goal is None:
            goal = observation.new_zeros(*observation.shape[:-1], self.goal_dim)
        return self.network(torch.cat((observation, goal), dim=-1))


class ConcatGoalWorkerActor(nn.Module):
    """Independent worker: concat(obs, goal) -> MLP -> LSTM -> dual heads."""

    def __init__(self, obs_dim: int, goal_dim: int, hidden_dim: int, n_actions: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.state_encoder = GoalConcatEncoder(obs_dim, goal_dim, hidden_dim)
        self.rnn = nn.LSTM(hidden_dim, hidden_dim)
        self.action_head = nn.Linear(hidden_dim, n_actions)
        self.intrinsic_value_head = nn.Linear(hidden_dim, 1)

    def init_hidden(self, batch_size: int, device: torch.device):
        hidden = torch.zeros(1, batch_size, self.hidden_dim, device=device)
        return hidden, torch.zeros_like(hidden)

    def forward(self, observation_sequence, goal_sequence, hidden):
        logits, _, new_hidden = self.forward_with_value(
            observation_sequence, goal_sequence, hidden
        )
        return logits, new_hidden

    def forward_with_value(self, observation_sequence, goal_sequence, hidden):
        features = self.state_encoder(observation_sequence, goal_sequence)
        output, new_hidden = self.rnn(features, hidden)
        return (
            self.action_head(output),
            self.intrinsic_value_head(output).squeeze(-1),
            new_hidden,
        )
