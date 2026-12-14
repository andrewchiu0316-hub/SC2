"""Independent GC-MRL workers with goal-conditioned FiLM and LSTM memory."""

import torch
from torch import nn
from torch.nn import functional as F


class FiLMWorkerAgent(nn.Module):
    def __init__(self, obs_dim: int, goal_dim: int, hidden_dim: int,
                 n_actions: int, use_rnn: bool):
        super().__init__()
        self.hidden_dim = hidden_dim
        if not use_rnn:
            raise ValueError("GC_MRL_test requires use_rnn: true for its LSTM workers")
        self.obs_encoder = nn.Linear(obs_dim, hidden_dim)
        self.goal_affine = nn.Linear(goal_dim, 2 * hidden_dim)
        # Start with the observation features unchanged by the goal.
        nn.init.zeros_(self.goal_affine.weight)
        nn.init.zeros_(self.goal_affine.bias)
        self.rnn = nn.LSTMCell(hidden_dim, hidden_dim)
        self.actor_head = nn.Linear(hidden_dim, n_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, observation: torch.Tensor, goal: torch.Tensor,
                hidden: torch.Tensor | None = None):
        features = F.relu(self.obs_encoder(observation))
        gamma, beta = self.goal_affine(goal).chunk(2, dim=-1)
        modulated = F.relu(features * (1.0 + gamma) + beta)
        if hidden is None:
            hidden = modulated.new_zeros((modulated.shape[0], 2, self.hidden_dim))
        next_hidden, next_cell = self.rnn(modulated, (hidden[:, 0], hidden[:, 1]))
        recurrent_state = torch.stack((next_hidden, next_cell), dim=1)
        return self.actor_head(next_hidden), self.value_head(next_hidden), recurrent_state


class FiLMNonSharedWorkers(nn.Module):
    def __init__(self, n_agents: int, obs_dim: int, goal_dim: int,
                 hidden_dim: int, n_actions: int, use_rnn: bool):
        super().__init__()
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
        self.agents = nn.ModuleList([
            FiLMWorkerAgent(obs_dim, goal_dim, hidden_dim, n_actions, use_rnn)
            for _ in range(n_agents)
        ])

    def initial_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        # Both hidden state and cell state are reset together at episode ends.
        return torch.zeros(batch_size, self.n_agents, 2, self.hidden_dim, device=device)

    def forward(self, observations: torch.Tensor, goals: torch.Tensor,
                hidden: torch.Tensor | None = None):
        if observations.ndim != 3 or goals.ndim != 3:
            raise ValueError("Expected observations and goals [batch, agent, features]")
        if hidden is None:
            hidden = self.initial_hidden(observations.shape[0], observations.device)
        logits, values, hiddens = [], [], []
        for agent_id, agent in enumerate(self.agents):
            agent_logits, agent_value, agent_hidden = agent(
                observations[:, agent_id], goals[:, agent_id], hidden[:, agent_id]
            )
            logits.append(agent_logits.unsqueeze(1))
            values.append(agent_value.unsqueeze(1))
            hiddens.append(agent_hidden.unsqueeze(1))
        return torch.cat(logits, dim=1), torch.cat(values, dim=1), torch.cat(hiddens, dim=1)
