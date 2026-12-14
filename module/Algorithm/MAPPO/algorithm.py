"""SMAC adapter for marlbenchmark/on-policy's feed-forward MAPPO."""

from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch

from module.Algorithm.base_algorithm import BaseAlgorithm

SOURCE = Path(__file__).resolve().parents[3] / "vendor" / "mappo"
if not (SOURCE / "onpolicy").is_dir():
    raise ImportError(f"Clone https://github.com/marlbenchmark/on-policy into {SOURCE}")
sys.path.insert(0, str(SOURCE))

from onpolicy.algorithms.r_mappo.algorithm.rMAPPOPolicy import R_MAPPOPolicy
from onpolicy.algorithms.r_mappo.r_mappo import R_MAPPO
from onpolicy.config import get_config
from onpolicy.utils.shared_buffer import SharedReplayBuffer


class Discrete(NamedTuple):
    n: int


class Algorithm(BaseAlgorithm):
    def __init__(self, action_num, **kwargs):
        super().__init__()
        self.args = get_config().parse_args([])
        self.args.algorithm_name = "mappo"
        self.args.use_recurrent_policy = False
        self.args.use_naive_recurrent_policy = False
        self.args.use_proper_time_limits = False
        self.args.ppo_epoch = 10
        self.n_agents = kwargs["n_agents"]
        self.obs_space = [kwargs["state_dim"]]
        self.state_space = [kwargs["state_g_dim"]]
        self.act_space = Discrete(action_num)
        self.policy = R_MAPPOPolicy(
            self.args, self.obs_space, self.state_space, self.act_space, self.device
        )
        self.trainer = R_MAPPO(self.args, self.policy, self.device)
        self.buffer = []
        self.update_count = 0
        self.last_factor_mean = 1.0
        self.last_actor_loss = self.last_critic_loss = 0.0

    def _central_input(self, state):
        return np.repeat(np.asarray(state, dtype=np.float32)[:, None], self.n_agents, axis=1)

    @torch.no_grad()
    def sample_actions_batch(self, local_states, global_states, alive_masks, available_actions,
                             deterministic=False):
        obs = np.asarray(local_states, dtype=np.float32)
        available = np.asarray(available_actions, dtype=np.float32)
        state = self._central_input(global_states)
        flat = obs.shape[0] * self.n_agents
        hidden = np.zeros((flat, self.args.recurrent_N, self.args.hidden_size), dtype=np.float32)
        masks = np.ones((flat, 1), dtype=np.float32)
        values, actions, log_probs, _, _ = self.policy.get_actions(
            state.reshape(flat, -1), obs.reshape(flat, -1), hidden, hidden, masks,
            available.reshape(flat, -1), deterministic=deterministic,
        )
        shape = (obs.shape[0], self.n_agents, 1)
        actions = actions.cpu().numpy().reshape(shape)
        self.sample = (state, obs.copy(), available.copy(), np.asarray(alive_masks).copy(),
                       actions, values.cpu().numpy().reshape(shape),
                       log_probs.cpu().numpy().reshape(shape))
        return actions[..., 0]

    def sample_action(self, *args, **kwargs):
        raise ValueError("MAPPO uses the parallel SMAC entry point")

    def store_transition_batch(self, rewards, dones, **kwargs):
        self.buffer.append((*self.sample, np.asarray(rewards), np.asarray(dones)))

    def train(self, next_global_state):
        if not self.buffer:
            return
        self.args.episode_length = len(self.buffer)
        self.args.n_rollout_threads = len(next_global_state)
        rollout = SharedReplayBuffer(
            self.args, self.n_agents, self.obs_space, self.state_space, self.act_space,
        )
        for t, (state, obs, avail, alive, actions, values, logs, rewards, dones) in enumerate(self.buffer):
            rollout.share_obs[t] = state
            rollout.obs[t] = obs
            rollout.available_actions[t] = avail
            rollout.active_masks[t] = alive[..., None]
            rollout.actions[t] = actions
            rollout.value_preds[t] = values
            rollout.action_log_probs[t] = logs
            rollout.rewards[t] = rewards[:, None, None]
            rollout.masks[t + 1] = (~dones.astype(bool))[:, None, None]
        with torch.no_grad():
            central = self._central_input(next_global_state)
            hidden = rollout.rnn_states_critic[-1]
            values = self.policy.get_values(
                central.reshape(-1, central.shape[-1]),
                hidden.reshape(-1, *hidden.shape[-2:]),
                rollout.masks[-1].reshape(-1, 1),
            )
            rollout.compute_returns(values.cpu().numpy().reshape(rollout.value_preds[-1].shape),
                                    self.trainer.value_normalizer)
        info = self.trainer.train(rollout)
        self.last_actor_loss = info["policy_loss"]
        self.last_critic_loss = info["value_loss"]
        self.update_count += 1
        self.buffer.clear()

    def finalize_training(self, next_global_state, **kwargs):
        self.train(next_global_state)

    def save_model(self, checkpoint):
        checkpoint.update(
            mappo_actor=self.policy.actor.state_dict(),
            mappo_critic=self.policy.critic.state_dict(),
            actor_optimizer=self.policy.actor_optimizer.state_dict(),
            critic_optimizer=self.policy.critic_optimizer.state_dict(),
            value_normalizer=self.trainer.value_normalizer.state_dict(),
            mappo_updates=self.update_count,
        )
        return checkpoint

    def load_model(self, checkpoint):
        self.policy.actor.load_state_dict(checkpoint["mappo_actor"])
        self.policy.critic.load_state_dict(checkpoint["mappo_critic"])
        self.trainer.value_normalizer.load_state_dict(checkpoint["value_normalizer"])
        for key in ("actor_optimizer", "critic_optimizer"):
            if key in checkpoint:
                getattr(self.policy, key).load_state_dict(checkpoint[key])
        self.update_count = checkpoint.get("mappo_updates", 0)
