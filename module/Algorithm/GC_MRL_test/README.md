# GC_MRL_test

This experiment changes only how each independent GC-MRL worker receives its
goal. The original worker concatenates `observation` and `goal` before its first
linear layer. Here the worker encodes the observation, then applies

`features' = ReLU(features * (1 + gamma(goal)) + beta(goal))`

before its LSTM layer. The goal-to-FiLM affine projection starts at zero, so
the initial modulation is the identity. Each worker has its own LSTM hidden
and cell state; both reset at episode boundaries. Actor and value heads both
use the goal-conditioned recurrent representation. `use_rnn: true` is required.

Manager architecture, goal schedule, cosine intrinsic reward, PPO/value losses,
and other training hyperparameters are inherited from GC_MRL. Both action selection
and PPO replay use the same FiLM worker, including the frozen old policy.

Select `algorithm: gc_mrl_test` in `scripts/smac_feudal/training_config.yaml`
or pass `--algorithm gc_mrl_test` to `train.py`. A separate run directory and
checkpoint are created; GC_MRL_test checkpoints are marked as FiLM-LSTM.
