# FeUdal HAA2C goal concatenation experiment

This variant keeps the `FeUdal_HAA2C` manager, worker intrinsic value heads, intrinsic reward,
advantage mixing, and sequential worker updates. Each independent worker actor
concatenates its local observation with its manager goal before the first MLP
layer. It has no worker FiLM layer. Its LSTM output feeds action and intrinsic
value heads, like the base worker.

The intrinsic reward still uses `cos(z_next - z, goal)`. Here `z` comes from the
same trainable worker encoder with a zero goal input, so its value depends only
on the observation while the policy uses the actual goal. The worker actor
optimizer trains those encoder weights through the policy path; intrinsic
reward calculation itself runs without gradients.

Select `algorithm: feudal_haa2c_test` in
`scripts/smac_feudal/training_config.yaml` or pass
`--algorithm feudal_haa2c_test` to `train.py`. This variant has its own
`config.yaml`; it starts with the current base algorithm's hyperparameters.
Its worker checkpoints are structurally different from FiLM worker checkpoints.
