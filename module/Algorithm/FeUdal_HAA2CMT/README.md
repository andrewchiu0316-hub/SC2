# FeUdal HAA2C MT

Multi-map variant of `FeUdal_HAA2C`. One manager and one set of heterogeneous
dual-head workers are shared across maps. The
manager receives the padded SMAC global state plus a one-hot task ID. Before
the manager's state MLP, it computes task-specific FiLM parameters and applies

`state' = state * (1 + gamma(task_id)) + beta(task_id)`.

The resulting representation passes through the original manager MLP, LSTM,
goal head, and shared external value head. Worker goal FiLM, intrinsic reward,
mixed advantages, sequential HAA2C factor, and optimizer losses follow the
original FeUdal HAA2C implementation. The separate `config.yaml` starts with
the same hyperparameters as that implementation.

In `scripts/smac_feudal/training_config.yaml`, choose
`algorithm: feudal_haa2cmt` and `maps: [8m, 3s5z, 8m_vs_9m]`, then run
`scripts/smac_feudal/run_train.ps1`. Parallel environments start on maps in
round-robin order and keep that map for the whole run, so SC2 does not need
to relaunch at every episode boundary. Every rollout update trains the shared
network from both maps' experiences. Set `n_rollout_threads` to at least the
number of maps.

Observations and global states are zero-padded to the largest dimensions of
the configured maps. Action masks preserve each map's valid actions; extra
agent slots are inactive. The task ID is appended after the padded global
state and is used by the manager FiLM. `task_metrics.csv` stores each map's
episode return and its own rolling win rate. `task_performance.png` and the
return/win-rate panels of `training_metrics.png` show one curve per map;
`training_metrics_<map>.png` shows an individual map. Checkpoints store the
ordered map list and reject a resume using a different task order.

Run `scripts/smac_feudal/view_charts.ps1` to compare maps in the chart GUI.
Choose `全部地圖` to display one line per map for return, win rate, episode
length, kills, and survivors, or choose one map from the dropdown. The offline
plotter also accepts `--map 3s5z` or `--map 8m` to save a selected-map chart.
Advantage logs are currently aggregated across maps and cannot be filtered.
