from __future__ import annotations

import multiprocessing as mp
import time
import traceback

import numpy as np


def _snapshot(env):
    observations = np.asarray(env.get_obs(), dtype=np.float32)
    global_state = np.asarray(env.get_state(), dtype=np.float32)
    available_actions = np.asarray(env.get_avail_actions(), dtype=np.bool_)
    return observations, global_state, available_actions


def _padded_env_info(task_infos, task_count):
    info = {
        key: max(task[key] for task in task_infos)
        for key in ("n_agents", "n_actions", "obs_shape", "state_shape", "episode_limit")
    }
    info["state_shape"] += task_count
    return info


def _pad_task_snapshot(snapshot, info, task_id, task_count):
    obs, state, available = snapshot
    padded_obs = np.zeros((info["n_agents"], info["obs_shape"]), dtype=np.float32)
    padded_obs[:obs.shape[0], :obs.shape[1]] = obs
    padded_state = np.zeros(info["state_shape"], dtype=np.float32)
    padded_state[:state.size] = state
    padded_state[-task_count + task_id] = 1.0
    padded_available = np.zeros((info["n_agents"], info["n_actions"]), dtype=np.bool_)
    padded_available[:available.shape[0], :available.shape[1]] = available
    padded_available[available.shape[0]:, 0] = True
    return padded_obs, padded_state, padded_available


def _restart_and_reset(env, env_factory, env_kwargs):
    """Replace a broken SC2 controller and return a ready-to-step environment."""
    try:
        env.close()
    except Exception:
        pass
    last_error = None
    for attempt in range(3):
        candidate = None
        try:
            print(
                f"[SMAC worker] restarting {env_kwargs.get('map_name', 'SC2')} "
                f"(attempt {attempt + 1}/3)",
                flush=True,
            )
            candidate = env_factory(**env_kwargs)
            candidate.reset()
            return candidate
        except Exception:
            last_error = traceback.format_exc()
            if candidate is not None:
                try:
                    candidate.close()
                except Exception:
                    pass
            if attempt < 2:
                time.sleep(2**attempt)
    raise RuntimeError("SC2 failed to restart after 3 attempts:\n" + str(last_error))


def _is_ended_controller_error(error: Exception) -> bool:
    """Recognize transient SC2 end/restart failures safe to recover per worker."""
    # SMAC catches the original Status.ended error and tries full_restart().
    # If that launch fails, the outer exception can instead be ConnectError;
    # the original protocol error survives only in the exception chain.
    pending = [error]
    seen = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        message = str(current)
        if (
            "Status.ended" in message
            or "InvalidMapData" in message
            or "TempLaunchMap" in message
            or (current.__class__.__name__ == "ProtocolError" and "actions" in message)
        ):
            return True
        pending.extend(
            nested for nested in (current.__cause__, current.__context__)
            if nested is not None
        )
    return False


def _serialize_sc2_launch(env_factory, launch_lock):
    """Serialize SC2 game creation, including SMAC's internal full_restart()."""

    class SerializedLaunchEnv(env_factory):
        def _launch(self):
            with launch_lock:
                return super()._launch()

    return SerializedLaunchEnv


def _worker(remote, parent_remote, env_kwargs, launch_lock):
    parent_remote.close()
    env = None
    try:
        from scripts.smac_feudal.spawn_env import TrainingSC2Env

        env_factory = _serialize_sc2_launch(TrainingSC2Env, launch_lock)
        env = env_factory(**env_kwargs)
        while True:
            command, payload = remote.recv()
            if command == "get_env_info":
                result = env.get_env_info()
            elif command == "reset":
                last_error = None
                for attempt in range(3):
                    try:
                        if env is None:
                            env = env_factory(**env_kwargs)
                        env.reset()
                        last_error = None
                        break
                    except Exception:
                        last_error = traceback.format_exc()
                        if env is not None:
                            try:
                                env.close()
                            except Exception:
                                pass
                        env = None
                        if attempt < 2:
                            time.sleep(2 ** attempt)
                if last_error is not None:
                    raise RuntimeError(
                        "SC2 failed to start after 3 attempts:\n" + last_error
                    )
                result = _snapshot(env)
            elif command == "step":
                try:
                    reward, terminated, info = env.step(payload)
                    result = (float(reward), bool(terminated), info, *_snapshot(env))
                except Exception as error:
                    if not _is_ended_controller_error(error):
                        raise
                    # SMAC occasionally reports an ended controller before it
                    # reports ``terminated=True``. Treat it as a zero-reward
                    # terminal transition and restart only this worker.
                    env = _restart_and_reset(env, env_factory, env_kwargs)
                    info = {
                        "battle_won": False,
                        "dead_enemies": 0,
                        "dead_allies": 0,
                        "episode_limit": True,
                        "sc2_controller_restarted": True,
                    }
                    print("[SMAC worker] recovered SC2 controller/map restart failure", flush=True)
                    result = (0.0, True, info, *_snapshot(env))
            elif command == "save_replay":
                env.save_replay()
                result = None
            elif command == "close":
                remote.send(("ok", None))
                break
            else:
                raise ValueError(f"Unknown vector-environment command: {command}")
            remote.send(("ok", result))
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception:
        try:
            remote.send(("error", traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        if env is not None:
            env.close()
        remote.close()


class SubprocSMACVecEnv:
    """Persistent SMAC environments running in independent spawned processes."""

    def __init__(self, env_kwargs: list[dict], startup_batch_size: int = 2):
        if not env_kwargs:
            raise ValueError("At least one environment is required")
        if startup_batch_size < 1:
            raise ValueError("startup_batch_size must be at least one")
        context = mp.get_context("spawn")
        # SC2 writes every launched game's map to the same TempLaunchMap.SC2Map
        # on Windows. Protect all launch paths, including automatic restarts.
        launch_lock = context.Lock()
        pipes = [context.Pipe() for _ in env_kwargs]
        self.remotes = [pair[0] for pair in pipes]
        worker_remotes = [pair[1] for pair in pipes]
        self.processes = []
        self.startup_batch_size = int(startup_batch_size)
        self.closed = False
        self.task_maps = None
        self.task_ids = None
        self.task_infos = None
        self.padded_info = None
        for remote, worker_remote, kwargs in zip(
            self.remotes, worker_remotes, env_kwargs
        ):
            process = context.Process(
                target=_worker,
                args=(worker_remote, remote, kwargs, launch_lock),
                daemon=True,
            )
            process.start()
            worker_remote.close()
            self.processes.append(process)

    def _receive(self, remote):
        status, payload = remote.recv()
        if status == "error":
            raise RuntimeError(f"SMAC worker failed:\n{payload}")
        return payload

    def get_env_info(self):
        if self.padded_info is not None:
            return self.padded_info
        self.remotes[0].send(("get_env_info", None))
        return self._receive(self.remotes[0])

    def configure_tasks(self, maps: list[str], initial_maps: list[str]):
        """Pad heterogeneous maps while keeping each SC2 process on one map."""
        if len(set(maps)) != len(maps) or len(maps) < 2:
            raise ValueError("Multi-task maps must contain at least two unique names")
        if len(initial_maps) != len(self.remotes) or set(initial_maps) != set(maps):
            raise ValueError("Each task must have an initial environment slot")
        for remote in self.remotes:
            remote.send(("get_env_info", None))
        slot_infos = [self._receive(remote) for remote in self.remotes]
        self.task_maps = list(maps)
        self.task_ids = [maps.index(name) for name in initial_maps]
        self.task_infos = {
            name: slot_infos[initial_maps.index(name)] for name in maps
        }
        self.padded_info = _padded_env_info(tuple(self.task_infos.values()), len(maps))

    def _pad_snapshot(self, index, snapshot):
        if self.padded_info is None:
            return snapshot
        return _pad_task_snapshot(
            snapshot, self.padded_info, self.task_ids[index], len(self.task_maps)
        )

    def reset(self):
        snapshots = []
        for start in range(0, len(self.remotes), self.startup_batch_size):
            batch = self.remotes[start : start + self.startup_batch_size]
            for remote in batch:
                remote.send(("reset", None))
            snapshots.extend(self._receive(remote) for remote in batch)
        return self._stack([
            self._pad_snapshot(index, snapshot)
            for index, snapshot in enumerate(snapshots)
        ])

    def reset_at(self, indices):
        indices = list(indices)
        for index in indices:
            self.remotes[index].send(("reset", None))
        return {
            index: self._pad_snapshot(index, self._receive(self.remotes[index]))
            for index in indices
        }

    def step(self, actions):
        for index, (remote, env_actions) in enumerate(zip(self.remotes, actions)):
            if self.task_maps is not None:
                task_info = self.task_infos[self.task_maps[self.task_ids[index]]]
                env_actions = env_actions[: task_info["n_agents"]]
            remote.send(("step", env_actions.tolist()))
        results = [self._receive(remote) for remote in self.remotes]
        rewards, dones, infos, observations, states, available = zip(*results)
        snapshots = [
            self._pad_snapshot(index, (obs, state, actions))
            for index, (obs, state, actions) in enumerate(
                zip(observations, states, available)
            )
        ]
        observations, states, available = zip(*snapshots)
        return (
            np.asarray(rewards, dtype=np.float32),
            np.asarray(dones, dtype=np.bool_),
            list(infos),
            np.stack(observations),
            np.stack(states),
            np.stack(available),
        )

    @staticmethod
    def _stack(snapshots):
        observations, states, available = zip(*snapshots)
        return np.stack(observations), np.stack(states), np.stack(available)

    def save_replay(self):
        for remote in self.remotes:
            remote.send(("save_replay", None))
        for remote in self.remotes:
            self._receive(remote)

    def close(self):
        if self.closed:
            return
        for remote, process in zip(self.remotes, self.processes):
            if process.is_alive():
                try:
                    remote.send(("close", None))
                except (EOFError, BrokenPipeError, OSError):
                    # A worker which failed during reset has already closed
                    # its side of the pipe.  Continue cleaning up the other
                    # workers instead of masking the original SC2 failure.
                    pass
        for remote, process in zip(self.remotes, self.processes):
            if process.is_alive():
                try:
                    self._receive(remote)
                except (EOFError, BrokenPipeError):
                    pass
            remote.close()
        for process in self.processes:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        self.closed = True
