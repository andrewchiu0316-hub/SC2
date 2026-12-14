"""A local two-participant SC2 game with a SMAC view for each team."""

from operator import attrgetter
from uuid import uuid4

import numpy as np
from pysc2 import run_configs
from pysc2.lib import portspicker, run_parallel
from s2clientprotocol import sc2api_pb2 as sc_pb
from smac.env.starcraft2.starcraft2 import StarCraft2Env, races

from scripts.smac_feudal.parallel_env import _snapshot


# Stock opponent IDs ordered by the SMAC custom ally IDs.
UNIT_TYPES = {"8m": (48,), "3s5z": (74, 73), "1c3s5z": (4, 74, 73)}


class DuelEnv:
    def __init__(self, map_name, map_file, step_mul):
        self.views = [StarCraft2Env(map_name=map_name, step_mul=step_mul) for _ in range(2)]
        self.step_mul = step_mul
        self.map_file = map_file
        self.stock_types = UNIT_TYPES[map_name]
        self.map_path = f"SMAC_Duel_{uuid4().hex}.SC2Map"
        self.processes = []
        self.controllers = []
        self.ports = []
        self.parallel = run_parallel.RunParallel(timeout=60)
        self.joined = False

    def __enter__(self):
        try:
            data = self.map_file.read_bytes()
            config = run_configs.get()
            self.ports = portspicker.pick_unused_ports(4)
            for _ in self.views:
                self.processes.append(config.start(want_rgb=False))
                self.controllers.append(self.processes[-1].controller)
            for controller in self.controllers:
                controller.save_map(self.map_path, data)
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, *exc):
        self.close()

    def close(self):
        try:
            for process in reversed(self.processes):
                process.close()
        finally:
            self.parallel.shutdown()
            if self.ports:
                portspicker.return_ports(self.ports)
                self.ports = []

    def reset(self, seed):
        if self.joined:
            self.parallel.run(controller.leave for controller in self.controllers)
        create = sc_pb.RequestCreateGame(
            local_map=sc_pb.LocalMap(map_path=self.map_path),
            random_seed=seed,
            realtime=False,
        )
        for _ in self.controllers:
            create.player_setup.add(type=sc_pb.Participant)
        self.controllers[0].create_game(create)
        join = sc_pb.RequestJoinGame(
            race=races[self.views[0]._agent_race],
            options=sc_pb.InterfaceOptions(raw=True),
            shared_port=0,
            server_ports=sc_pb.PortSet(game_port=self.ports[0], base_port=self.ports[1]),
            client_ports=[sc_pb.PortSet(game_port=self.ports[2], base_port=self.ports[3])],
        )
        joined = self.parallel.run((controller.join_game, join) for controller in self.controllers)
        self.joined = True
        self.player_ids = [result.player_id for result in joined]
        self._set_geometry(self.controllers[0].game_info().start_raw)
        self.steps = 0
        for _ in range(32):
            world = self._observe()
            teams = [
                sorted(
                    (unit for unit in world.values() if unit.owner == player_id),
                    key=attrgetter("unit_type", "pos.x", "pos.y"),
                )
                for player_id in self.player_ids
            ]
            if all(len(team) == view.n_agents for team, view in zip(teams, self.views)):
                break
            self._advance(1)
        else:
            raise RuntimeError("Multiplayer map did not spawn the expected teams")

        custom_types = sorted(
            {unit.unit_type for team in teams for unit in team} - set(self.stock_types)
        )
        if len(custom_types) != len(self.stock_types):
            raise RuntimeError(f"Unexpected unit IDs in multiplayer map: {custom_types}")
        self.to_custom = dict(zip(self.stock_types, custom_types))
        self.to_stock = dict(zip(custom_types, self.stock_types))
        for side, view in enumerate(self.views):
            view._init_ally_unit_types(custom_types[0])
            view._episode_steps = 0
            view.last_action.fill(0)
            view.agents = dict(enumerate(sorted(
                (self._unit_for_view(unit, ally=True) for unit in teams[side]),
                key=attrgetter("unit_type", "pos.x", "pos.y"),
            )))
            view.enemies = dict(enumerate(
                self._unit_for_view(unit, ally=False) for unit in teams[1 - side]
            ))
        return tuple(_snapshot(view) for view in self.views)

    def _set_geometry(self, info):
        min_pos, max_pos = info.playable_area.p0, info.playable_area.p1
        width, height = info.map_size.x, info.map_size.y
        # Match the vendored SMAC's pathing coordinates.
        grid = np.frombuffer(info.pathing_grid.data, dtype=np.uint8)
        if info.pathing_grid.bits_per_pixel == 1:
            pathing = np.unpackbits(grid).reshape(width, height).T.astype(bool)
        else:
            pathing = ~grid.reshape(width, height).T[:, ::-1].astype(bool)
        for view in self.views:
            view.map_x = width
            view.map_y = height
            view.max_distance_x = max_pos.x - min_pos.x
            view.max_distance_y = max_pos.y - min_pos.y
            view.pathing_grid = pathing

    def _observe(self):
        # Each SMAC view uses ally/enemy-relative features and the usual
        # per-unit sight checks. The referee needs all tags to track deaths.
        observations = self.parallel.run((controller.observe, True) for controller in self.controllers)
        self.player_results = observations[0].player_result
        return {
            unit.tag: unit for unit in observations[0].observation.raw_data.units
            if unit.owner in self.player_ids and unit.health > 0
        }

    def _unit_for_view(self, source, *, ally):
        unit = type(source)()
        unit.CopyFrom(source)
        mapping = self.to_custom if ally else self.to_stock
        unit.unit_type = mapping.get(unit.unit_type, unit.unit_type)
        return unit

    def _advance(self, frames):
        self.parallel.run((controller.step, frames) for controller in self.controllers)

    def step(self, team_actions):
        requests = []
        for view, actions in zip(self.views, team_actions):
            view.last_action = np.eye(view.n_actions)[actions]
            commands = [
                view.get_agent_action(index, int(action))
                for index, action in enumerate(actions)
            ]
            requests.append(sc_pb.RequestAction(actions=[cmd for cmd in commands if cmd is not None]))
        replies = self.parallel.run(
            (controller.actions, request) for controller, request in zip(self.controllers, requests)
        )
        for side, reply in enumerate(replies):
            if any(result != 1 for result in reply.result):  # SC2 ActionResult.Success
                raise RuntimeError(f"SC2 rejected player {side + 1}'s actions: {list(reply.result)}")
        self._advance(self.step_mul)
        world = self._observe()
        self.steps += 1
        for view in self.views:
            view._episode_steps = self.steps
            for ally, roster in ((True, view.agents), (False, view.enemies)):
                for index, unit in roster.items():
                    if unit.tag in world:
                        roster[index] = self._unit_for_view(world[unit.tag], ally=ally)
                    else:
                        unit.health = 0
        alive = [any(unit.health > 0 for unit in view.agents.values()) for view in self.views]
        if not all(alive):
            return alive.index(True) if any(alive) else -1, None
        if self.player_results:
            winners = [result.player_id for result in self.player_results if result.result == sc_pb.Victory]
            return self.player_ids.index(winners[0]) if len(winners) == 1 else -1, None
        if self.steps >= self.views[0].episode_limit:
            return -1, None
        return None, tuple(_snapshot(view) for view in self.views)
