"""Optional spawn randomization for the local SMAC v1 training environments."""

from collections import Counter

import numpy as np
from s2clientprotocol import common_pb2, debug_pb2
from smac.env import StarCraft2Env


class TrainingSC2Env(StarCraft2Env):
    """Use SMACv2-style openings with the SMAC v1 map's unit roster."""

    def __init__(self, *, random_spawn=False, spawn_surround_probability=0.5, **kwargs):
        if not 0 <= spawn_surround_probability <= 1:
            raise ValueError("spawn_surround_probability must be between 0 and 1")
        super().__init__(**kwargs)
        self._spawn_surround_probability = spawn_surround_probability
        self._spawn_rng = (
            np.random.default_rng(kwargs.get("seed")) if random_spawn else None
        )

    def reset(self):
        observations, state = super().reset()
        if self._spawn_rng is None:
            return observations, state
        units = [*self.agents.values(), *self.enemies.values()]
        positions = self._sample_spawn_positions(units)
        original_tags = {unit.tag for unit in units}
        creations = [
            debug_pb2.DebugCommand(
                create_unit=debug_pb2.DebugCreateUnit(
                    unit_type=unit.unit_type,
                    owner=unit.owner,
                    pos=common_pb2.Point2D(x=x, y=y),
                    quantity=1,
                )
            )
            for unit, (x, y) in zip(units, positions)
        ]
        # Create replacements first so the map's reset trigger never sees
        # an empty battlefield.
        self._controller.debug(creations)
        self._controller.step(4)
        replacements = [
            unit
            for unit in self._controller.observe(disable_fog=True).observation.raw_data.units
            if unit.owner in (1, 2) and unit.tag not in original_tags
        ]
        if self._roster(replacements) != self._roster(units):
            raise RuntimeError(
                f"{self.map_name}: expected spawn {self._roster(units)}, "
                f"created {self._roster(replacements)}"
            )

        self._controller.debug(
            debug_pb2.DebugCommand(
                kill_unit=debug_pb2.DebugKillUnit(tag=sorted(original_tags))
            )
        )
        self._controller.step(4)
        self._obs = self._controller.observe(disable_fog=True)
        current = {
            unit.tag: unit
            for unit in self._obs.observation.raw_data.units
            if unit.owner in (1, 2) and unit.health > 0
        }
        if current.keys() != {unit.tag for unit in replacements}:
            raise RuntimeError(f"{self.map_name}: unexpected units after spawn replacement")

        # Keep SMAC's original agent and target indices even though tags changed.
        destinations = dict(zip((unit.tag for unit in units), positions))
        unassigned = list(current.values())
        for roster in (self.agents, self.enemies):
            for index, original in roster.items():
                x, y = destinations[original.tag]
                matching = [
                    unit for unit in unassigned
                    if (unit.owner, unit.unit_type) == (original.owner, original.unit_type)
                ]
                replacement = min(
                    matching,
                    key=lambda unit: (unit.pos.x - x) ** 2 + (unit.pos.y - y) ** 2,
                )
                roster[index] = replacement
                unassigned.remove(replacement)
        return self.get_obs(), self.get_state()

    @staticmethod
    def _roster(units):
        return Counter((unit.owner, unit.unit_type) for unit in units)

    def _sample_spawn_positions(self, units):
        area = self._controller.game_info().start_raw.playable_area
        center = np.array([(area.p0.x + area.p1.x) / 2, (area.p0.y + area.p1.y) / 2])
        cells = np.array([
            (x + 0.5, y + 0.5)
            for x in range(area.p0.x + 1, area.p1.x - 1)
            for y in range(area.p0.y + 1, area.p1.y - 1)
            if self.pathing_grid[x, y]
        ], dtype=float).reshape(-1, 2)
        # The original units are still present when we issue the spawn commands.
        for unit in units:
            distance = np.linalg.norm(cells - (unit.pos.x, unit.pos.y), axis=1)
            cells = cells[distance >= unit.radius + 0.75]

        if self._spawn_rng.random() < self._spawn_surround_probability:
            return self._sample_surround(cells, center)
        return self._sample_reflect(cells, center)

    def _sample_reflect(self, cells, center):
        left = cells[cells[:, 0] <= center[0] - 1]
        right = cells[cells[:, 0] >= center[0] + 1]
        right_cells = {tuple(point) for point in right}
        pairs = [
            (tuple(point), (2 * center[0] - point[0], point[1]))
            for point in left
            if (2 * center[0] - point[0], point[1]) in right_cells
        ]
        paired_count = min(self.n_agents, self.n_enemies)
        selected = self._choose(pairs, paired_count, "mirrored positions")
        allies = [left_point for left_point, _ in selected]
        enemies = [right_point for _, right_point in selected]
        for positions, half, count in (
            (allies, left, self.n_agents), (enemies, right, self.n_enemies)
        ):
            if len(positions) < count:
                extra = [tuple(point) for point in half if tuple(point) not in positions]
                positions.extend(self._choose(extra, count - len(positions), "extra units"))
        return allies + enemies

    def _sample_surround(self, cells, center):
        # Keep allies near the center. Choose enemy groups along distinct diagonals.
        pool = [tuple(point) for point in cells]
        allies = self._nearest_cells(pool, center, self.n_agents, "center positions")
        ally_cells = set(allies)
        pool = [point for point in pool if point not in ally_cells]
        enemies = []
        group_count = self._spawn_rng.integers(1, min(4, self.n_enemies) + 1)
        diagonals = ((-1, -1), (-1, 1), (1, 1), (1, -1))
        directions = self._spawn_rng.choice(len(diagonals), group_count, replace=False)
        group_sizes = 1 + self._spawn_rng.multinomial(
            self.n_enemies - group_count, np.full(group_count, 1.0 / group_count)
        )
        for direction, size in zip(directions, group_sizes):
            sign = np.array(diagonals[direction])
            quadrant = [
                point for point in pool if np.all((point - center) * sign >= 2)
            ]
            if len(quadrant) < size:
                raise RuntimeError(f"{self.map_name}: insufficient walkable positions for surround")
            reach = np.max((np.array(quadrant) - center) * sign, axis=0)
            target = center + sign * (2 + self._spawn_rng.random() * (reach - 2))
            enemies.extend(self._nearest_cells(quadrant, target, size, "enemy positions"))
        return allies + enemies

    def _choose(self, candidates, count, description):
        if len(candidates) < count:
            raise RuntimeError(f"{self.map_name}: insufficient walkable {description}")
        indices = self._spawn_rng.choice(len(candidates), count, replace=False)
        return [candidates[index] for index in indices]

    def _nearest_cells(self, pool, target, count, description):
        if len(pool) < count:
            raise RuntimeError(f"{self.map_name}: insufficient walkable {description}")
        self._spawn_rng.shuffle(pool)
        return sorted(pool, key=lambda point: np.linalg.norm(point - target))[:count]
