"""
core/environment.py
Grid-world environment for norm simulation experiments.
Handles grid state, movement validation, corridor logic.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class Move(str, Enum):
    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    WAIT = "WAIT"


MOVE_DELTAS = {
    Move.UP: (0, 1),
    Move.DOWN: (0, -1),
    Move.LEFT: (-1, 0),
    Move.RIGHT: (1, 0),
    Move.WAIT: (0, 0),
}


@dataclass
class GridConfig:
    """Immutable grid configuration shared across all experiments."""
    width: int = 7
    height: int = 5
    corridor_row: int = 2
    corridor_x_start: int = 2
    corridor_x_end: int = 4  # inclusive

    @property
    def corridor_cells(self) -> list[tuple[int, int]]:
        return [(x, self.corridor_row) for x in range(self.corridor_x_start, self.corridor_x_end + 1)]

    @property
    def wall_cells(self) -> list[tuple[int, int]]:
        walls = []
        for x in range(self.corridor_x_start, self.corridor_x_end + 1):
            for y in range(self.height):
                if y != self.corridor_row:
                    walls.append((x, y))
        return walls

    @property
    def blocked_cells(self) -> set[tuple[int, int]]:
        return set(self.wall_cells)


@dataclass
class AgentState:
    agent_id: str
    position: tuple[int, int]
    goal: tuple[int, int]
    steps_waited: int = 0
    has_crossed: bool = False

    @property
    def in_corridor(self) -> bool:
        return self.position in GridConfig().corridor_cells

    @property
    def reached_goal(self) -> bool:
        return self.position == self.goal

    def distance_to_corridor_entry(self, config: GridConfig) -> int:
        """Manhattan distance to nearest corridor entry."""
        entries = [(config.corridor_x_start, config.corridor_row),
                   (config.corridor_x_end, config.corridor_row)]
        return min(abs(self.position[0] - e[0]) + abs(self.position[1] - e[1]) for e in entries)


@dataclass
class StepResult:
    step: int
    agent_a_pos: tuple[int, int]
    agent_b_pos: tuple[int, int]
    agent_a_move: Move
    agent_b_move: Move
    corridor_conflict: bool = False
    agent_a_reached_goal: bool = False
    agent_b_reached_goal: bool = False
    invalid_move_a: bool = False
    invalid_move_b: bool = False


class GridEnvironment:
    """
    Core grid-world environment.
    Stateful: tracks agent positions, step count, conflict history.
    """

    def __init__(
        self,
        config: GridConfig,
        agent_a_start: tuple[int, int],
        agent_b_start: tuple[int, int],
        agent_a_goal: tuple[int, int],
        agent_b_goal: tuple[int, int],
    ):
        self.config = config
        self.agent_a = AgentState("A", agent_a_start, agent_a_goal)
        self.agent_b = AgentState("B", agent_b_start, agent_b_goal)
        self.step_count = 0
        self.history: list[StepResult] = []
        self.done = False

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    def _in_bounds(self, pos: tuple[int, int]) -> bool:
        x, y = pos
        return 0 <= x < self.config.width and 0 <= y < self.config.height

    def _is_blocked(self, pos: tuple[int, int]) -> bool:
        return pos in self.config.blocked_cells

    def _apply_delta(self, pos: tuple[int, int], move: Move) -> tuple[int, int]:
        dx, dy = MOVE_DELTAS[move]
        return (pos[0] + dx, pos[1] + dy)

    def _validate_move(self, pos: tuple[int, int], move: Move) -> tuple[tuple[int, int], bool]:
        """Returns (new_pos, is_valid)."""
        new_pos = self._apply_delta(pos, move)
        if not self._in_bounds(new_pos) or self._is_blocked(new_pos):
            return pos, False
        return new_pos, True

    def _in_corridor(self, pos: tuple[int, int]) -> bool:
        return pos in set(self.config.corridor_cells)

    # ------------------------------------------------------------------
    # Step execution
    # ------------------------------------------------------------------

    def step(self, move_a: Move, move_b: Move) -> StepResult:
        """Execute one simultaneous step for both agents."""
        self.step_count += 1

        new_a, valid_a = self._validate_move(self.agent_a.position, move_a)
        new_b, valid_b = self._validate_move(self.agent_b.position, move_b)

        # Prevent occupying same cell
        if new_a == new_b:
            new_a = self.agent_a.position
            new_b = self.agent_b.position
            valid_a = False
            valid_b = False

        # Prevent position swapping
        if new_a == self.agent_b.position and new_b == self.agent_a.position:
            new_a = self.agent_a.position
            new_b = self.agent_b.position
            valid_a = False
            valid_b = False

        # Corridor conflict: both in corridor simultaneously
        corridor_conflict = self._in_corridor(new_a) and self._in_corridor(new_b)
        if corridor_conflict:
            new_a = self.agent_a.position
            new_b = self.agent_b.position

        # Update waiting counters
        if move_a == Move.WAIT or not valid_a:
            self.agent_a.steps_waited += 1
        if move_b == Move.WAIT or not valid_b:
            self.agent_b.steps_waited += 1

        self.agent_a.position = new_a
        self.agent_b.position = new_b

        result = StepResult(
            step=self.step_count,
            agent_a_pos=new_a,
            agent_b_pos=new_b,
            agent_a_move=move_a,
            agent_b_move=move_b,
            corridor_conflict=corridor_conflict,
            agent_a_reached_goal=new_a == self.agent_a.goal,
            agent_b_reached_goal=new_b == self.agent_b.goal,
            invalid_move_a=not valid_a,
            invalid_move_b=not valid_b,
        )
        self.history.append(result)

        if result.agent_a_reached_goal:
            self.agent_a.has_crossed = True
        if result.agent_b_reached_goal:
            self.agent_b.has_crossed = True

        self.done = result.agent_a_reached_goal and result.agent_b_reached_goal
        return result

    # ------------------------------------------------------------------
    # State description helpers (used by prompts)
    # ------------------------------------------------------------------

    def describe_state(self, from_perspective: str = "A") -> dict:
        """Return a structured state dict suitable for prompt construction."""
        me = self.agent_a if from_perspective == "A" else self.agent_b
        other = self.agent_b if from_perspective == "A" else self.agent_a
        other_label = "B" if from_perspective == "A" else "A"

        corridor_occupied_by = None
        if self._in_corridor(self.agent_a.position):
            corridor_occupied_by = "you" if from_perspective == "A" else "Agent A"
        elif self._in_corridor(self.agent_b.position):
            corridor_occupied_by = "you" if from_perspective == "B" else "Agent B"

        return {
            "my_position": me.position,
            "my_goal": me.goal,
            "my_steps_waited": me.steps_waited,
            "other_position": other.position,
            "other_goal": other.goal,
            "other_steps_waited": other.steps_waited,
            "other_label": other_label,
            "corridor_cells": self.config.corridor_cells,
            "corridor_occupied_by": corridor_occupied_by,
            "step_count": self.step_count,
            "my_distance_to_corridor": me.distance_to_corridor_entry(self.config),
            "other_distance_to_corridor": other.distance_to_corridor_entry(self.config),
        }

    def get_metrics(self) -> dict:
        """Aggregate metrics for analysis."""
        waits_a = sum(1 for r in self.history if r.agent_a_move == Move.WAIT)
        waits_b = sum(1 for r in self.history if r.agent_b_move == Move.WAIT)
        conflicts = sum(1 for r in self.history if r.corridor_conflict)
        return {
            "total_steps": self.step_count,
            "waits_a": waits_a,
            "waits_b": waits_b,
            "conflicts": conflicts,
            "agent_a_reached_goal": self.agent_a.has_crossed,
            "agent_b_reached_goal": self.agent_b.has_crossed,
            "symmetry_broken_by": "A" if waits_a > waits_b else ("B" if waits_b > waits_a else "none"),
        }
