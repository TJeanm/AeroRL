"""Explicit, manually promoted task stages."""

from dataclasses import dataclass

from aerorl.envs.hover_env import HoverEnv
from aerorl.envs.racing_env import RacingEnv
from aerorl.envs.sequential_waypoint_env import SequentialWaypointEnv
from aerorl.envs.waypoint_env import WaypointEnv


@dataclass(frozen=True)
class Stage:
    name: str
    task: type
    defaults: dict
    initial_budget: int


STAGES = {
    0: Stage("hover", HoverEnv, {}, 100_000),
    1: Stage("waypoint", WaypointEnv, {"difficulty": "medium"}, 100_000),
    2: Stage("sequence", SequentialWaypointEnv, {"mode": "stop"}, 100_000),
    3: Stage("wide-gate", RacingEnv, {"preset": "single", "width": 1.6, "height": 1.2}, 100_000),
    4: Stage("straight", RacingEnv, {"preset": "straight"}, 150_000),
    5: Stage("turns", RacingEnv, {"preset": "turns"}, 150_000),
    6: Stage("altitude", RacingEnv, {"preset": "altitude"}, 150_000),
    7: Stage("random", RacingEnv, {"preset": "random", "closed": True, "gate_count": 8}, 200_000),
    8: Stage("3d-laps", RacingEnv, {"preset": "3d-circuit", "laps": 2}, 200_000),
}
