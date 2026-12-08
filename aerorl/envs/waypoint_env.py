"""Single 3D waypoint acquisition using the hover task's direct motor-control path."""

import math

import numpy as np
import pybullet as p
from gym_pybullet_drones.utils.utils import sync

from aerorl.envs.hover_env import HoverEnv

STAGES = {
    "easy": dict(min_distance=0.35, max_distance=0.8, vertical_range=0.20, randomization="easy"),
    "medium": dict(min_distance=0.8, max_distance=1.8, vertical_range=0.5, randomization="small"),
    "hard": dict(min_distance=1.5, max_distance=2.8, vertical_range=0.8, randomization="small"),
}

REWARD_VERSION = 2


class WaypointEnv(HoverEnv):
    """Same 19 observations/actions/scaling as hover; new target sampling and task reward.

    One fixed target per episode. Success requires 0.5 s of continuous position,
    speed, tilt and angular-rate settling. No PID or planner is instantiated here.
    """

    def __init__(
        self,
        *,
        difficulty="easy",
        min_distance=None,
        max_distance=None,
        vertical_range=None,
        episode_seconds=12.0,
        **kwargs,
    ):
        if difficulty not in STAGES:
            raise ValueError("difficulty must be easy, medium or hard")
        stage = STAGES[difficulty]
        self.difficulty = difficulty
        self.min_distance = stage["min_distance"] if min_distance is None else min_distance
        self.max_distance = stage["max_distance"] if max_distance is None else max_distance
        self.vertical_range = stage["vertical_range"] if vertical_range is None else vertical_range
        if not all(
            math.isfinite(x) for x in (self.min_distance, self.max_distance, self.vertical_range)
        ):
            raise ValueError("target region must be finite")
        if not 0.2 < self.min_distance < self.max_distance <= 3.2 or self.vertical_range < 0:
            raise ValueError(
                "require 0.2 < min_distance < max_distance <= 3.2 and vertical_range >= 0"
            )
        if "randomization" not in kwargs:
            kwargs["randomization"] = stage["randomization"]
        super().__init__(episode_seconds=episode_seconds, **kwargs)
        self.max_altitude, self.max_target_error, self.max_tilt = 2.8, 4.5, np.deg2rad(75)
        self.origin = np.array([0.0, 0.0, 1.0])
        self.dwell_seconds = 0.5
        self.dwell_steps = 0
        self.previous_distance = 0.0
        self._status_text = -1
        self.first_stabilized_s = None

    def _sample_target(self):
        for _ in range(10_000):
            angle = self.np_random.uniform(-np.pi, np.pi)
            radius = self.np_random.uniform(0, self.max_distance)
            delta = np.array(
                [
                    radius * np.cos(angle),
                    radius * np.sin(angle),
                    self.np_random.uniform(-self.vertical_range, self.vertical_range),
                ]
            )
            candidate = self.state[:3] + delta
            if (
                self.min_distance <= np.linalg.norm(delta) <= self.max_distance
                and 0.3 <= candidate[2] <= 2.4
            ):
                return candidate
        raise ValueError("Could not sample a valid target from this region")

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        fixed_target = options.pop("target", None)
        # Always initialize near the same start, never near the previous episode's goal.
        self.target = self.origin.copy()
        _, info = super().reset(seed=seed, options=options)
        if fixed_target is None:
            self.target = self._sample_target()
        else:
            target = np.asarray(fixed_target, dtype=float)
            if target.shape != (3,) or not np.isfinite(target).all():
                raise ValueError("target must be a finite three-vector")
            if not 0.3 <= target[2] <= 2.4 or np.linalg.norm(target - self.origin) > 3.5:
                raise ValueError(
                    "fixed target must have z in [0.3,2.4] and lie within 3.5 m of start"
                )
            self.target = target.copy()
        self.previous_distance = float(np.linalg.norm(self.state[:3] - self.target))
        self.initial_distance = self.previous_distance
        self.dwell_steps = 0
        self._status_text = -1
        self.first_stabilized_s = None
        info.update(target=self.target.copy(), initial_distance_m=self.initial_distance)
        if self.render_mode == "human":
            visual = p.createVisualShape(
                p.GEOM_SPHERE,
                radius=0.07,
                rgbaColor=[1, 0.25, 0.05, 0.8],
                physicsClientId=self.sim.getPyBulletClient(),
            )
            p.createMultiBody(
                baseMass=0,
                baseVisualShapeIndex=visual,
                baseCollisionShapeIndex=-1,
                basePosition=self.target,
                physicsClientId=self.sim.getPyBulletClient(),
            )
            self.render()
        return self._observation(), info

    def _failure_reason(self, error, tilt, invalid):
        reason = super()._failure_reason(error, tilt, invalid)
        if reason is None and np.linalg.norm(self.state[:3] - self.origin) > 4:
            return "workspace_limit"
        return reason

    def _task_transition(self, rotation, omega, invalid, action, allocation):
        distance = float(np.linalg.norm(self.state[:3] - self.target))
        speed = float(np.linalg.norm(self.state[10:13]))
        tilt = float(np.arccos(np.clip(rotation[2, 2], -1, 1)))
        reason = self._failure_reason(self.state[:3] - self.target, tilt, invalid)
        progress = self.previous_distance - distance if not invalid else 0.0
        self.previous_distance = distance
        costs = {
            "distance": 0.5 * distance,
            "velocity": 0.25 * speed**2,
            "attitude": 0.5 * max(0.0, (3 - np.trace(rotation)) / 2),
            "angular_velocity": 0.02 * float(omega @ omega),
            "effort": 0.005 * float(np.mean(np.square(action))),
            "smoothness": 0.01 * float(np.mean(np.square(action - self.previous_action))),
            "allocation": 0.1 * allocation.limited,
        }
        hold_reward = 0.5 * np.exp(-((distance / 0.25) ** 2))
        reward = 2 * progress + self.dt * (hold_reward - sum(costs.values()))
        settled = (
            not reason
            and distance < 0.2
            and speed < 0.25
            and tilt < np.deg2rad(15)
            and np.linalg.norm(omega) < 0.5
        )
        self.dwell_steps = self.dwell_steps + 1 if settled else 0
        success = bool(self.dwell_steps >= math.ceil(self.dwell_seconds * self.control_freq))
        if success and self.first_stabilized_s is None:
            self.first_stabilized_s = self.steps * self.dt
        # Keep the episode horizon fixed: ending a positive-residence reward
        # early would otherwise make delayed settling more profitable.
        terminated = bool(reason)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        if reason:
            # Worse than simply waiting at the initial distance for the full
            # horizon: early crashes must not be an escape from distance cost.
            reward -= 3 + 0.5 * (self.max_steps * self.dt) * max(
                self.max_distance, self.initial_distance
            )
        # No terminal success bonus: progress and settled residence supply reward.
        return (
            float(reward),
            terminated,
            truncated,
            {
                "target": self.target.copy(),
                "tilt_rad": tilt,
                "position_error_m": distance,
                "progress_m": progress,
                "dwell_s": self.dwell_steps * self.dt,
                "is_success": bool(success and not terminated),
                "first_stabilized_s": self.first_stabilized_s,
                "termination_reason": reason or ("time_limit" if truncated else None),
                "reward_costs": costs,
                "hold_reward": float(hold_reward),
            },
        )

    def render(self):
        if self.render_mode != "human":
            return
        if self._done or self.steps % max(1, self.control_freq // 15) == 0:
            position = self.state[:3]
            center = (position + self.target) / 2
            distance = max(0.65, 1.4 * float(np.linalg.norm(position - self.target)) + 0.4)
            client = self.sim.getPyBulletClient()
            p.resetDebugVisualizerCamera(distance, 45, -25, center.tolist(), physicsClientId=client)
            status = (
                "SUCCESS"
                if self.dwell_steps * self.dt >= self.dwell_seconds
                else ("FAILED" if self._done else "approaching")
            )
            self._status_text = p.addUserDebugText(
                f"{status}: distance {np.linalg.norm(position - self.target):.2f} m; "
                f"dwell {self.dwell_steps * self.dt:.2f} s",
                (self.target + [0, 0, 0.16]).tolist(),
                textColorRGB=[0.1, 0.1, 0.1],
                textSize=1.2,
                replaceItemUniqueId=self._status_text,
                physicsClientId=client,
            )
        sync(self.steps, self._start_time, self.dt)
