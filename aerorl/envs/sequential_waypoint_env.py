"""Ordered center-point navigation on the existing CF2X action pipeline."""

import math

import numpy as np
import pybullet as p
from gym_pybullet_drones.utils.utils import sync

from aerorl.envs.hover_env import HoverEnv
from aerorl.envs.waypoint_env import WaypointEnv


def sphere_entry(start, end, center, radius):
    """First segment fraction inside the sphere, including fast through-passes."""
    offset, delta = start - center, end - start
    c = offset @ offset - radius**2
    if c <= 0:
        return 0.0
    a, b = delta @ delta, offset @ delta
    discriminant = b * b - a * c
    if a and discriminant >= 0:
        fraction = (-b - math.sqrt(discriminant)) / a
        if 0 <= fraction <= 1:
            return fraction
    return None


class SequentialWaypointEnv(WaypointEnv):
    """19-entry hover-compatible observations with an ordered target."""

    task_contract = "sequential-v1/19"
    layouts = ("straight", "square", "zigzag", "altitude", "random")

    def __init__(
        self,
        *,
        waypoints=None,
        layout="straight",
        count=3,
        spacing=0.85,
        mode="stop",
        radius=0.2,
        episode_seconds=20,
        disturbance=None,
        follow=True,
        **kwargs,
    ):
        if layout not in self.layouts or mode not in ("stop", "fly"):
            raise ValueError("choose a valid layout and stop or fly mode")
        if not isinstance(count, int) or count < 1 or not math.isfinite(radius) or radius <= 0:
            raise ValueError("count and radius must be positive")
        if not math.isfinite(spacing) or spacing <= 2 * max(radius, 0.2):
            raise ValueError("spacing must exceed twice the larger acceptance radius")
        self.layout, self.count, self.spacing = layout, count, spacing
        self.mode, self.radius, self.disturbance = mode, radius, disturbance
        self.follow = follow
        self.fixed_waypoints = None if waypoints is None else self._validate(waypoints)
        super().__init__(episode_seconds=episode_seconds, **kwargs)
        self.max_target_error = 6.0
        self._markers = []

    def _validate(self, points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1:] != (3,) or not len(points):
            raise ValueError("waypoints must be a nonempty array of xyz triples")
        if (
            not np.isfinite(points).all()
            or np.any((points[:, 2] < 0.3) | (points[:, 2] > 2.4))
            or np.any(np.linalg.norm(points - [0, 0, 1], axis=1) > 3.8)
        ):
            raise ValueError("waypoints must be finite and inside the safe navigation region")
        if np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) <= 2 * max(self.radius, 0.2)):
            raise ValueError("consecutive waypoint acceptance regions must be disjoint")
        return points.copy()

    def _generate(self):
        points, pos, yaw = [], np.array([0.0, 0.0, 1.0]), 0.0
        for index in range(self.count):
            dz = 0.0
            if self.layout == "square":
                yaw = index * np.pi / 2
            elif self.layout == "zigzag":
                yaw = (-1) ** index * 0.65
            elif self.layout == "altitude":
                dz = (-1) ** index * min(0.35, self.spacing / 2)
            elif self.layout == "random":
                yaw += self.np_random.uniform(-0.75, 0.75)
                dz = self.np_random.uniform(-0.2, 0.2)
            pos = pos + [self.spacing * np.cos(yaw), self.spacing * np.sin(yaw), dz]
            points.append(pos)
        return self._validate(points)

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        points = options.pop("waypoints", self.fixed_waypoints)
        self.target = self.origin.copy()
        _, info = HoverEnv.reset(self, seed=seed, options=options)
        if points is not None:
            self.waypoints = self._validate(points)
        elif self.layout == "random":
            for _ in range(100):
                try:
                    self.waypoints = self._generate()
                    break
                except ValueError as exc:
                    last_error = exc
            else:
                raise ValueError(f"unable to sample a waypoint sequence: {last_error}")
        else:
            self.waypoints = self._generate()
        if np.linalg.norm(self.state[:3] - self.waypoints[0]) <= max(self.radius, 0.2):
            raise ValueError("first waypoint must lie outside the initial acceptance region")
        self.target_index, self.dwell_steps = 0, 0
        self.waypoint_times = []
        self.target = self.waypoints[0].copy()
        self.previous_position = self.state[:3].copy()
        self.previous_distance = np.linalg.norm(self.previous_position - self.target)
        self.initial_distance = self.previous_distance
        self.first_stabilized_s = None
        self._status_text = -1
        self._markers = []
        if self.render_mode == "human":
            client = self.sim.getPyBulletClient()
            shape = p.createVisualShape(p.GEOM_SPHERE, radius=0.065, physicsClientId=client)
            self._markers = [
                p.createMultiBody(
                    baseVisualShapeIndex=shape, basePosition=goal, physicsClientId=client
                )
                for goal in self.waypoints
            ]
            self.render()
        return self._observation(), {**info, **self._sequence_info()}

    def _sequence_info(self):
        completed = len(self.waypoint_times)
        return dict(
            target=self.target.copy(),
            waypoints=self.waypoints.copy(),
            waypoint_index=self.target_index,
            completed=completed,
            total=len(self.waypoints),
            completion_fraction=completed / len(self.waypoints),
            event_times_s=tuple(self.waypoint_times),
            leg_times_s=tuple(np.diff([0.0, *self.waypoint_times])),
            completion_time_s=self.waypoint_times[-1] if completed == len(self.waypoints) else None,
        )

    def _sim_frequency(self):
        return 240 if self.disturbance else super()._sim_frequency()

    def _step_motors(self, rpm):
        if self.disturbance is None:
            return super()._step_motors(rpm)
        for _ in range(240 // self.control_freq):
            self.disturbance.apply(self.sim, self.sim.step_counter / 240)
            raw = super()._step_motors(rpm)
            if not np.isfinite(raw).all():
                break
        return raw

    def _task_transition(self, rotation, omega, invalid, action, allocation):
        end, start = self.state[:3], self.previous_position
        if self.mode == "stop":
            reward, failed, truncated, info = super()._task_transition(
                rotation, omega, invalid, action, allocation
            )
            # Sequence rewards have no positive residence term.
            reward -= self.dt * info["hold_reward"]
            reached = 1.0 if info["is_success"] else None
        else:
            tilt = float(np.arccos(np.clip(rotation[2, 2], -1, 1)))
            reason = self._failure_reason(end - self.target, tilt, invalid)
            failed, truncated = bool(reason), self.steps >= self.max_steps and not reason
            progress = (
                0.0 if invalid else self.previous_distance - np.linalg.norm(end - self.target)
            )
            reward = 2 * progress - self.dt * (
                0.1 + 0.02 * (omega @ omega) + 0.01 * np.mean((action - self.previous_action) ** 2)
            )
            if failed:
                reward -= 8 + self.max_steps * self.dt
            info = dict(
                tilt_rad=tilt,
                position_error_m=float(np.linalg.norm(end - self.target)),
                progress_m=float(progress),
                dwell_s=0.0,
                termination_reason=reason or ("time_limit" if truncated else None),
            )
            reached = sphere_entry(start, end, self.target, self.radius) if not failed else None
        while reached is not None:
            crossing = start + reached * (end - start)
            event_time = (self.steps - 1 + reached) * self.dt
            if self.mode == "fly":
                correction = np.linalg.norm(end - self.target) - np.linalg.norm(
                    crossing - self.target
                )
                reward += 2 * correction
                info["progress_m"] += correction
            self.waypoint_times.append(event_time)
            reward += 2.0
            if len(self.waypoint_times) == len(self.waypoints):
                break
            self.target_index += 1
            self.target = self.waypoints[self.target_index].copy()
            self.dwell_steps = 0
            self.initial_distance = np.linalg.norm(crossing - self.target)
            if self.mode == "fly":
                # Continue only on the unconsumed portion of the segment.
                fraction = sphere_entry(crossing, end, self.target, self.radius)
                reached = None if fraction is None else reached + (1 - reached) * fraction
                progress = self.initial_distance - np.linalg.norm(end - self.target)
                reward += 2 * progress
                info["progress_m"] += progress
            else:
                reached = None
        success = len(self.waypoint_times) == len(self.waypoints)
        self.previous_position = end.copy()
        self.previous_distance = np.linalg.norm(end - self.target)
        info.update(
            self._sequence_info(),
            is_success=success,
            position_error_m=float(self.previous_distance),
        )
        if success:
            info["termination_reason"] = "sequence_complete"
        return reward, failed or success, truncated and not success, info

    def render(self):
        if self.render_mode != "human":
            return
        if self._done or self.steps % max(1, self.control_freq // 15) == 0:
            client = self.sim.getPyBulletClient()
            for index, marker in enumerate(self._markers):
                color = (
                    [0.2, 0.7, 0.25, 1] if index < len(self.waypoint_times) else [0.4, 0.5, 0.75, 1]
                )
                if index == self.target_index and index >= len(self.waypoint_times):
                    color = [1, 0.35, 0.1, 1]
                p.changeVisualShape(marker, -1, rgbaColor=color, physicsClientId=client)
            if self.follow:
                distance = np.linalg.norm(self.state[:3] - self.target)
                p.resetDebugVisualizerCamera(
                    max(1.0, 1.4 * distance),
                    45,
                    -25,
                    ((self.state[:3] + self.target) / 2).tolist(),
                    physicsClientId=client,
                )
            elif self.steps == 0:
                points = np.vstack((self.state[:3], self.waypoints))
                center = (points.min(axis=0) + points.max(axis=0)) / 2
                distance = max(1.5, 1.6 * np.linalg.norm(np.ptp(points, axis=0)))
                p.resetDebugVisualizerCamera(distance, 45, -35, center, physicsClientId=client)
            self._status_text = p.addUserDebugText(
                f"Waypoints {len(self.waypoint_times)}/{len(self.waypoints)}  "
                f"{self.steps * self.dt:.2f} s",
                self.target + [0, 0, 0.2],
                replaceItemUniqueId=self._status_text,
                physicsClientId=client,
            )
        sync(self.steps, self._start_time, self.dt)
