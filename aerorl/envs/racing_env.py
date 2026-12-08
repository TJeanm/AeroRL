"""Ordered gate racing with physics-tick crossing/contact checks."""

import math

import numpy as np
import pybullet as p
from gym_pybullet_drones.utils.utils import sync
from gymnasium import spaces

from aerorl.envs.hover_env import HoverEnv
from aerorl.racing.gates import CF2X_CLEARANCE, GateCrossing
from aerorl.racing.tracks import Track, preset_track

RACING_LOW = np.r_[np.full(3, -1), np.full(3, -np.inf), 0, np.zeros(2)]
RACING_HIGH = np.r_[np.ones(3), np.full(3, np.inf), 1, np.full(2, np.inf)]


class RacingEnv(HoverEnv):
    """28 observations and 4 actions on unchanged CF2X physics."""

    task_contract = "racing-v1/28"

    def __init__(
        self,
        *,
        track=None,
        track_factory=None,
        laps=1,
        clearance=CF2X_CLEARANCE,
        episode_seconds=20,
        disturbance=None,
        follow=True,
        trail=False,
        **kwargs,
    ):
        if track is not None and track_factory is not None:
            raise ValueError("use a fixed track or a track factory")
        if not isinstance(laps, int) or laps < 1:
            raise ValueError("laps must be a positive integer")
        if not math.isfinite(clearance) or clearance < 0:
            raise ValueError("clearance must be finite and nonnegative")
        self.fixed_track = (
            track
            if track is not None
            else (preset_track("single", width=1.6, height=1.2) if track_factory is None else None)
        )
        self.track_factory = track_factory
        self.laps, self.clearance = laps, clearance
        self.disturbance, self.follow, self.trail = disturbance, follow, trail
        if self.fixed_track is not None:
            self._validate_race(self.fixed_track)
        super().__init__(episode_seconds=episode_seconds, **kwargs)
        self.observation_space = spaces.Box(
            np.r_[self.observation_space.low, RACING_LOW].astype(np.float32),
            np.r_[self.observation_space.high, RACING_HIGH].astype(np.float32),
        )
        self.max_altitude, self.max_target_error, self.max_tilt = 4.2, 30.0, np.deg2rad(75)

    def _validate_race(self, track):
        if not isinstance(track, Track):
            raise ValueError("expected a validated Track")
        if self.laps > 1 and not track.closed:
            raise ValueError("multiple laps require a closed track")
        if any(min(gate.width, gate.height) <= 2 * self.clearance for gate in track.gates):
            raise ValueError("gate aperture is too small for the configured clearance")

    def _sim_frequency(self):
        return 240

    @property
    def active_gate(self):
        return self.track.gates[self.active_index]

    @property
    def active_index(self):
        return min(len(self.events), self.total_gates - 1) % len(self.track.gates)

    @property
    def total_gates(self):
        return len(self.track.gates) * self.laps

    def _observation(self):
        base = super()._observation()
        has_next = len(self.events) + 1 < self.total_gates
        next_relative = (
            self.state[:3]
            - self.track.gates[(self.active_index + 1) % len(self.track.gates)].center
            if has_next
            else np.zeros(3)
        )
        return np.r_[
            base,
            self.active_gate.normal,
            next_relative,
            float(has_next),
            self.active_gate.width,
            self.active_gate.height,
        ].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        track = options.pop("track", None)
        if track is None:
            if self.track_factory is None:
                track = self.fixed_track
            else:
                # Derive a separate track seed while preserving paired start perturbations.
                rng = (
                    np.random.default_rng(np.random.SeedSequence([seed, 240]))
                    if seed is not None
                    else self.np_random
                )
                track = self.track_factory(int(rng.integers(0, 2**32)))
        self._validate_race(track)
        self.track = track
        self.events = []
        self.invalid_crossings = self.reverse_crossings = self.out_of_order_crossings = 0
        self.frame_collisions = self.ground_collisions = 0
        self.target = np.asarray(track.start)
        self._text = -1
        self._trail_pos = None
        self._segments = []
        self._frame_contact = self._ground_contact = False
        # HoverEnv.reset computes an observation before we switch to the gate.
        _, info = super().reset(seed=seed, options=options)
        self.target = np.asarray(self.active_gate.center)
        start = self.state[:3]
        if (
            self.active_gate.local(start)[0] >= -self.active_gate.thickness / 2
            or not self.min_altitude <= start[2] <= self.max_altitude
            or np.linalg.norm(start[:2] - np.asarray(track.start)[:2]) > 25
        ):
            raise ValueError(
                "initial drone pose must be in bounds on the first gate's approach side"
            )
        self._crossings = [GateCrossing(gate, start) for gate in track.gates]
        client = self.sim.getPyBulletClient()
        self._frames = [
            gate.spawn(client, visible=self.render_mode == "human")
            if gate.collision or self.render_mode == "human"
            else []
            for gate in track.gates
        ]
        self._frame_ids = {body for frame in self._frames for body in frame}
        self._last_frame_colors = None
        if self.render_mode == "human":
            self.render()
        return self._observation(), {**info, **self._race_info()}

    def _step_motors(self, rpm):
        client, drone = self.sim.getPyBulletClient(), int(self.sim.getDroneIds()[0])
        previous = self.state[:3].copy()
        self._segments = []
        self._frame_contact = self._ground_contact = False
        for _ in range(240 // self.control_freq):
            if self.disturbance is not None:
                self.disturbance.apply(self.sim, self.sim.step_counter / 240)
            raw = super()._step_motors(rpm)
            if not np.isfinite(raw).all():
                break
            position = raw[0, :3].copy()
            self._segments.append((previous, position, (self.sim.step_counter - 1) / 240))
            previous = position
            other_bodies = {
                hit[2] for hit in p.getContactPoints(bodyA=drone, physicsClientId=client)
            }
            self._frame_contact |= bool(other_bodies & self._frame_ids)
            self._ground_contact |= self.sim.PLANE_ID in other_bodies
        return raw

    def _race_info(self):
        timestamps = [event["time_s"] for event in self.events]
        per_lap = (
            timestamps[len(self.track.gates) - 1 :: len(self.track.gates)]
            if self.track.closed
            else []
        )
        count = len(timestamps)
        return dict(
            track=self.track.name,
            gate_index=self.active_index,
            target=np.asarray(self.active_gate.center),
            completed=count,
            total=self.total_gates,
            completion_fraction=count / self.total_gates,
            event_times_s=tuple(timestamps),
            leg_times_s=tuple(np.diff([0.0, *timestamps])),
            lap_times_s=tuple(np.diff([0.0, *per_lap])),
            laps_completed=len(per_lap),
            clearances_m=tuple(event["clearance_m"] for event in self.events),
            event_gate_ids=tuple(event["gate"] for event in self.events),
            invalid_crossings=self.invalid_crossings,
            reverse_crossings=self.reverse_crossings,
            out_of_order_crossings=self.out_of_order_crossings,
            frame_collisions=self.frame_collisions,
            ground_collisions=self.ground_collisions,
            completion_time_s=timestamps[-1] if count == self.total_gates else None,
        )

    def _potential_cost(self, position):
        gate = self.active_gate
        signed, lateral, vertical = gate.local(position)
        outside = max(0.0, abs(lateral) - gate.width / 2 + self.clearance) + max(
            0.0, abs(vertical) - gate.height / 2 + self.clearance
        )
        return np.linalg.norm([signed, lateral, vertical]) + 0.25 * (outside + max(0.0, signed))

    def _process_crossings(self):
        progress = 0.0
        for start, end, start_time in self._segments:
            candidates = []
            for index, detector in enumerate(self._crossings):
                crossing = detector.update(start, end)
                if crossing is not None:
                    candidates.append((crossing.fraction, index, crossing))
            previous = start
            for fraction, index, crossing in sorted(candidates):
                if index != self.active_index:
                    if crossing.valid(self.clearance):
                        self.out_of_order_crossings += 1
                    continue
                if crossing.direction < 0:
                    self.reverse_crossings += 1
                elif not crossing.valid(self.clearance):
                    self.invalid_crossings += 1
                else:
                    progress += self._potential_cost(previous) - self._potential_cost(
                        crossing.point
                    )
                    self.events.append(
                        dict(
                            gate=self.active_gate.id,
                            time_s=start_time + fraction / 240,
                            clearance_m=crossing.clearance,
                        )
                    )
                    previous = crossing.point
                    if len(self.events) == self.total_gates:
                        return progress
                    self.target = np.asarray(self.active_gate.center)
            progress += self._potential_cost(previous) - self._potential_cost(end)
        return progress

    def _task_transition(self, rotation, omega, invalid, action, allocation):
        tilt = float(np.arccos(np.clip(rotation[2, 2], -1, 1)))
        bounds = self._failure_reason(self.state[:3] - self.target, tilt, invalid)
        self.frame_collisions += int(self._frame_contact)
        self.ground_collisions += int(self._ground_contact)
        if invalid:
            reason = "non_finite_state"
        elif self._frame_contact:
            reason = "gate_frame_collision"
        elif self._ground_contact:
            reason = "ground_contact"
        elif np.linalg.norm(self.state[:2] - self.track.start[:2]) > 25:
            reason = "workspace_limit"
        else:
            reason = bounds
        before = len(self.events)
        progress = 0.0 if reason else self._process_crossings()
        crossed = len(self.events) - before
        success = len(self.events) == self.total_gates
        terminated = bool(reason or success)
        truncated = self.steps >= self.max_steps and not terminated
        costs = (
            0.1
            + 0.015 * np.mean(action**2)
            + 0.025 * np.mean((action - self.previous_action) ** 2)
            + 0.05 * (1 - np.cos(tilt))
            + 0.005 * (omega @ omega)
            + 0.1 * allocation.limited
        )
        reward = 1.5 * progress + 3 * crossed + 5 * success - self.dt * costs
        if reason:
            reward -= 8 + 0.25 * self.max_steps * self.dt
        return (
            reward,
            terminated,
            truncated,
            {
                **self._race_info(),
                "is_success": success,
                "progress_m": float(progress),
                "tilt_rad": tilt,
                "position_error_m": float(np.linalg.norm(self.state[:3] - self.target)),
                "termination_reason": reason
                or ("track_complete" if success else "time_limit" if truncated else None),
            },
        )

    def render(self):
        if self.render_mode != "human":
            return
        if self._done or self.steps % max(1, self.control_freq // 15) == 0:
            client = self.sim.getPyBulletClient()
            done = len(self.events)
            lap_progress = (
                len(self.track.gates) if done == self.total_gates else done % len(self.track.gates)
            )
            colors = [
                (0.15, 0.7, 0.25, 1)
                if i < lap_progress
                else (1.0, 0.35, 0.04, 1)
                if i == self.active_index
                else (0.26, 0.47, 0.8, 1)
                for i in range(len(self.track.gates))
            ]
            if colors != self._last_frame_colors:
                for frame, color in zip(self._frames, colors, strict=True):
                    for body in frame:
                        p.changeVisualShape(body, -1, rgbaColor=color, physicsClientId=client)
                self._last_frame_colors = colors
            position = self.state[:3]
            if self.follow:
                p.resetDebugVisualizerCamera(
                    max(1.3, 1.35 * np.linalg.norm(position - self.target)),
                    45,
                    -26,
                    ((position + self.target) / 2).tolist(),
                    physicsClientId=client,
                )
            elif self.steps == 0:
                points = np.array([position, *(gate.center for gate in self.track.gates)])
                center = (points.min(axis=0) + points.max(axis=0)) / 2
                distance = max(2.5, 1.5 * np.linalg.norm(np.ptp(points, axis=0)) + 0.75)
                p.resetDebugVisualizerCamera(distance, 45, -40, center, physicsClientId=client)
            status = " | COMPLETE" if done == self.total_gates else " | ENDED" if self._done else ""
            self._text = p.addUserDebugText(
                f"Gate {self.active_index + 1} | {done}/{self.total_gates} | "
                f"{self.steps * self.dt:.2f} s{status}",
                self.target + [0, 0, self.active_gate.height / 2 + 0.18],
                replaceItemUniqueId=self._text,
                physicsClientId=client,
            )
            if self.trail and self._trail_pos is not None:
                p.addUserDebugLine(
                    self._trail_pos,
                    position,
                    [0.15, 0.85, 0.85],
                    2,
                    lifeTime=8,
                    physicsClientId=client,
                )
            self._trail_pos = position.copy()
        sync(self.steps, self._start_time, self.dt)
