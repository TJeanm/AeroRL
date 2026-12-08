"""Upright rectangular gates and directed center-trajectory crossing tests."""

from dataclasses import dataclass

import numpy as np
import pybullet as p

# The installed CF2X URDF collision cylinder has 0.06 m radius and 0.025 m length.
# The circumscribed sphere is slightly smaller than 0.065 m at any attitude.
CF2X_CLEARANCE = 0.065
PLANE_EPSILON = 1e-8


@dataclass(frozen=True)
class Gate:
    id: str
    center: tuple[float, float, float]
    yaw: float = 0.0
    width: float = 1.0
    height: float = 0.9
    thickness: float = 0.07
    collision: bool = True

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("gate id must be a nonempty string")
        if np.shape(self.center) != (3,) or not np.isfinite(self.center).all():
            raise ValueError("gate center must be a finite xyz triple")
        object.__setattr__(self, "center", tuple(float(x) for x in self.center))
        if (
            not np.isfinite([self.yaw, self.width, self.height, self.thickness]).all()
            or min(self.width, self.height, self.thickness) <= 0
        ):
            raise ValueError("gate yaw must be finite and dimensions must be finite and positive")
        if not isinstance(self.collision, bool):
            raise ValueError("gate collision must be boolean")

    @property
    def normal(self):
        return np.array([np.cos(self.yaw), np.sin(self.yaw), 0.0])

    @property
    def horizontal(self):
        return np.array([-np.sin(self.yaw), np.cos(self.yaw), 0.0])

    @property
    def vertical(self):
        return np.array([0.0, 0.0, 1.0])

    def local(self, point):
        """Return signed plane distance, lateral coordinate, then height."""
        return np.array([self.normal, self.horizontal, self.vertical]) @ (
            point - np.asarray(self.center)
        )

    def clearance(self, point):
        """Signed minimum distance to an opening edge, measured in the plane."""
        _, lateral, height = self.local(point)
        return min(self.width / 2 - abs(lateral), self.height / 2 - abs(height))

    def spawn(self, client, *, visible=True):
        """Four static bars. Visual and collision shapes share exactly the same dimensions."""
        orientation = p.getQuaternionFromEuler([0, 0, self.yaw])
        t, w, h = self.thickness, self.width, self.height
        bars = [
            ([t / 2, t / 2, h / 2], sign * (w + t) / 2 * self.horizontal) for sign in (-1, 1)
        ] + [
            ([t / 2, (w + 2 * t) / 2, t / 2], sign * (h + t) / 2 * self.vertical)
            for sign in (-1, 1)
        ]
        ids = []
        for half, offset in bars:
            collision = (
                p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=client)
                if self.collision
                else -1
            )
            visual = (
                p.createVisualShape(p.GEOM_BOX, halfExtents=half, physicsClientId=client)
                if visible
                else -1
            )
            ids.append(
                p.createMultiBody(
                    baseMass=0,
                    baseCollisionShapeIndex=collision,
                    baseVisualShapeIndex=visual,
                    basePosition=self.center + offset,
                    baseOrientation=orientation,
                    physicsClientId=client,
                )
            )
        return ids


@dataclass(frozen=True)
class Crossing:
    fraction: float
    point: np.ndarray
    direction: int
    clearance: float

    def valid(self, margin):
        return self.direction == 1 and self.clearance >= margin - PLANE_EPSILON


def segment_plane_intersection(gate, start, end):
    """Return fraction and intersection for a non-coplanar segment, or None."""
    first, last = gate.local(start)[0], gate.local(end)[0]
    if abs(first - last) <= PLANE_EPSILON:
        return None
    fraction = first / (first - last)
    if 0 <= fraction <= 1:
        return float(fraction), np.asarray(start) + fraction * (np.asarray(end) - start)
    return None


class GateCrossing:
    """Track strict sides through plane touches and exact-plane physics samples."""

    def __init__(self, gate, start):
        self.gate = gate
        self.side = self._side(start)
        self.pending = None

    def _side(self, position):
        distance = self.gate.local(position)[0]
        if abs(distance) <= PLANE_EPSILON:
            return 0
        return 1 if distance > 0 else -1

    def update(self, start, end):
        side = self._side(end)
        if side == 0:
            if self.side and self.pending is None:
                intersection = segment_plane_intersection(self.gate, start, end)
                self.pending = np.asarray(end) if intersection is None else intersection[1]
            return None
        crossed = self.side and side != self.side
        pending, self.pending = self.pending, None
        self.side = side
        if not crossed:
            return None
        if pending is None:
            intersection = segment_plane_intersection(self.gate, start, end)
            if intersection is None:
                return None
            fraction, point = intersection
        else:
            fraction, point = 0.0, pending
        return Crossing(fraction, point, side, float(self.gate.clearance(point)))
