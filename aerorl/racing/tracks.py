"""Ordered immutable JSON tracks and conservative geometric validation."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from aerorl.racing.gates import CF2X_CLEARANCE, Gate


@dataclass(frozen=True)
class Track:
    name: str
    gates: tuple[Gate, ...]
    start: tuple[float, float, float] = (0.0, 0.0, 1.2)
    closed: bool = False

    def __post_init__(self):
        object.__setattr__(self, "gates", tuple(self.gates))
        if np.shape(self.start) != (3,) or not np.isfinite(self.start).all():
            raise ValueError("track start must be a finite xyz triple")
        object.__setattr__(self, "start", tuple(float(x) for x in self.start))
        if not isinstance(self.name, str) or not self.name or not isinstance(self.closed, bool):
            raise ValueError("track must have a name and a boolean closed flag")
        validate_track(self)

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if not isinstance(data, dict) or not isinstance(data.get("gates"), list):
            raise ValueError("track JSON must be an object with an ordered gates array")
        try:
            data["gates"] = tuple(Gate(**gate) for gate in data["gates"])
            return cls(**data)
        except TypeError as exc:
            raise ValueError(f"invalid track JSON fields: {exc}") from exc


def _overlap(first, second):
    """Separating-axis test on upright outer frame bounding boxes."""
    delta = np.asarray(second.center) - first.center
    if abs(delta[2]) > (first.height + second.height) / 2 + first.thickness + second.thickness:
        return False
    for axis in (first.normal, first.horizontal, second.normal, second.horizontal):
        extent = sum(
            abs(axis @ g.normal) * g.thickness / 2
            + abs(axis @ g.horizontal) * (g.width / 2 + g.thickness)
            for g in (first, second)
        )
        if abs(axis @ delta) > extent + 1e-8:
            return False
    return True


def validate_track(track, *, min_spacing=0.5, max_turn_deg=110):
    if (
        not track.gates
        or not all(isinstance(g, Gate) for g in track.gates)
        or len({g.id for g in track.gates}) != len(track.gates)
    ):
        raise ValueError("track needs ordered Gate objects with unique IDs")
    if track.closed and len(track.gates) < 3:
        raise ValueError("a closed track needs at least three gates")
    if not 0.25 <= track.start[2] <= 3.5:
        raise ValueError("track start altitude is unsafe")
    if np.linalg.norm(np.asarray(track.start)[:2]) > 25:
        raise ValueError("track start outside simulator workspace")
    for gate in track.gates:
        span = gate.height / 2 + gate.thickness
        if not 0.2 <= gate.center[2] - span or gate.center[2] + span > 4:
            raise ValueError(f"{gate.id}: gate frame altitude is unsafe")
        if min(gate.width, gate.height) <= 2 * CF2X_CLEARANCE:
            raise ValueError(f"{gate.id}: gate opening leaves no drone clearance")
        if np.linalg.norm(np.asarray(gate.center)[:2] - track.start[:2]) > 20:
            raise ValueError(f"{gate.id}: gate outside simulator workspace")
    first = track.gates[0]
    if first.local(track.start)[0] >= -max(0.25, first.thickness / 2 + CF2X_CLEARANCE):
        raise ValueError("start must be on the approach side of the first gate")
    for index, gate in enumerate(track.gates):
        previous_gate = track.gates[index - 1] if index or track.closed else None
        previous = previous_gate.center if previous_gate else track.start
        delta = np.asarray(gate.center)[:2] - previous[:2]
        if np.linalg.norm(delta) < min_spacing or gate.local(previous)[0] >= -gate.thickness / 2:
            raise ValueError(f"{gate.id}: short leg or wrong normal for the incoming direction")
        if (
            previous_gate
            and previous_gate.normal @ gate.normal < np.cos(np.deg2rad(max_turn_deg)) - 1e-9
        ):
            raise ValueError(f"{gate.id}: heading change exceeds the track turn limit")
        if any(_overlap(other, gate) for other in track.gates[:index]):
            raise ValueError(f"{gate.id}: overlapping gate frames")
        x, y, z = np.abs(gate.local(track.start))
        if (
            x <= gate.thickness / 2 + CF2X_CLEARANCE
            and y <= gate.width / 2 + gate.thickness + CF2X_CLEARANCE
            and z <= gate.height / 2 + gate.thickness + CF2X_CLEARANCE
        ):
            raise ValueError(f"{gate.id}: frame is too close to the start")
    return track


PRESETS = ("single", "straight", "turns", "slalom", "altitude", "circuit", "3d-circuit")


def track_from_centers(
    name, centers, *, start=(0.0, 0.0, 1.2), closed=False, width=1.0, height=0.9, collision=True
):
    points = np.asarray(centers, dtype=float)
    gates = []
    for index, center in enumerate(points):
        previous = points[index - 1] if index or closed else start
        dx, dy = center[:2] - previous[:2]
        gates.append(
            Gate(f"g{index + 1}", center, np.arctan2(dy, dx), width, height, collision=collision)
        )
    return Track(name, tuple(gates), start, closed)


def preset_track(name, *, spacing=1.2, width=1.0, height=0.9, collision=True):
    if name not in PRESETS or not np.isfinite(spacing) or spacing <= 0:
        raise ValueError(f"choose a preset from {PRESETS} and positive spacing")
    xy = {
        "single": [(1, 0)],
        "straight": [(1, 0), (2, 0), (3, 0), (4, 0)],
        "turns": [(1, 0), (2, 0.25), (2.8, 0.85), (3.25, 1.75)],
        "slalom": [(1, 0), (2, 0.55), (3, -0.25), (4, 0.55), (5, 0)],
        "altitude": [(1, 0), (2, 0), (3, 0), (4, 0)],
        "circuit": [(1, 0), (2, 0), (2, 1.5), (0, 1.5), (0, 0)],
        "3d-circuit": [(1, 0), (2, 0), (2, 1.5), (0, 1.5), (0, 0)],
    }[name]
    heights = {"altitude": [1.2, 1.7, 1.0, 1.5], "3d-circuit": [1.2, 1.65, 1.85, 1.35, 1.0]}
    closed = name in ("circuit", "3d-circuit")
    start = (0.65 * spacing if closed else 0.0, 0.0, 1.2)
    z = heights.get(name, [1.2] * len(xy))
    return track_from_centers(
        name,
        [(spacing * x, spacing * y, h) for (x, y), h in zip(xy, z, strict=True)],
        start=start,
        closed=closed,
        width=width,
        height=height,
        collision=collision,
    )
