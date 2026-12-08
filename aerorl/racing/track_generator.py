"""Seeded open paths and perturbed regular circuits, validated after sampling."""

import numpy as np

from aerorl.racing.tracks import track_from_centers, validate_track


def generate_track(
    seed,
    *,
    count=5,
    spacing=1.4,
    max_turn_deg=45,
    altitude_change=0.25,
    width=1.0,
    height=0.9,
    closed=False,
    collision=True,
):
    if (
        not isinstance(count, int)
        or count < (3 if closed else 1)
        or not np.isfinite([spacing, max_turn_deg, altitude_change]).all()
        or spacing < 0.75
        or altitude_change < 0
        or not 0 < max_turn_deg <= 110
    ):
        raise ValueError("invalid count, spacing, turn limit or altitude change")
    if closed and 360 / count > max_turn_deg:
        raise ValueError("closed circuit needs more gates or a larger turn limit (360/count)")
    rng = np.random.default_rng(seed)
    for _ in range(150):
        if closed:
            angles = np.arange(count) * 2 * np.pi / count
            if max_turn_deg > 360 / count + 2:
                angles += rng.uniform(-0.10, 0.10, count)
            radius = spacing / (2 * np.sin(np.pi / count))
            xy = radius * np.column_stack((np.cos(angles), np.sin(angles)))
            # Spawn halfway along the approach leg, between the last and first gates.
            xy -= 0.5 * (xy[-1] + xy[0])
        else:
            angles = np.r_[0.0, np.cumsum(rng.uniform(-max_turn_deg, max_turn_deg, count - 1))]
            angles = np.deg2rad(angles)
            xy = np.cumsum(spacing * np.column_stack((np.cos(angles), np.sin(angles))), axis=0)
        # Adjacent altitude differences are bounded, including circuit closure.
        dz = min(altitude_change / 2, 0.55)
        z = rng.uniform(1.35 - dz, 1.35 + dz, count)
        try:
            track = track_from_centers(
                f"random-{seed}",
                np.column_stack((xy, z)),
                closed=closed,
                width=width,
                height=height,
                collision=collision,
                start=(0.0, 0.0, 1.35),
            )
            return validate_track(track, max_turn_deg=max_turn_deg)
        except ValueError as exc:
            last_error = exc
    raise ValueError(f"could not generate a geometrically valid track: {last_error}")
