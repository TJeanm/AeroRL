# Racing tracks and gate geometry

The installed gym-pybullet-drones 2.2.0 package contains a racer drone asset. AeroRL uses the
existing Crazyflie CF2X. No reusable race courses or gate assets were present in that installed
package. Each AeroRL gate has four native static PyBullet boxes with the same visual and
collision dimensions. The inner edges of the boxes define the opening. Frame thickness sets
both bar width and depth along the plane normal. There is no collision surface inside the
opening. A gate can also be visual only for diagnostics.

## Coordinate system and crossing

Positions are in world metres. Yaw is in radians, positive around world +z. A gate with yaw zero
faces world +x. For yaw θ, the orthonormal basis is

```text
n = [ cos θ, sin θ, 0]         positive passage direction
h = [-sin θ, cos θ, 0]         horizontal axis of the opening
v = [     0,     0, 1]         vertical axis of the opening

signed distance s(P) = n · (P − C)
intersection fraction t = s(P0) / (s(P0) − s(P1))
intersection Q = P0 + t (P1 − P0)
clearance = min(width/2 − |h · (Q − C)|, height/2 − |v · (Q − C)|)
```

The tracker requires a change from the strict negative side to the strict positive side, using
a 1e-8 m plane band. Leaving the plane after a start on it earns no passage. An exact-plane
sample between opposite sides defers credit until the exit side is known, retaining the first
point on the plane. Returning to the approach side discards that point. A deferred event is
timestamped at the start of the confirming segment. A forward event earns credit only at the
currently active gate and with enough clearance. Reverse crossings, misses outside the usable
opening and valid crossings of other gates have separate counts. Reverse and invalid counts
refer to the active gate. Each completed traversal advances the order exactly once.

The default margin is 0.065 m. The installed CF2X collision cylinder has 0.06 m radius and
0.025 m length, so a sphere with radius `hypot(0.06, 0.025/2)` encloses it. The margin is a
conservative center-path aperture approximation. It does not account for the entire swept
volume across finite bar depth. PyBullet samples actual frame contacts at each physics tick.
An oblique glancing strike can still occur even if center-plane clearance was sufficient.

## Presets

| Preset | Gates | Description |
|---|---:|---|
| `single` | 1 | Straight approach from a hover start |
| `straight` | 4 | Aligned gates |
| `turns` | 4 | Progressive heading changes |
| `slalom` | 5 | Alternating lateral positions |
| `altitude` | 4 | Same horizontal line with changing heights |
| `circuit` | 5 | Closed rectangular route with an approach gate along a side |
| `3d-circuit` | 5 | Closed circuit with turns and height changes |

Fixed presets support horizontal spacing scale, opening dimensions and an optional visual-only
mode. Stage 3 widens the single opening to 1.6 × 1.2 m. The base presets use 1.0 × 0.9 m apertures
and a 1.2 m spacing scale. A closed track is an ordered cycle. Extra laps require completing all
gates again in the same order. First-lap time starts at the configured spawn, partway into the
approach leg. Later laps are timed from the preceding lap's final gate. Incomplete laps
contribute no lap times.

For a randomized open track, seeded heading increments and approximately fixed horizontal spacing
advance a short walk. Closed tracks start from a regular polygon with bounded angle perturbations,
when the configured turn limit permits them. Independent bounded gate heights ensure that
adjacent altitude differences, including the closing leg, stay within `--altitude-change`.
This sets a maximum, not a required change. The generator retries at most 150 times. For
example, an eight-gate closed course needs at least 45° of turn allowance. Larger spacing,
apertures or counts can require a different configuration.

Validation checks unique IDs, finite coordinates, safe frame altitude, opening size, an approach
side for the start and each leg, minimum horizontal leg spacing, heading changes, and overlapping
oriented outer frame bounds. Start clearance is checked against those bounds. The overlap test
is conservative since it treats the whole frame bounding box as solid. These are geometric
checks and dynamic feasibility must be evaluated separately.

## JSON files

Save and load using `Track.save(path)` and `Track.load(path)`. The gate array defines traversal
order. A one-gate JSON example follows.

```json
{
  "name": "example",
  "start": [0.0, 0.0, 1.2],
  "closed": false,
  "gates": [
    {
      "id": "g1",
      "center": [1.2, 0.0, 1.2],
      "yaw": 0.0,
      "width": 1.6,
      "height": 1.2,
      "thickness": 0.07,
      "collision": true
    }
  ]
}
```

```sh
mkdir -p results/rl_racing/tracks
.venv/bin/python -c 'from aerorl.racing.tracks import preset_track; preset_track("turns").save("results/rl_racing/tracks/turns.json")'
.venv/bin/python scripts/evaluate_racing.py --track-file results/rl_racing/tracks/turns.json --controllers pid --episodes 3
```

Each evaluation saves exact tracks and starts in `cases.json`. To replay a captured track, save
its `track` object as a standalone JSON file and pass it via `--track-file`.
