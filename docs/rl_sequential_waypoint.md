# Consecutive waypoint navigation

`SequentialWaypointEnv` uses the Crazyflie CF2X and motor allocator shared by the hover and
single-waypoint tasks. The vehicle starts near `[0, 0, 1]` m and flies an ordered sequence in the
same PyBullet world. Each transition advances the active index once for each credited target.
Completing the last target terminates successfully. Safety failures terminate and the 20-second
default horizon truncates. Both modes use the inherited altitude (0.15–2.8 m), tilt (75°),
ground-contact and nonfinite-state checks. The workspace extends 4 m from the nominal start and
the active-target error limit is 6 m.

| Mode | Acceptance rule |
|---|---|
| `stop` | 0.5 s of continuous distance <0.20 m, speed <0.25 m/s, tilt <15°, and body rate <0.5 rad/s |
| `fly` | The center trajectory enters a sphere of configurable radius, 0.20 m by default |

Stop mode uses the single-waypoint dwell hook and clears the dwell counter at each target switch.
In fly mode a quadratic segment-sphere intersection detects passes between policy samples.
If the segment reaches several targets in order, the remaining segment is checked against the
next target. Surface tangency counts for this spherical task. Checks use policy-interval chords,
including when force evaluation causes additional simulator calls. Gate racing uses a different,
directional test at physics ticks.

The 19 observations have the same ordering, frame and scale as hover. The first three entries
are **drone minus active target**, in world coordinates with a 1 m scale. The rest are world
velocity / 2 m/s, the first two body-to-world rotation columns, body rate / 5 rad/s, and the previous
action. The four actions use hover-centered collective and the same body torque limits. The
remaining sequence is intentionally absent from this policy interface. A future paired
lookahead experiment could test turn anticipation, with a separate observation contract.
The racing environment already exposes explicit next-target information.

The default sequence is three straight targets with 0.85 m horizontal spacing. Other generators
produce a square-sided route, zigzag, alternating altitude or a seeded random walk with
bounded heading and altitude changes. Spacing describes the horizontal step, so an altitude
step increases 3D separation. `--waypoints-file` accepts a JSON array such as
`[[0.8, 0, 1.1], [1.6, 0.4, 1.3], [2.4, 0, 1.1]]`. Consecutive acceptance regions must be disjoint.
Targets must stay within 3.8 m of the nominal start and between 0.3 and 2.4 m altitude. The first
target must be outside the actual sampled start's acceptance region. Random generation retries
invalid layouts up to a bounded limit.

## Reward and metrics

Let `P` be the sum of decreases in distance to the active target and `k` the number of credited
waypoints in the policy interval. The progress reference switches at the event position. Stop
mode switches at the sampled state, so the change in target cannot itself earn progress. Fly mode
splits the original segment at each event and measures the remainder against the new target.

```text
stop: r = 2 P + 2 k - dt * (
          0.5 d + 0.25 ||v||² + 0.5 max(0,(3-trace(R))/2) + 0.02 ||omega||²
          + 0.005 mean(a²) + 0.01 mean((a-a_prev)²) + 0.1 limited)
      subtract 3 + 0.5 horizon * max(max_distance, initial_leg_distance) on failure

fly:  r = 2 P + 2 k - dt * (0.1 + 0.02 ||omega||² + 0.01 mean((a-a_prev)²))
      subtract 8 + horizon on failure
```

The stop-mode distance cost uses the target at the start of the step. The single-waypoint
residence term is removed because it could reward delaying sequence completion. Metrics record
active index, number/fraction completed, cumulative event times, leg times and full sequence
completion time. Times on a partial run only describe its credited legs.

The evaluation command supports deterministic hover and waypoint PPO checkpoints directly. The
separate upstream PID baseline uses the current target with the upstream 1 m reference-step cap
and runs at 240 Hz. PPO and constant thrust run at 60 Hz. PPO controls the drone through the
allocator for the full episode without any reference controller.

```sh
.venv/bin/python scripts/evaluate_sequential_waypoint.py --layout straight --mode stop --controllers hover waypoint pid --episodes 10
.venv/bin/python scripts/evaluate_sequential_waypoint.py --layout altitude --mode fly --controllers waypoint --episodes 1 --gui
.venv/bin/python scripts/train_sequential_waypoint.py --smoke
.venv/bin/python scripts/train_sequential_waypoint.py --layout zigzag --mode fly --init hover --timesteps 100000
```

A single no-perturbation headless check completed all three straight, stop-mode targets for
each of the two legacy policies and PID. That checks the environment and checkpoint interface.
Training smoke checks exercised checkpoint generation. Completion rates across randomized
sequences and comparable convergence across training seeds remain future experiments.
