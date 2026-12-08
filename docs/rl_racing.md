# Direct-control PPO racing infrastructure

`RacingEnv` uses the shared hover action pipeline, existing CF2X allocator, and upstream
`CtrlAviary` in PyBullet. An action produces an SI wrench and then a single command for four
bounded motor RPMs. Racing calls the original simulator once per 240 Hz physics tick, holding the
RPM command across all four ticks of a 60 Hz policy action. This permits contact and center-path
sampling without modifying the physics integrator or the installed package. The policy controls
thrust and body torques throughout.

The environment finishes on the last credited gate of the last requested lap. Unsafe altitude
(outside 0.15–4.2 m), workspace exit (more than 25 m horizontally from start, or 30 m from the active
target), tilt above 75°, frame collision, ground collision or nonfinite state terminates with
failure. The 20 s default horizon truncates. Frame contact takes precedence over ground contact
when both occur. Nonfinite output takes precedence over both. Contacts accumulated over the
current policy interval and safety failure at its endpoint suppress **all** crossing credit for
that interval. Earlier committed events stay in telemetry. An invalid or reverse event alone
does not terminate. See [Racing tracks and gate geometry](racing_tracks.md).

## Observations and actions

The policy receives 28 float32 observations. The first 19 match the hover contract exactly,
with the active gate center substituted as target.

| Entries | Quantity |
|---|---|
| 0–2 | Drone minus active gate center, world, scaled by 1 m |
| 3–5 | World velocity / 2 m/s |
| 6–11 | First two column vectors of the body-to-world rotation matrix |
| 12–14 | Body angular velocity / 5 rad/s |
| 15–18 | Previous normalized action |
| 19–21 | Active gate normal, unit vector in world coordinates |
| 22–24 | Drone minus next gate center, world, scaled by 1 m |
| 25 | Next gate exists, including across a lap boundary when applicable |
| 26–27 | Active gate opening width and height in metres |

Absent next gates have a zero relative vector and flag. Upright gates require no Euler angle
input, and aperture entries expose dimension changes. Next-gate orientation and dimensions
would be possible versioned additions. The action stays the same four-dimensional
`[-1,1]` box as hover. Thrust is `mg(1+0.6 a_T)`; max torque magnitudes are calculated as
`diag(J) * [8,8,4]`. The allocator retains bounded collective and scales torques jointly when
needed. The policy does not use a planned path or PID guidance.

## Reward

Define a gate-local cost `D(P) = ||P-C|| + 0.25 (O_h + O_v + max(0,s))`. The two `O` terms
are positive excess lateral and vertical error beyond the aperture after subtracting the
clearance margin. The signed distance `s` is positive behind a missed gate. Let `P_gain`
sum decreases in `D` on each subsegment under its active gate. Each accepted intersection
ends the old gate's subsegment and starts the next at the same point. Simply switching gates
does not produce reward.

```text
cost = 0.10 + 0.015 mean(a²) + 0.025 mean((a-a_prev)²)
       + 0.05 (1-cos(tilt)) + 0.005 ||omega_body||² + 0.10 allocation_limited
reward = 1.5 P_gain + 3 gates_credited + 5 I(track_complete) - dt cost
         - (8 + 0.25 horizon_seconds) I(unsafe_failure)
```

There is no speed bonus, linear-speed penalty or gate-center hold reward. For a fixed gate,
undiscounted potential differences cancel on a closed path, leaving the time and effort costs.
Previously cleared gates cannot provide new passage bonuses outside their next ordered lap.
Unsafe failure gives no progress or crossing credit in that policy interval and costs more
than idling for the remaining horizon with nominal actions. The reward weights are engineering
defaults. Discounting, recoveries and partial completion should be examined in later training.
Rate costs use `dt`, while event bonuses and the terminal penalties are applied once. The action
change term measures per-command change and is not mathematically invariant to control rate.
Reproduction commands use 60 Hz for PPO and 240 Hz for PID.

## Training, transfer and baseline interfaces

The new commands share SB3 setup, fixed held-out validation seeds, logs and checkpoint handling.
The trainer uses CPU, four sequential environments by default, 64×64 actor/critic, learning rate
3e-4, 512 steps per simulator per update, batch 256, ten epochs, discount 0.995 and GAE 0.95.
Smoke mode requests 256 steps with 128-step rollouts, two epochs and a one-second horizon.
SB3 rounds budgets to full rollouts. Selection prioritizes validation completion rate, then
mean fraction completed, lower mean failure-capped completion time, then reward. The
initial policy is a candidate. Validation is separate from the final test seeds. See the
[validation plan](racing_validation_plan.md) for all nine manual curriculum stages.

`--init hover`, `--init waypoint` or `--init PATH` initializes the actor from an existing checkpoint.
The flat SB3 MLP, activation, action/observation spaces and layer names/shapes are checked.
With a 19-entry source, the first 19 input columns are copied and the nine new ones set to zero.
Compatible actor hidden layers, action head and diagonal Gaussian log standard deviation are
copied. The critic, optimizer and counter are fresh. A 28-entry source requires AeroRL's racing
contract marker. Legacy 19-entry archives predate semantic markers, so for a custom archive
the caller is responsible for matching the documented feature order and normalization. A test
verifies equivalent deterministic actions for the expanded actor with the same original input.
`--resume` restores the optimizer and step counter for a matching course checkpoint. The full
environment and RNG states are not serialized, so resume is not a bitwise replay. Stage changes
with the same task contract can resume. Use actor initialization for a cross-contract transfer.

The legacy PPO baselines see the original 19-entry prefix, with gate center as the target. They
are allowed to stop short, which is informative about zero-shot approach behavior. Constant
thrust uses zero normalized action. The explicit upstream PID baseline runs at 240 Hz and gets
a reference 0.4 m beyond the gate plane, capped with the upstream 1 m reference step. This
provides direction guidance only to the baseline. Its physical command goes through the same
allocator, with the controller's wider authority. It is not a rate- or authority-matched
benchmark.

Evaluation records timestamped state, attitude, RPMs, body rates, gate index and target, speed,
limiting and wrench diagnostics. Episode metrics include completion fraction and success, leg
and complete lap times, clearance at credited gates, invalid/reverse/out-of-order attempts,
frame and ground collisions, attitude, motor limits and reward. The mean completion time
excludes partial runs. Capped time assigns failures the full horizon. Output includes exact
cases and checkpoint hashes, per-checkpoint and pooled summaries, trajectories and plots.
Repeat a `--policy` label to pool checkpoints trained with different seeds over the same cases.

GUI course colors show the active gate in orange, completed gates of the current traversal in
green and upcoming gates in blue. The display reports index, elapsed time and completion.
Use `--no-follow` for a fixed course overview or `--trail` for a rolling eight-second line trail.
Headless runs skip geometry visuals and camera work.

## Robustness and evidence

Use `--perturbation easy|medium|hard` to choose reset perturbations. Medium uses the hover
small preset, and hard uses uniform component bounds of 0.16 m, 0.20 m/s, 12° and 0.35 rad/s.
`--force START DURATION FX FY FZ` applies a world-frame force in newtons at the center of mass
on every affected physics tick. The time interval is left-inclusive and right-exclusive on
the 240 Hz grid. It is disabled by default. Perturbations and disturbances are independent of
the paired choice of controller. There are no mass, efficiency or sensor-noise randomization
hooks in this milestone.

Automated tests check center-path geometry and real contact queries alongside synthetic edge
cases. Sampled checks do not constitute swept-body collision detection. Transit between plane
samples is linearized, and deferred exact-plane crossings can be assigned a later time.
Contacts can be missed through tunneling, and the safety envelope is evaluated at the end of
the control interval. Observations omit full-course context and absolute altitude. They can
therefore alias states near the floor and workspace boundaries. Fixed and random layouts still
require dynamic validation.

The checkpoint tests and short PPO runs verify training and resume plumbing. The single-gate
headless checks exercised legacy inference and the geometric PID baseline. The newly saved
smoke checkpoints are pipeline artifacts. Full training, statistical comparisons, and
validation across layouts and disturbances belong to the next experimental session.
