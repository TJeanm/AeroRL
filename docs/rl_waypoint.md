# Reinforcement learning for single 3D waypoints

This milestone extends commit `2e983a3` without changing the Crazyflie model,
PyBullet physics, motor allocation or existing hover policy interface. One target
is fixed for an episode: the drone must move toward it using thrust/body torques,
decelerate, and hold position. No PID, velocity controller, reference trajectory
or planner supplies PPO actions. There are no gates, tracks, vision or obstacles.

## Environment and hover compatibility

`WaypointEnv` subclasses `HoverEnv`. Two task hooks separate reward/status and
safety limits from the existing physics/action pipeline. Hover defaults retain
their original values. A direct comparison against the committed hover source
produced identical observations, rewards and episode flags for 473 transitions
across five seeds; all existing hover tests still run in the full suite.

The observations retain **19 float32 entries**, with exactly the hover ordering:
world position minus target (3, scale 1 m), world velocity (3, scale 2 m/s),
world directions of body x and body y (6 rotation entries), body angular velocity
(3, scale 5 rad/s), and previous normalized action (4). Body z is reconstructible
by a cross product. No Euler discontinuity is introduced into the policy input.
Relative position changes for every sampled or explicit target. Position/rate
observations are scaled, not clipped to a small training envelope.

The same four actions lie in `[-1,1]`:

```text
T = m*g*(1 + 0.6*a_T)
[tau_x,tau_y,tau_z] = diag(J)*[8,8,4]*[a_roll,a_pitch,a_yaw]
```

The unchanged allocator converts this SI wrench to four bounded motor RPMs and
reports limiting, achieved wrench and residuals. Zero action is hover thrust,
not stopped motors. The policy acts at **60 Hz**, holding RPM for four upstream
**240 Hz** physics updates. There is no change to dynamics or actuator authority.

Keeping this interface enables direct loading of the hover policy. It does not
guarantee generalization: waypoint errors are much larger than the hover training
distribution. Relative coordinates describe free-flight motion well, but absolute
floor/altitude limits are not fully observable when target height varies. This is
a known boundary-state aliasing limitation of retaining the 19-entry interface;
safe target margins reduce exposure. Dwell is a reported metric, not a hidden
input to the reward. Time limits are handled as truncations.

## Targets, starts and curriculum presets

Each reset begins near `[0,0,1]` m, not near the previous target. The seeded local
Gymnasium generator samples horizontal angle uniformly, horizontal radius
uniformly in `[0,max_distance]`, and a uniform vertical offset. Rejection enforces
the **actual 3D distance from the sampled starting position**, plus target z in
`[0.3,2.4]` m. This distribution is radial-uniform/rejection sampled, not uniform
in 3D volume. All directions and both altitude signs occur.

| Difficulty | Minimum/maximum target distance | Vertical offset | Initial perturbations |
|---|---|---|---|
| easy | 0.35–0.80 m | ±0.20 m | Hover `easy`: ±0.04 m, ±0.03 m/s, ±3°, ±0.05 rad/s |
| medium | 0.80–1.80 m | ±0.50 m | Hover `small`: ±0.10 m, ±0.10 m/s, ±8°, ±0.20 rad/s |
| hard | 1.50–2.80 m | ±0.80 m | Hover `small` |

`--min-distance`, `--max-distance` and `--vertical-range` override training region
defaults. Minimum random distance must exceed 0.2 m, so sampled goals are never
initially inside the success radius. Fixed targets are available through
`reset(options={"target": [x,y,z]})`, `--target X Y Z`, or a JSON list supplied
with `--targets-json` (one entry per requested evaluation episode). Explicit
targets bypass curriculum distance limits but retain safe altitude/workspace
checks; coincident explicit targets are useful for unit tests, not training data.

Difficulty is an explicit preset selected for each run. There is no automatic
curriculum framework. Resume can intentionally move a waypoint policy to a new
region while preserving its learned optimizer; these transitions must be named
and reported separately from same-distribution experiments.

## Reward version 2 and stable-target success

Let d be target distance in m, v world linear velocity, omega body angular
velocity, R body-to-world orientation, a the normalized action, and L the actual
allocator limiting flag. The reward is:

```text
progress = d_previous - d_current
hold = 0.5*exp(-(d/0.25)^2)
cost = 0.5*d + 0.25*||v||² + 0.5*(3-trace(R))/2 + 0.02*||omega||²
       + 0.005*mean(a²) + 0.01*mean((a-a_previous)²) + 0.1*L
reward = 2*progress + dt*(hold-cost) - failure_penalty*I(unsafe)
failure_penalty = 3 + 0.5*horizon_seconds*max(max_distance, initial_distance)
```

Progress is the change in a distance potential: over an undiscounted closed path
it telescopes to zero. It is not a speed bonus and not a claim of exact
policy-invariant shaping under PPO's discount. Distance and speed costs make
waiting far away or oscillating costly. The hold term is maximized at the target,
while velocity/rate/effort costs prefer a settled state. Stable hovering at the
nontrivial initial position earns negative reward. There is **no terminal success
bonus**. The failure penalty scales with the episode/target region so a fast crash
is not an attractive escape from paying distance cost while waiting at the start.
Physical acceleration is still produced only by the upstream simulator.

An initial reward-v1 experiment ended episodes as soon as dwell succeeded. That
was a mistake with positive residence reward: delaying completion could earn more
than settling immediately. It also destabilized fine-tuning. Version 2 therefore
continues the fixed-target episode for the **full 12 s** (configurable) except on
unsafe failure. It records first stabilization time, but final episode success
requires an uninterrupted final **0.5 s** with:

- distance <0.20 m;
- speed <0.25 m/s;
- tilt <15°;
- body angular-speed magnitude <0.5 rad/s.

Every violation resets dwell to zero. Crossing at high speed does not qualify;
settling early and subsequently leaving does not yield final success. The
first-stabilization metric is reported only for episodes that also pass the final
dwell criterion. No early success termination removes future residence reward.

Unsafe failure means ground contact, z outside `[0.15,2.8]` m, target error >4.5 m,
distance from `[0,0,1]` >4 m, tilt >75°, or non-finite simulator state. The wider
tilt/workspace limits accommodate navigation rather than the hover task's small
deviation envelope. Horizon expiration is `truncated=True`. On non-finite physics
output, inherited logic returns the last finite observation and explicit failure.

## Training, transfer and resume

All models use installed SB3 PPO on CPU, one PyTorch thread, four sequential
`DummyVecEnv` simulations, 64/64-unit actor/critic, learning rate 3e-4, 512 policy
steps per environment per rollout, batch 256, ten epochs, gamma 0.995 and GAE
lambda 0.95. The initial scratch log-standard-deviation is −1. No PPO algorithm
is implemented locally. Smoke mode uses one environment, 128-step rollouts and
two epochs. Full rollouts can round requested total steps upward.

Initialization choices are deliberately distinct:

1. **Scratch:** fresh actor, critic and optimizer; navigation counter starts at 0.
2. **`--init-hover`:** copy actor MLP, action head and learned log standard
   deviation from the hover archive. The critic and optimizer are fresh, because
   the task/reward changed. Navigation counter starts at 0; previous hover
   training compute is additional prior work, not free training.
3. **`--resume`:** load a compatible waypoint-v2 model, critic, optimizer and
   timestep counter. Steps requested are additional. A hover or reward-v1 archive
   is rejected for resume. Full simulator/RNG/rollout state is not saved, so this
   is not a bitwise continuation.

Training saves `starting_model.zip`, checkpoints every 50,000 steps, `final_model.zip`,
`best_model.zip`, per-environment episode CSVs, `progress.csv`, `validation.csv`,
configuration/source-archive hashes and actual timestep/wall-time results.
Directories must be new. All output stays under ignored `results/rl_waypoint/`;
hover results are never overwritten.

Validation uses the same eight reset seeds, 10000–10007, at initialization and
every 25,000 steps plus training end. Selection is lexicographic: success rate,
then lower mean capped first-stabilization time (failures count as the full
horizon), then higher mean reward. Thus fast crashes cannot win selection and
an initial pretrained actor is retained if training damages it. Final test seeds
30000+ are not used for checkpoint selection. Final evaluation uses deterministic
inference. One seed's results cannot establish a general learning advantage.

## Commands

Run from the AeroRL repository root; use new run/output directory names:

```sh
# Short pipeline check, not proof of learned navigation.
.venv/bin/python scripts/train_waypoint.py --smoke --run-dir results/rl_waypoint/my_smoke

# Scratch and hover-actor transfer, equal additional training budgets.
.venv/bin/python scripts/train_waypoint.py --difficulty medium --total-timesteps 100000 --seed 0 --run-dir results/rl_waypoint/my_scratch
.venv/bin/python scripts/train_waypoint.py --difficulty medium --total-timesteps 100000 --seed 0 --init-hover results/rl_hover/small_seed0/best_model.zip --run-dir results/rl_waypoint/my_transfer

# Continue an existing waypoint-v2 model; never pass a hover archive to --resume.
.venv/bin/python scripts/train_waypoint.py --difficulty medium --total-timesteps 100000 --resume results/rl_waypoint/my_scratch/final_model.zip --run-dir results/rl_waypoint/my_continued

# Paired held-out comparison: new policy, unmodified hover policy and PID.
.venv/bin/python scripts/evaluate_waypoint.py --difficulty medium --model results/rl_waypoint/my_transfer/best_model.zip --episodes 50 --seed 30000

# Fixed example or random goals in the native PyBullet GUI.
.venv/bin/python scripts/evaluate_waypoint.py --difficulty medium --model results/rl_waypoint/my_transfer/best_model.zip --controllers ppo --target 1.5 0.8 1.3 --episodes 1 --gui
.venv/bin/python scripts/evaluate_waypoint.py --difficulty hard --model results/rl_waypoint/my_transfer/best_model.zip --controllers ppo --episodes 3 --seed 32000 --gui

.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
.venv/bin/python -m pip check
```

## Evaluation and classical baseline

`cases.json` saves exact targets and initial conditions. The evaluator asserts
these match across compared controllers. For custom target sequences, save an
array of `[x,y,z]` arrays and pass `--targets-json`; seeds still determine starts.
Every episode has CSV telemetry; the first two per controller also have plots.
Outputs include a comparison figure, aggregate JSON, per-episode metrics and
checkpoint SHA-256 hashes. Telemetry records target/position, error/progress,
linear velocity, attitude, body rates, RPM, requested/achieved wrench, dwell and
allocation/motor-bound flags. Angles in CSV/plots are radians; distances are m,
velocities m/s and rates rad/s.

Reported metrics include final/minimum distance, time first inside the radius,
first *stable* dwell time, final success, position RMSE, speed/rate RMS, maximum
tilt, saturation fractions, duration and reward. Read distance/RMSE with success
and duration: a short crash can otherwise appear deceptively good. Capped time
assigns failed episodes the entire horizon, not their crash time.

The explicit PID baseline runs upstream `DSLPIDControl` at its validated 240 Hz.
It uses upstream `_calculateNextStep(...,step_size=1)` to cap the instantaneous
reference error at one metre. Raw distant target steps caused attitude-limit
failures during calibration; this standard upstream helper avoids that
unnecessary handicap. PID alone receives this reference; PPO receives only the
true target-relative observation and never calls it. PID also has physical RPM
authority beyond the conservative PPO torque range. Both use the same physics,
allocator, goals and seeded starts. This is not a computation/authority-matched
benchmark or evidence about optimally tuned classical control.

## Experiments and results

Phase A: environment/hover tests passed; target sampling, progress, dwell,
termination and allocator behavior were checked in headless simulation. Phase B:
easy/medium target probes were reachable with the existing controllers. The
unmodified hover policy already generalized to many larger target-relative
errors, a consequence of the observation design rather than new navigation
training. This zero-shot baseline is essential to interpreting fine-tuning.

The reward-v1 diagnostic runs used 100,352 new steps per strategy. Scratch had no
validation successes. The transferred actor began at 8/8, but training degraded
it; best selection retained its initialization. These runs are retained as
diagnostic evidence, not reported as successful new navigation learning. Reward
version 2 corrected early-success incentive and increased attitude/rate costs
before further experiments.

Both final v2 medium runs requested 100,000 new steps and completed **100,352**
steps after rollout rounding. Scratch took 38.8 s; actor transfer took 36.7 s on
this machine. Checkpoint selection retained scratch at **75,000** steps and
transfer at **50,000** steps. Later transfer updates degraded validation success
to zero, so `final_model.zip` is **not** the recommended navigation model. Use
`best_model.zip`. No training run lasted hours; the diagnostic and final runs
were separate bounded experiments, not silently accumulated into one result.

Final medium comparison used the same fifty cases, seeds **30000–30049**, never
used for selection. Mean initial target distance was 1.266 m. Every successful
episode ran the full twelve seconds and passed its final continuous dwell test:

| Controller | Success | First stable dwell, successful cases | Mean final distance | Travel position RMSE |
|---|---:|---:|---:|---:|
| Scratch PPO, selected at 75k | 0/50 | — | 1.491 m | 1.290 m |
| Hover-actor fine-tune, selected at 50k | 50/50 | 3.652 s | 0.0303 m | 0.3435 m |
| Unmodified hover policy | 50/50 | 3.619 s | 0.0201 m | 0.3885 m |
| Upstream PID, 240 Hz, 1 m reference cap | 50/50 | 2.046 s | 0.0222 m | 0.2569 m |

This supports **rapid transfer of existing low-level regulation knowledge**, not
a claim that navigation fine-tuning created all the capability. The hover actor
already reached unseen waypoints before updates. Fine-tuning reduced travel RMSE
but did not improve mean held-out settling time or final accuracy over that
zero-shot policy. Scratch did not learn reliable navigation within this budget;
it is not evidence that scratch PPO cannot learn with a better staged curriculum
or more validated training. Prior hover training (275k selected-checkpoint steps)
is additional compute behind the transfer strategy.

Out-of-distribution hard testing used fifty **different seeds, 31000–31049**,
with mean starting distance 2.097 m:

| Controller | Success | Mean final distance, including failures |
|---|---:|---:|
| Medium-fine-tuned PPO | 40/50 | 0.3117 m |
| Unmodified hover policy | 47/50 | 0.0615 m |
| Upstream PID | 50/50 | 0.0362 m |

The fine-tuned policy failed eight times on unsafe altitude and twice on attitude
limits. The unmodified hover policy had one altitude failure and two timeouts.
Thus medium-task optimization **reduced broader generalization**. Neither PPO
model is demonstrated reliable for every hard/low-altitude target. PID was faster
on the reported tasks and fully successful on this sample; these findings do not
show PPO outperforming classical control. All allocation-limiting fractions in
these comparisons were zero, so failures were control/generalization problems,
not silent motor clipping.

Saved evidence under `results/rl_waypoint/` includes:

- `scratch_medium_100k/`, `transfer_medium_100k/`: reward-v1 diagnostic runs;
- `v2_scratch_medium_100k/`, `v2_transfer_medium_100k/`: final matched-budget runs;
- `heldout_medium_transfer/`, `heldout_medium_scratch/`: identical medium test cases;
- `heldout_hard_transfer/`: the hard stress test;
- `gui_fixed_target/`, `gui_random_targets/`: native PyBullet demonstrations;
- baseline and smoke directories retain the staged validation evidence.

Launch the actual selected model, including the requested example:

```sh
.venv/bin/python scripts/evaluate_waypoint.py --difficulty medium --model results/rl_waypoint/v2_transfer_medium_100k/best_model.zip --controllers ppo --target 1.5 0.8 1.3 --episodes 1 --seed 32000 --gui
.venv/bin/python scripts/evaluate_waypoint.py --difficulty medium --model results/rl_waypoint/v2_transfer_medium_100k/best_model.zip --episodes 50 --seed 33000
```

The GUI uses a non-colliding stock PyBullet sphere at the goal, world-fixed camera
framing both the target and drone, and distance/dwell/status text. This marker is
only visualization and supplies no camera observation or guidance to PPO. The
fixed example succeeded with the Apple M3 OpenGL renderer and clean shutdown.
It first satisfied dwell at 3.70 s and ended at 0.0297 m error after twelve
seconds. Two additional random medium GUI cases on seeds 32001–32002 also
succeeded, with mean final error 0.0283 m. The consolidated medium/hard comparison
and validation-learning curves are saved under `results/rl_waypoint/final_comparison/`.

The full suite passed **99 tests**, including the original hover tests, both
termination styles, allocation integration, closed-loop progress telescoping,
fast-crossing/dwell interruption, actor-only transfer, fresh optimizer/critic,
and compatible waypoint resume. Lint, formatting, dependency and whitespace
checks passed. Only the existing upstream Gymnasium space-precision warnings
remained. No physics, allocator, hover scripts, checkpoints or README were
rewritten; the hover environment change only extracts task hooks and default
safety values while preserving its original behavior.

## Limitations and next milestone

This remains a single waypoint in an obstacle-free stock simulator, with no motor
lag, sensor noise, delay, battery variation or real-world validation. Results
apply only to the configured safe target regions and initial perturbations.
Optional consecutive waypoints are deferred until single-target learning and
transfer are understood. A useful next step is reproducible multi-seed training
and stress tests, followed by sequential waypoint acquisition with preserved
stability. Gate geometry, racing rewards and vision remain separate work.
