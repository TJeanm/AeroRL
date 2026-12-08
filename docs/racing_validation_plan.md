# Racing experiment validation plan

Run from the repository root with the installed Python 3.12 virtual environment. Check
the existing hover and waypoint archives before starting. Use fresh output directory names
when repeating commands. Keep training reset seeds, fixed validation seeds, and final test
seeds distinct. Use the same episode seeds and courses for all controllers in a comparison.
Treat smoke checkpoints as disposable pipeline artifacts.

## Promotion criteria and pilot budgets

| Stage | Task | Initial new policy steps | Evidence to collect before promotion |
|---:|---|---:|---|
| 0 | Existing hover | 100,000 for a new-seed pilot | Reproduce final settled hover with ≥90% success across paired small perturbations |
| 1 | Existing single waypoint | 100,000 | ≥90% medium and establish the hard-range failure modes |
| 2 | Three sequential waypoints | 100,000 per mode | ≥90% complete sequences on unseen starts/layouts in each mode |
| 3 | Single wide gate | 100,000 | ≥90% clean forward passages with clearance and no collision |
| 4 | Aligned gates | 150,000 | ≥80% full track completions |
| 5 | Gentle turns, then slalom | 150,000 | Establish geometric PID and zero-shot baselines, then report holds, misses and recoveries |
| 6 | Altitude changes | 150,000 | Measure performance versus altitude, attitude and motor headroom |
| 7 | Randomized closed courses | 200,000 | Independent track and perturbation seeds, including both broad and tight layouts |
| 8 | Two laps on a fixed 3D circuit | 200,000 | Report full two-lap completion and flying lap times separately from the launch lap |

These are proposed targets. Gate rewards, margins and track geometry should be reviewed
against baseline failures before increasing budgets. Start with 10 paired cases for pilot
diagnosis, then use at least 50 held-out cases across at least three independent training seeds
for a promotion report. Report the individual seed results along with the pooled mean. Track
success means all gates in order and clean passage. Partial completion is a separate metric.

## Exact commands

Regression and zero-shot checks:

```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
.venv/bin/python -m pip check

.venv/bin/python scripts/evaluate_sequential_waypoint.py --mode stop --layout straight --controllers hover --episodes 10 --seed 30000
.venv/bin/python scripts/evaluate_sequential_waypoint.py --mode fly --layout altitude --controllers waypoint --episodes 10 --seed 30000
.venv/bin/python scripts/evaluate_sequential_waypoint.py --mode fly --layout random --controllers hover waypoint pid constant --episodes 50 --seed 31000
```

View a single gate and each predefined track. These runs use constant hover thrust and a fixed
camera to inspect geometry. Stop a run at any time before previewing the next.

```sh
.venv/bin/python scripts/evaluate_racing.py --stage 3 --controllers constant --perturbation none --episodes 1 --episode-seconds 8 --gui --no-follow

for track in single straight turns slalom altitude circuit 3d-circuit; do
  .venv/bin/python scripts/evaluate_racing.py --preset "$track" --controllers constant --perturbation none --episodes 1 --episode-seconds 8 --gui --no-follow --plot-episodes 0
done

.venv/bin/python scripts/evaluate_racing.py --stage 4 --controllers pid constant hover waypoint --episodes 10 --seed 30000
```

Smoke both task families before running PPO pilots:

```sh
.venv/bin/python scripts/train_sequential_waypoint.py --smoke --run-dir results/rl_sequential_waypoint/pipeline_smoke
.venv/bin/python scripts/train_racing.py --stage 3 --smoke --run-dir results/rl_racing/pipeline_smoke

.venv/bin/python scripts/train_sequential_waypoint.py --mode stop --layout random --init waypoint --timesteps 100000 --run-dir results/rl_sequential_waypoint/stop_seed0
.venv/bin/python scripts/train_sequential_waypoint.py --mode fly --layout random --init results/rl_sequential_waypoint/stop_seed0/best_model.zip --timesteps 100000 --run-dir results/rl_sequential_waypoint/fly_seed0

.venv/bin/python scripts/train_racing.py --stage 3 --timesteps 100000 --seed 0 --run-dir results/rl_racing/single_scratch
.venv/bin/python scripts/train_racing.py --stage 3 --init hover --timesteps 100000 --seed 0 --run-dir results/rl_racing/single_hover
.venv/bin/python scripts/train_racing.py --stage 3 --init waypoint --timesteps 100000 --seed 0 --run-dir results/rl_racing/single_waypoint
.venv/bin/python scripts/train_racing.py --stage 4 --init results/rl_racing/single_hover/best_model.zip --timesteps 150000 --run-dir results/rl_racing/straight_hover
.venv/bin/python scripts/train_racing.py --stage 4 --resume results/rl_racing/straight_hover/final_model.zip --timesteps 100000 --run-dir results/rl_racing/straight_resumed
.venv/bin/python scripts/train_racing.py --stage 7 --init results/rl_racing/straight_hover/best_model.zip --timesteps 200000 --run-dir results/rl_racing/random_closed
```

Evaluate held-out courses and compare initializations. Use these test seeds after choosing the
runs and promotion criteria on validation data. The stage 7 factory generates fresh closed
layouts on these seeds. An explicit JSON file can also replay one fixed unseen layout.

```sh
.venv/bin/python scripts/evaluate_racing.py --stage 3 --controllers pid hover waypoint --policy scratch=results/rl_racing/single_scratch/best_model.zip --policy from-hover=results/rl_racing/single_hover/best_model.zip --policy from-waypoint=results/rl_racing/single_waypoint/best_model.zip --episodes 50 --seed 30000
.venv/bin/python scripts/evaluate_racing.py --stage 7 --model results/rl_racing/random_closed/best_model.zip --controllers ppo pid --episodes 50 --seed 33000

mkdir -p results/rl_racing/tracks
.venv/bin/python -c 'from aerorl.racing.track_generator import generate_track; generate_track(38901, count=8, closed=True, max_turn_deg=65).save("results/rl_racing/tracks/held_out.json")'
.venv/bin/python scripts/evaluate_racing.py --track-file results/rl_racing/tracks/held_out.json --model results/rl_racing/random_closed/best_model.zip --episodes 10 --seed 34000
```

Use a matched initialization study over multiple training seeds. Each training seed has its own
directory. Repeated evaluation labels report both pooled and individual checkpoint metrics.

```sh
.venv/bin/python scripts/train_racing.py --stage 3 --init hover --timesteps 100000 --seeds 0 1 2 --validation-seed 10000 --run-dir results/rl_racing/single_multiseed
.venv/bin/python scripts/evaluate_racing.py --stage 3 --policy transfer=results/rl_racing/single_multiseed/seed-0/best_model.zip --policy transfer=results/rl_racing/single_multiseed/seed-1/best_model.zip --policy transfer=results/rl_racing/single_multiseed/seed-2/best_model.zip --controllers pid --episodes 50 --seed 35000
```

Use the same checkpoints and seeds for nominal and disturbed runs. Here, the force is 0.02 N
along world +y for 0.2 s, starting at 0.5 s. This places it before the end of most single-gate
episodes. Inspect telemetry to confirm its scheduled interval overlaps the flight.

```sh
.venv/bin/python scripts/evaluate_racing.py --stage 3 --model results/rl_racing/single_hover/best_model.zip --controllers ppo pid --perturbation hard --episodes 50 --seed 36000 --output-dir results/rl_racing/nominal_hard
.venv/bin/python scripts/evaluate_racing.py --stage 3 --model results/rl_racing/single_hover/best_model.zip --controllers ppo pid --perturbation hard --force 0.5 0.2 0 0.02 0 --episodes 50 --seed 36000 --output-dir results/rl_racing/disturbed_hard
.venv/bin/python scripts/evaluate_sequential_waypoint.py --mode fly --layout zigzag --controllers hover waypoint pid --force 1.0 0.2 0.02 0 0 --episodes 10 --seed 37000

.venv/bin/python scripts/evaluate_racing.py --stage 4 --model results/rl_racing/straight_hover/best_model.zip --controllers ppo --episodes 3 --seed 38000 --gui --trail
.venv/bin/python scripts/evaluate_racing.py --stage 8 --controllers pid --episodes 1 --gui --trail
```

## Handoff and interpretation

This session checked the geometry, timing, Gymnasium interfaces, seeded rollouts, transfer,
training and resume plumbing. Run a small paired comparison before committing to longer
training. Increase course complexity only after confirming the preceding gate regime.
Inspect trajectories, leg times, error counts, frame contacts and attitude traces alongside
the reward. Check collisions at high speed, both yaw directions, very narrow apertures
and repeated circuits in the GUI before drawing conclusions about race performance.

The full suite passed 143 tests, including the 99 existing tests. The smoke runs saved
checkpoints after 256 steps per task. Racing resumed for 128 more steps on the straight
preset. A two-seed scratch smoke and pooled evaluation also ran. The Apple M3 GUI smoke
completed one single-gate PID pass. On one nominal straight sequence, both legacy PPO
policies and PID completed all three waypoints. These single-case outcomes verify the
entry points and give no estimate of success rates. Logs and telemetry are stored under
`results/rl_racing/development_smoke/` and `results/rl_sequential_waypoint/development_smoke/`.
