"""Common entry points for the sequential-waypoint and racing experiments."""

import argparse
import csv
import hashlib
import json
import time
from datetime import datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
from matplotlib.figure import Figure
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from aerorl.envs.disturbance import ForcePulse
from aerorl.envs.racing_env import RacingEnv
from aerorl.envs.sequential_waypoint_env import SequentialWaypointEnv
from aerorl.racing.curriculum import STAGES
from aerorl.racing.track_generator import generate_track
from aerorl.racing.tracks import PRESETS, Track, preset_track
from aerorl.utils.course_evaluation import evaluate_episode, plot_episode, summarize
from aerorl.utils.course_training import CourseValidation, course_model

ROOT = Path(__file__).resolve().parents[2] / "results"
LEGACY = {
    "hover": ROOT / "rl_hover/small_seed0/best_model.zip",
    "waypoint": ROOT / "rl_waypoint/v2_transfer_medium_100k/best_model.zip",
}


def course_parser(task, *, training):
    parser = argparse.ArgumentParser(
        description=f"{'Train' if training else 'Evaluate'} PPO on {task}."
    )
    if task == "racing":
        parser.add_argument(
            "--stage",
            type=int,
            choices=STAGES,
            default=3,
            help="manual curriculum stage (see docs/racing_validation_plan.md)",
        )
        track = parser.add_mutually_exclusive_group()
        track.add_argument("--preset", choices=(*PRESETS, "random"))
        track.add_argument("--track-file", type=Path)
        parser.add_argument("--laps", type=int)
        parser.add_argument("--gate-count", type=int)
        parser.add_argument("--width", type=float)
        parser.add_argument("--height", type=float)
        parser.add_argument("--clearance", type=float)
        parser.add_argument("--closed", action=argparse.BooleanOptionalAction, default=None)
        parser.add_argument("--max-turn", type=float, default=65)
        parser.add_argument("--altitude-change", type=float, default=0.25)
        parser.add_argument("--visual-only-gates", action="store_true")
    parser.add_argument("--layout", choices=SequentialWaypointEnv.layouts)
    parser.add_argument(
        "--waypoints-file", type=Path, help="JSON array of ordered world xyz points"
    )
    parser.add_argument("--waypoint-count", type=int, default=3)
    parser.add_argument("--mode", choices=("stop", "fly"))
    parser.add_argument("--radius", type=float, default=0.2)
    parser.add_argument("--spacing", type=float)
    parser.add_argument("--episode-seconds", type=float)
    parser.add_argument("--perturbation", choices=("none", "easy", "medium", "hard"))
    parser.add_argument(
        "--force",
        nargs=5,
        type=float,
        metavar=("START", "DURATION", "FX", "FY", "FZ"),
        help="world-frame force pulse in N, start and duration in s",
    )
    parser.add_argument("--seed", type=int, default=0 if training else 30000)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="run these training seeds" if training else "evaluate these exact episode seeds",
    )
    return parser


def environment_factory(task, args, *, pid=False, gui=False):
    stage = STAGES[args.stage] if task == "racing" else STAGES[2]
    defaults = stage.defaults
    kwargs = dict(control_freq=240 if pid else 60, render_mode="human" if gui else None)
    if args.episode_seconds is not None:
        kwargs["episode_seconds"] = args.episode_seconds
    elif getattr(args, "smoke", False):
        kwargs["episode_seconds"] = 1.0
    if args.perturbation:
        kwargs["randomization"] = {"medium": "small", "hard": "hard"}.get(
            args.perturbation, args.perturbation
        )
    if args.force:
        if stage.task not in (RacingEnv, SequentialWaypointEnv):
            raise ValueError("force pulses are supported for sequential waypoints and racing")
        start, duration, *force = args.force
        kwargs["disturbance"] = ForcePulse(start, duration, tuple(force))
    if stage.task is RacingEnv:
        if args.waypoints_file or args.layout or args.mode:
            raise ValueError("use a gate track for racing stages and waypoint layouts at stage 2")
        name = args.preset or defaults["preset"]
        if args.track_file:
            kwargs["track"] = Track.load(args.track_file)
        else:
            width = args.width if args.width is not None else defaults.get("width", 1.0)
            height = args.height if args.height is not None else defaults.get("height", 0.9)
            # Selecting a different preset replaces the stage's track-specific defaults.
            if args.preset and args.preset != defaults["preset"]:
                width = args.width if args.width is not None else 1.0
                height = args.height if args.height is not None else 0.9
            common = dict(width=width, height=height, collision=not args.visual_only_gates)
            if name == "random":
                closed = args.closed if args.closed is not None else defaults.get("closed", False)
                count = args.gate_count if args.gate_count is not None else (8 if closed else 5)
                kwargs["track_factory"] = partial(
                    generate_track,
                    count=count,
                    closed=closed,
                    spacing=args.spacing if args.spacing is not None else 1.4,
                    max_turn_deg=args.max_turn,
                    altitude_change=args.altitude_change,
                    **common,
                )
            else:
                if args.closed is not None:
                    raise ValueError("--closed and --no-closed configure randomized tracks")
                kwargs["track"] = preset_track(
                    name, spacing=args.spacing if args.spacing is not None else 1.2, **common
                )
        kwargs["laps"] = args.laps if args.laps is not None else defaults.get("laps", 1)
        if args.clearance is not None:
            kwargs["clearance"] = args.clearance
        kwargs["follow"] = getattr(args, "follow", True)
        kwargs["trail"] = getattr(args, "trail", False)
    elif stage.task is SequentialWaypointEnv:
        if getattr(args, "preset", None) or getattr(args, "track_file", None):
            raise ValueError("stage 2 uses waypoint layouts or --waypoints-file")
        kwargs.update(
            layout=args.layout or "straight",
            count=args.waypoint_count,
            mode=args.mode or defaults["mode"],
            radius=args.radius,
            spacing=args.spacing if args.spacing is not None else 0.85,
            follow=getattr(args, "follow", True),
        )
        if args.waypoints_file:
            kwargs["waypoints"] = json.loads(args.waypoints_file.read_text())
    else:
        if any(
            (
                getattr(args, "preset", None),
                getattr(args, "track_file", None),
                args.waypoints_file,
                args.layout,
                args.mode,
            )
        ):
            raise ValueError("stages 0 and 1 use the original hover and waypoint tasks")
        kwargs.update(defaults)
    return stage, partial(stage.task, **kwargs)


def _json(path, values):
    path.write_text(json.dumps(values, indent=2, default=str) + "\n")


def _csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(
            {
                key: json.dumps(value) if isinstance(value, tuple) else value
                for key, value in row.items()
            }
            for row in rows
        )


def _checkpoint(path):
    if path == "hover" or path == "waypoint":
        path = LEGACY[path]
    path = Path(path)
    if not path.is_file() and path.suffix != ".zip":
        path = path.with_suffix(".zip")
    if not path.is_file():
        raise ValueError(f"checkpoint does not exist: {path}")
    return path


def _config(args):
    config = vars(args).copy()
    config["versions"] = {
        package: version(package)
        for package in (
            "gymnasium",
            "gym-pybullet-drones",
            "pybullet",
            "stable-baselines3",
            "torch",
        )
    }
    for key in ("track_file", "waypoints_file"):
        path = config.get(key)
        if path:
            config[f"{key}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return config


def train_main(task):
    parser = course_parser(task, training=True)
    parser.add_argument("--timesteps", "--total-timesteps", type=int)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--validation-seed", type=int, default=10000)
    parser.add_argument("--validation-episodes", type=int, default=8)
    parser.add_argument("--eval-freq", type=int, default=10000)
    parser.add_argument("--checkpoint-freq", type=int, default=25000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--init", help="copy actor only from hover, waypoint, or a .zip checkpoint")
    source.add_argument("--resume", help="resume optimizer and steps from matching task checkpoint")
    args = parser.parse_args()
    seeds = args.seeds if args.seeds is not None else [args.seed]
    if len(set(seeds)) != len(seeds) or min(seeds) < 0 or args.validation_seed < 0:
        parser.error("seeds must be unique and nonnegative")
    if min(args.n_envs, args.validation_episodes, args.eval_freq, args.checkpoint_freq) < 1:
        parser.error("environment, validation and checkpoint counts must be positive")
    try:
        stage, factory = environment_factory(task, args)
        initialize = _checkpoint(args.init) if args.init else None
        resume = _checkpoint(args.resume) if args.resume else None
        timesteps = (
            args.timesteps
            if args.timesteps is not None
            else (256 if args.smoke else stage.initial_budget)
        )
        if timesteps <= 0:
            raise ValueError("timesteps must be positive")
        n_envs = 1 if args.smoke else args.n_envs
        validation_count = 2 if args.smoke else args.validation_episodes
        validation_seeds = range(args.validation_seed, args.validation_seed + validation_count)
        if any(set(range(seed, seed + n_envs)).intersection(validation_seeds) for seed in seeds):
            raise ValueError("validation reset seeds must differ from training reset seeds")
        root = args.run_dir or ROOT / f"rl_{task}" / stage.name / datetime.now().strftime(
            "%Y%m%d-%H%M%S-%f"
        )
        torch.set_num_threads(1)
        for seed in seeds:
            directory = root / f"seed-{seed}" if len(seeds) > 1 else root
            directory.mkdir(parents=True, exist_ok=False)

            def monitored(index):
                return Monitor(
                    factory(),
                    str(directory / f"env_{index}"),
                    info_keywords=("is_success", "termination_reason"),
                )

            validation_env = factory()
            try:
                env = DummyVecEnv([partial(monitored, i) for i in range(n_envs)])
                try:
                    env.seed(seed)
                    contract = getattr(validation_env, "task_contract", f"{stage.name}-v2/19")
                    model = course_model(
                        env,
                        contract,
                        seed=seed,
                        smoke=args.smoke,
                        initialize=initialize,
                        resume=resume,
                    )
                    _json(
                        directory / "config.json",
                        dict(
                            **_config(args),
                            actual_seed=seed,
                            task=contract,
                            stage_name=stage.name,
                            requested_timesteps=timesteps,
                            validation_seeds=list(validation_seeds),
                            source_sha256=hashlib.sha256(
                                (initialize or resume).read_bytes()
                            ).hexdigest()
                            if initialize or resume
                            else None,
                        ),
                    )
                    model.set_logger(configure(str(directory), ["stdout", "csv"]))
                    model.save(directory / "starting_model")
                    callback = CourseValidation(
                        validation_env,
                        directory,
                        seeds=validation_seeds,
                        interval=128 if args.smoke else args.eval_freq,
                    )
                    checkpoint = CheckpointCallback(
                        max(1, (128 if args.smoke else args.checkpoint_freq) // n_envs),
                        str(directory / "checkpoints"),
                        name_prefix="course",
                    )
                    before, start = model.num_timesteps, time.monotonic()
                    try:
                        model.learn(
                            total_timesteps=timesteps,
                            reset_num_timesteps=not bool(resume),
                            callback=[callback, checkpoint],
                        )
                    except KeyboardInterrupt:
                        model.save(directory / "interrupted_model")
                        raise
                    model.save(directory / "final_model")
                    _json(
                        directory / "training_result.json",
                        dict(
                            total_model_timesteps=model.num_timesteps,
                            additional_timesteps=model.num_timesteps - before,
                            wall_seconds=time.monotonic() - start,
                            best_score=callback.best_score,
                        ),
                    )
                    print(f"Saved {directory}", flush=True)
                finally:
                    env.close()
            finally:
                validation_env.close()
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))


def evaluate_main(task):
    parser = course_parser(task, training=False)
    parser.add_argument("--model", help="PPO checkpoint")
    parser.add_argument(
        "--controllers", nargs="+", choices=("ppo", "hover", "waypoint", "pid", "constant")
    )
    parser.add_argument(
        "--policy",
        action="append",
        default=[],
        metavar="LABEL=CHECKPOINT",
        help="repeat a label to aggregate several training checkpoints",
    )
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--follow", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--trail", action="store_true", help="draw a rolling GUI flight trail in racing"
    )
    parser.add_argument("--plot-episodes", type=int, default=1)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    seeds = (
        args.seeds if args.seeds is not None else list(range(args.seed, args.seed + args.episodes))
    )
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds) or args.plot_episodes < 0:
        parser.error("supply positive episode counts and unique, nonnegative seeds")
    try:
        from re import fullmatch

        entries = []
        controllers = args.controllers or (
            ["ppo", "pid"] if args.model else [] if args.policy else ["pid"]
        )
        for controller in dict.fromkeys(controllers):
            source = (
                args.model if controller == "ppo" else controller if controller in LEGACY else None
            )
            if controller == "ppo" and not source:
                raise ValueError("--model is required for controller ppo")
            entries.append((controller, controller, _checkpoint(source) if source else None))
        for policy in args.policy:
            label, sep, path = policy.partition("=")
            if not sep or not path or not fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", label):
                raise ValueError("--policy expects LABEL=CHECKPOINT with a simple filename label")
            entries.append((label, "ppo", _checkpoint(path)))
        output = args.output_dir or ROOT / f"rl_{task}" / datetime.now().strftime(
            "evaluation-%Y%m%d-%H%M%S-%f"
        )
        output.mkdir(parents=True, exist_ok=False)
        torch.set_num_threads(1)
        all_metrics, cases, checkpoints, per_policy = [], {}, {}, {}
        for index, (label, controller, path) in enumerate(entries):
            model = PPO.load(path, device="cpu") if path else None
            key = f"{index:02d}-{label}"
            checkpoints[key] = (
                dict(
                    path=str(path),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    timesteps=model.num_timesteps,
                )
                if path
                else None
            )
            directory = output / key
            directory.mkdir()
            _, factory = environment_factory(task, args, pid=controller == "pid", gui=args.gui)
            env = factory()
            try:
                for episode, seed in enumerate(seeds):
                    metric, records, case = evaluate_episode(
                        env, seed, controller=controller, model=model
                    )
                    if seed in cases and cases[seed] != case:
                        raise ValueError(f"paired cases differ for episode seed {seed}")
                    cases[seed] = case
                    all_metrics.append(dict(controller=label, checkpoint=key, **metric))
                    _csv(directory / f"episode_{episode:03}.csv", records)
                    if episode < args.plot_episodes:
                        plot_episode(
                            records,
                            case,
                            f"{label} | seed {seed}",
                            directory / f"episode_{episode:03}.png",
                        )
            finally:
                env.close()
            per_policy[key] = summarize([row for row in all_metrics if row["checkpoint"] == key])
        summary = {
            label: summarize([m for m in all_metrics if m["controller"] == label])
            for label, _, _ in entries
        }
        _csv(output / "episodes.csv", all_metrics)
        for name, value in (
            ("summary", summary),
            ("per_checkpoint", per_policy),
            ("cases", cases),
            ("config", dict(**_config(args), checkpoints=checkpoints)),
        ):
            _json(output / f"{name}.json", value)
        figure = Figure(figsize=(11, 4), layout="constrained")
        for axis, key, title in zip(
            figure.subplots(1, 3),
            ("success_rate", "mean_completion_fraction", "mean_capped_time_s"),
            ("Complete courses", "Mean completion fraction", "Time with failures capped (s)"),
            strict=True,
        ):
            axis.bar(list(summary), [row[key] for row in summary.values()])
            axis.set_title(title)
            axis.tick_params(axis="x", rotation=20)
        figure.savefig(output / "comparison.png", dpi=135)
        print(json.dumps(summary, indent=2), flush=True)
        print(f"Saved {output}", flush=True)
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
