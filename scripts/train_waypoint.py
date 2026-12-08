"""PPO waypoint training: scratch, transferred hover actor, or full waypoint resume."""

import argparse
import hashlib
import json
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path

import torch
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from aerorl.envs.waypoint_env import REWARD_VERSION, WaypointEnv
from aerorl.utils.waypoint_training import WaypointValidation, build_model

ROOT = Path(__file__).resolve().parents[1] / "results" / "rl_waypoint"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--total-timesteps", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--difficulty", choices=("easy", "medium", "hard"), default="easy")
    parser.add_argument("--min-distance", type=float)
    parser.add_argument("--max-distance", type=float)
    parser.add_argument("--vertical-range", type=float)
    parser.add_argument("--episode-seconds", type=float, default=12.0)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--validation-seed", type=int, default=10_000)
    parser.add_argument("--validation-episodes", type=int, default=8)
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--run-dir", type=Path)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument(
        "--init-hover", type=Path, help="Actor and log-std only; fresh critic/optimizer"
    )
    initialization.add_argument(
        "--resume", type=Path, help="Complete waypoint checkpoint, including optimizer"
    )
    args = parser.parse_args()
    steps = (
        args.total_timesteps
        if args.total_timesteps is not None
        else (2048 if args.smoke else 100_000)
    )
    if min(steps, args.n_envs, args.eval_freq, args.validation_episodes) <= 0:
        parser.error("step counts and environment/evaluation counts must be positive")
    directory = args.run_dir or ROOT / (
        datetime.now().strftime("%Y%m%d-%H%M%S") + f"-seed{args.seed}"
    )
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    n_envs = 1 if args.smoke else args.n_envs
    env_kwargs = dict(
        difficulty=args.difficulty,
        min_distance=args.min_distance,
        max_distance=args.max_distance,
        vertical_range=args.vertical_range,
        episode_seconds=args.episode_seconds,
    )

    def factory(index):
        def create():
            return Monitor(
                WaypointEnv(**env_kwargs),
                str(directory / f"episodes_{index}.csv"),
                info_keywords=("is_success", "termination_reason"),
            )

        return create

    env = DummyVecEnv([factory(i) for i in range(n_envs)])
    env.seed(args.seed)
    validation = WaypointEnv(**env_kwargs)
    config = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    config.update(
        task="waypoint",
        reward_version=REWARD_VERSION,
        timesteps_requested=steps,
        n_envs_actual=n_envs,
        observation_dim=19,
        action_dim=4,
        physics_hz=240,
        control_hz=60,
        device="cpu",
        initialization="waypoint_resume"
        if args.resume
        else "hover_actor_fresh_critic_optimizer"
        if args.init_hover
        else "scratch",
        versions={
            name: metadata.version(name)
            for name in ("gymnasium", "stable-baselines3", "torch", "gym-pybullet-drones")
        },
    )
    for name in ("init_hover", "resume"):
        path = getattr(args, name)
        if path:
            config[f"{name}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    start = time.monotonic()
    try:
        model = build_model(
            env, seed=args.seed, init_hover=args.init_hover, resume=args.resume, smoke=args.smoke
        )
        model.set_logger(configure(str(directory), ["stdout", "csv"]))
        model.save(directory / "starting_model")
        callback = WaypointValidation(
            validation,
            directory,
            frequency=1024 if args.smoke else args.eval_freq,
            episodes=2 if args.smoke else args.validation_episodes,
            seed=args.validation_seed,
        )
        before = model.num_timesteps
        try:
            model.learn(
                total_timesteps=steps,
                reset_num_timesteps=not bool(args.resume),
                callback=[
                    callback,
                    CheckpointCallback(
                        max(1, (1024 if args.smoke else 50_000) // n_envs),
                        str(directory / "checkpoints"),
                        name_prefix="waypoint",
                    ),
                ],
            )
        except KeyboardInterrupt:
            model.save(directory / "interrupted_model")
            raise
        model.save(directory / "final_model")
        result = dict(
            total_model_timesteps=model.num_timesteps,
            additional_timesteps=model.num_timesteps - before,
            wall_seconds=time.monotonic() - start,
            best_validation_score=list(callback.best_score),
        )
        (directory / "training_result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"Saved {directory}: {result}", flush=True)
    finally:
        env.close()
        validation.close()


if __name__ == "__main__":
    main()
