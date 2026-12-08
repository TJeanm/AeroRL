"""Paired held-out waypoint evaluation, fixed-target demos and PyBullet GUI."""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import torch
from matplotlib.figure import Figure
from stable_baselines3 import PPO

from aerorl.envs.waypoint_env import WaypointEnv
from aerorl.utils.waypoint_evaluation import plot_episode, rollout, summarize

ROOT = Path(__file__).resolve().parents[1] / "results"
HOVER = ROOT / "rl_hover/small_seed0/best_model.zip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--hover-model", type=Path, default=HOVER)
    parser.add_argument("--controllers", nargs="+", choices=("ppo", "hover", "pid", "constant"))
    parser.add_argument("--difficulty", choices=("easy", "medium", "hard"), default="easy")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=30_000)
    parser.add_argument("--target", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--targets-json", type=Path, help="Optional list of fixed three-vector targets"
    )
    parser.add_argument("--episode-seconds", type=float, default=12.0)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--plot-episodes", type=int, default=2)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    names = args.controllers or (["ppo", "hover", "pid"] if args.model else ["hover", "pid"])
    if "ppo" in names and not args.model:
        parser.error("--model is required for ppo")
    if args.episodes <= 0 or (args.target and args.targets_json):
        parser.error("episodes must be positive; select target or targets-json, not both")
    targets = json.loads(args.targets_json.read_text()) if args.targets_json else None
    if targets is not None and len(targets) != args.episodes:
        parser.error("targets-json must have one target per episode")
    output = args.output_dir or ROOT / "rl_waypoint" / (
        "evaluation-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    model_paths = {"ppo": args.model, "hover": args.hover_model}
    models = {
        name: PPO.load(model_paths[name], device="cpu") for name in names if name in model_paths
    }
    metrics, cases, summary = [], {}, {}
    for name in names:
        env = WaypointEnv(
            difficulty=args.difficulty,
            episode_seconds=args.episode_seconds,
            control_freq=240 if name == "pid" else 60,
            render_mode="human" if args.gui else None,
        )
        try:
            for index in range(args.episodes):
                seed = args.seed + index
                target = targets[index] if targets is not None else args.target
                metric, records, case = rollout(
                    env, models.get(name), seed=seed, controller=name, target=target
                )
                if str(seed) in cases:
                    assert cases[str(seed)] == case, "Comparison cases differ"
                cases[str(seed)] = case
                metric.update(
                    controller=name,
                    target_x=case["target"][0],
                    target_y=case["target"][1],
                    target_z=case["target"][2],
                )
                metrics.append(metric)
                directory = output / name
                directory.mkdir(exist_ok=True)
                with (directory / f"episode_{index:03}.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                    writer.writeheader()
                    writer.writerows(records)
                if index < args.plot_episodes:
                    plot_episode(
                        records, case, f"{name}; seed {seed}", directory / f"episode_{index:03}.png"
                    )
            summary[name] = summarize([m for m in metrics if m["controller"] == name])
            print(name, json.dumps(summary[name]), flush=True)
        finally:
            env.close()
    with (output / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    config = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    config["model_sha256"] = {
        name: hashlib.sha256(model_paths[name].read_bytes()).hexdigest() for name in models
    }
    config["pid_reference_step_m"] = 1.0
    for filename, value in (
        ("summary.json", summary),
        ("cases.json", cases),
        ("config.json", config),
    ):
        (output / filename).write_text(json.dumps(value, indent=2) + "\n")
    figure = Figure(figsize=(12, 4), layout="constrained")
    for axis, key, label in zip(
        figure.subplots(1, 3),
        ("success_rate", "mean_capped_time_s", "mean_final_distance_m"),
        ("Dwell success rate", "Time, failures capped at horizon (s)", "Final target distance (m)"),
        strict=True,
    ):
        axis.bar(list(summary), [s[key] for s in summary.values()])
        axis.set_title(label)
    figure.savefig(output / "comparison.png", dpi=140)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
