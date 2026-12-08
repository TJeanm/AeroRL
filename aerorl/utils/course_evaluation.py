"""Paired course rollouts and plotting for sequential navigation and racing."""

from dataclasses import asdict

import numpy as np
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel
from matplotlib.figure import Figure

from aerorl.control.actuation import cf2x_wrench
from aerorl.envs.racing_env import RacingEnv

STATE_COLUMNS = (
    "x",
    "y",
    "z",
    "qx",
    "qy",
    "qz",
    "qw",
    "roll",
    "pitch",
    "yaw",
    "vx",
    "vy",
    "vz",
    "wx",
    "wy",
    "wz",
    "rpm0",
    "rpm1",
    "rpm2",
    "rpm3",
)


def model_input(env, model, observation):
    """Zero-shot 19-entry policies receive only their original observation prefix."""
    shape = model.observation_space.shape
    if shape == (19,) and env.observation_space.shape in ((19,), (28,)):
        return observation[:19]
    if (
        shape == (28,)
        and env.observation_space.shape == shape
        and getattr(model, "course_contract", None) == "racing-v1/28"
    ):
        return observation
    raise ValueError("checkpoint observation contract is incompatible with the selected task")


def evaluate_episode(env, seed, *, controller="ppo", model=None, record=True):
    observation, initial = env.reset(seed=seed)
    if model is not None:
        if model.action_space != env.action_space:
            raise ValueError("checkpoint action space differs from AeroRL thrust/torque actions")
        model_input(env, model, observation)
    pid = DSLPIDControl(DroneModel.CF2X, g=env.sim.G) if controller == "pid" else None
    racing = isinstance(env, RacingEnv)
    records, speeds, tilts = [], [], []
    reward_sum, limited, motor_bound = 0.0, 0, 0
    while True:
        if pid is not None:
            reference = env.target + 0.4 * env.active_gate.normal if racing else env.target
            reference = env.sim._calculateNextStep(env.state[:3], reference, step_size=1)
            rpm, *_ = pid.computeControlFromState(env.dt, env.state, target_pos=reference)
            wrench = cf2x_wrench(rpm, env.rotor_positions, env.sim.KF, env.sim.KM)
            observation, reward, terminated, truncated, info = env.step_wrench(wrench)
        else:
            action = (
                np.zeros(4)
                if controller == "constant"
                else model.predict(model_input(env, model, observation), deterministic=True)[0]
            )
            observation, reward, terminated, truncated, info = env.step(action)
        reward_sum += reward
        speed = float(np.linalg.norm(info["state"][10:13]))
        speeds.append(speed)
        tilts.append(info["tilt_rad"])
        limited += info["allocation_limited"]
        motor_bound += bool(info["saturated_motors"].any())
        if record:
            row = dict(zip(STATE_COLUMNS, info["state"], strict=True))
            row.update(
                time_s=env.sim.step_counter / 240,
                speed_m_s=speed,
                tilt_rad=info["tilt_rad"],
                completed=info.get("completed", 0),
                active_index=info.get("gate_index", info.get("waypoint_index", 0)),
                laps_completed=info.get("laps_completed", 0),
                reward=reward,
                target_x=env.target[0],
                target_y=env.target[1],
                target_z=env.target[2],
                allocation_limited=info["allocation_limited"],
                motor_at_limit=bool(info["saturated_motors"].any()),
                distance_m=info["position_error_m"],
                torque_scale=info["torque_scale"],
            )
            for key in ("omega_body", "requested_wrench", "achieved_wrench", "wrench_error"):
                row.update({f"{key}_{i}": value for i, value in enumerate(info[key])})
            records.append(row)
        if terminated or truncated:
            break
    success = bool(info["is_success"])
    duration = env.sim.step_counter / 240
    total = info.get("total", 1)
    completed = info.get("completed", int(success))
    completion_time = info.get("completion_time_s", duration if success else None)
    metric = dict(
        seed=seed,
        success=success,
        completed=completed,
        total=total,
        completion_fraction=completed / total,
        completion_time_s=completion_time,
        duration_s=duration,
        capped_time_s=completion_time if success else env.max_steps * env.dt,
        mean_speed_m_s=float(np.mean(speeds)),
        max_speed_m_s=max(speeds),
        max_tilt_deg=float(np.rad2deg(max(tilts))),
        rms_tilt_deg=float(np.rad2deg(np.sqrt(np.mean(np.square(tilts))))),
        limited_fraction=limited / env.steps,
        motor_bound_fraction=motor_bound / env.steps,
        reward=reward_sum,
        reason=info["termination_reason"],
        control_hz=env.control_freq,
        event_times_s=info.get("event_times_s", ()),
        leg_times_s=info.get("leg_times_s", ()),
        clearances_m=info.get("clearances_m", ()),
        event_gate_ids=info.get("event_gate_ids", ()),
        lap_times_s=info.get("lap_times_s", ()),
        laps_completed=info.get("laps_completed", 0),
        invalid_crossings=info.get("invalid_crossings", 0),
        reverse_crossings=info.get("reverse_crossings", 0),
        out_of_order_crossings=info.get("out_of_order_crossings", 0),
        frame_collisions=info.get("frame_collisions", 0),
        ground_collisions=info.get(
            "ground_collisions", int(info["termination_reason"] == "ground_contact")
        ),
    )
    case = dict(initial_state={k: v.tolist() for k, v in initial["initial_state"].items()})
    if racing:
        case["track"] = asdict(env.track)
    elif "waypoints" in initial:
        case["waypoints"] = initial["waypoints"].tolist()
    else:
        case["target"] = env.target.tolist()
    return metric, records, case


def summarize(metrics):
    completed_times = [row["completion_time_s"] for row in metrics if row["success"]]
    lap_times = [t for row in metrics for t in row["lap_times_s"]]
    clearances = [x for row in metrics for x in row["clearances_m"]]
    return dict(
        episodes=len(metrics),
        success_rate=float(np.mean([m["success"] for m in metrics])),
        mean_completion_time_s=float(np.mean(completed_times)) if completed_times else None,
        mean_completed_lap_time_s=float(np.mean(lap_times)) if lap_times else None,
        minimum_credited_clearance_m=min(clearances) if clearances else None,
        **{
            f"mean_{key}": float(np.mean([m[key] for m in metrics]))
            for key in (
                "completion_fraction",
                "capped_time_s",
                "mean_speed_m_s",
                "max_speed_m_s",
                "max_tilt_deg",
                "rms_tilt_deg",
                "limited_fraction",
                "motor_bound_fraction",
                "reward",
            )
        },
        **{
            key: sum(m[key] for m in metrics)
            for key in (
                "invalid_crossings",
                "reverse_crossings",
                "out_of_order_crossings",
                "frame_collisions",
                "ground_collisions",
                "laps_completed",
            )
        },
    )


def plot_episode(records, case, title, path):
    figure = Figure(figsize=(11, 8), layout="constrained")
    trajectory = figure.add_subplot(2, 2, 1, projection="3d")
    trajectory.plot(*[[r[key] for r in records] for key in ("x", "y", "z")], label="drone")
    gates = case.get("track", {}).get("gates")
    points = [g["center"] for g in gates] if gates else case.get("waypoints")
    if points is None:
        points = [case["target"]]
    trajectory.plot(*np.asarray(points).T, "o--", label="ordered targets")
    trajectory.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
    trajectory.legend()
    time = [r["time_s"] for r in records]
    for index, keys, label in (
        (2, ("speed_m_s", "distance_m"), "Speed (m/s) and target error (m)"),
        (3, ("roll", "pitch", "yaw"), "Attitude (rad)"),
        (4, ("completed",), "Completed targets"),
    ):
        axis = figure.add_subplot(2, 2, index)
        for key in keys:
            axis.plot(
                time,
                [r[key] for r in records],
                label=key,
                drawstyle="steps-post" if key == "completed" else "default",
            )
        axis.set(xlabel="Time (s)", title=label)
        axis.legend()
        axis.grid(alpha=0.2)
    figure.suptitle(title)
    figure.savefig(path, dpi=135)
