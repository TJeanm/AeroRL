"""Seeded waypoint rollouts and physical metrics; PID is an explicit baseline only."""

import numpy as np
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel
from matplotlib.figure import Figure

from aerorl.control.actuation import cf2x_wrench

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
    "wx_world",
    "wy_world",
    "wz_world",
    "rpm0",
    "rpm1",
    "rpm2",
    "rpm3",
)


def rollout(env, model, *, seed, controller="ppo", target=None, record=True):
    observation, initial = env.reset(
        seed=seed, options={"target": target} if target is not None else None
    )
    pid = DSLPIDControl(DroneModel.CF2X, g=env.sim.G) if controller == "pid" else None
    records, distances, speeds, tilts, angular = [], [], [], [], []
    reward_sum, limited, motor_bound = 0.0, 0, 0
    first_entry = None
    while True:
        if pid is not None:
            # Upstream's existing 1 m reference-step cap prevents a large raw
            # target jump from commanding an extreme attitude. Baseline only.
            pid_target = env.sim._calculateNextStep(env.state[:3], env.target, step_size=1)
            rpm, *_ = pid.computeControlFromState(env.dt, env.state, target_pos=pid_target)
            wrench = cf2x_wrench(rpm, env.rotor_positions, env.sim.KF, env.sim.KM)
            observation, reward, terminated, truncated, info = env.step_wrench(wrench)
        else:
            action = (
                np.zeros(4)
                if controller == "constant"
                else model.predict(observation, deterministic=True)[0]
            )
            observation, reward, terminated, truncated, info = env.step(action)
        reward_sum += reward
        distance = info["position_error_m"]
        speed = float(np.linalg.norm(info["state"][10:13]))
        distances.append(distance)
        speeds.append(speed)
        tilts.append(info["tilt_rad"])
        angular.append(float(np.linalg.norm(info["omega_body"])))
        limited += info["allocation_limited"]
        motor_bound += bool(info["saturated_motors"].any())
        if distance < 0.2 and first_entry is None:
            first_entry = env.steps * env.dt
        if record:
            row = dict(zip(STATE_COLUMNS, info["state"], strict=True))
            row.update(
                time_s=env.steps * env.dt,
                distance_m=distance,
                speed_m_s=speed,
                tilt_rad=info["tilt_rad"],
                progress_m=info["progress_m"],
                dwell_s=info["dwell_s"],
                reward=reward,
                allocation_limited=info["allocation_limited"],
                torque_scale=info["torque_scale"],
                success=info["is_success"],
            )
            for name, values in (
                ("target", env.target),
                ("omega_body", info["omega_body"]),
                ("requested_wrench", info["requested_wrench"]),
                ("achieved_wrench", info["achieved_wrench"]),
                ("wrench_error", info["wrench_error"]),
                ("motor_at_limit", info["saturated_motors"]),
            ):
                row.update({f"{name}_{i}": value for i, value in enumerate(values)})
            records.append(row)
        if terminated or truncated:
            break
    success = info["is_success"]
    metric = {
        "seed": seed,
        "success": success,
        "duration_s": env.steps * env.dt,
        "initial_distance_m": initial["initial_distance_m"],
        "final_distance_m": distances[-1],
        "minimum_distance_m": min(initial["initial_distance_m"], min(distances)),
        "position_rmse_m": float(np.sqrt(np.mean(np.square(distances)))),
        "time_first_enter_s": first_entry,
        "time_to_stabilize_s": info["first_stabilized_s"] if success else None,
        "capped_time_s": info["first_stabilized_s"] if success else env.max_steps * env.dt,
        "speed_rms_m_s": float(np.sqrt(np.mean(np.square(speeds)))),
        "final_speed_m_s": speeds[-1],
        "max_tilt_deg": float(np.rad2deg(max(tilts))),
        "angular_speed_rms_rad_s": float(np.sqrt(np.mean(np.square(angular)))),
        "limited_fraction": float(limited / env.steps),
        "motor_bound_fraction": motor_bound / env.steps,
        "reward": reward_sum,
        "termination_reason": info["termination_reason"],
        "control_hz": env.control_freq,
    }
    case = {
        "target": env.target.tolist(),
        "initial_state": {key: value.tolist() for key, value in initial["initial_state"].items()},
    }
    return metric, records, case


def summarize(metrics):
    successful = [m["time_to_stabilize_s"] for m in metrics if m["success"]]
    return {
        "episodes": len(metrics),
        "success_rate": float(np.mean([m["success"] for m in metrics])),
        "mean_time_to_stabilize_s": float(np.mean(successful)) if successful else None,
        **{
            f"mean_{key}": float(np.mean([m[key] for m in metrics]))
            for key in (
                "duration_s",
                "initial_distance_m",
                "final_distance_m",
                "minimum_distance_m",
                "capped_time_s",
                "position_rmse_m",
                "speed_rms_m_s",
                "max_tilt_deg",
                "angular_speed_rms_rad_s",
                "limited_fraction",
                "motor_bound_fraction",
                "reward",
            )
        },
    }


def plot_episode(records, case, title, path):
    figure = Figure(figsize=(13, 10), layout="constrained")
    trajectory = figure.add_subplot(3, 2, 1, projection="3d")
    target = np.array(case["target"])
    trajectory.plot(*[np.array([r[k] for r in records]) for k in ("x", "y", "z")], label="flight")
    trajectory.scatter(*target, color="red", marker="*", s=100, label="target")
    trajectory.scatter(*case["initial_state"]["position"], color="black", s=25, label="start")
    trajectory.set(xlabel="World x (m)", ylabel="World y (m)", zlabel="z (m)", title="3D maneuver")
    trajectory.legend()
    time = [r["time_s"] for r in records]
    panels = [
        (("distance_m",), "Distance to target (m)"),
        (("speed_m_s",), "Speed (m/s)"),
        (("roll", "pitch", "yaw"), "Attitude (rad)"),
        (("rpm0", "rpm1", "rpm2", "rpm3"), "Motor RPM"),
        (("dwell_s", "allocation_limited"), "Stable dwell (s) / allocation limiting"),
    ]
    for index, (keys, title_text) in enumerate(panels, start=2):
        axis = figure.add_subplot(3, 2, index)
        for key in keys:
            axis.plot(time, [r[key] for r in records], label=key)
        if index == 2:
            axis.axhline(0.2, color="gray", linestyle="--", label="success radius")
        if index == 3:
            axis.axhline(0.25, color="gray", linestyle="--", label="settle speed")
        axis.set(title=title_text, xlabel="Time (s)")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.suptitle(title)
    figure.savefig(path, dpi=140)
