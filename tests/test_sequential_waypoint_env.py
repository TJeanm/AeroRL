import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from aerorl.envs.sequential_waypoint_env import SequentialWaypointEnv, sphere_entry


def test_sweep_finds_entry_when_both_samples_are_outside():
    assert sphere_entry(np.zeros(3), np.array([4.0, 0, 0]), np.array([2.0, 0, 0]), 1) == 0.25
    assert sphere_entry(np.zeros(3), np.zeros(3), np.array([2.0, 0, 0]), 1) is None


@pytest.mark.parametrize("layout", SequentialWaypointEnv.layouts)
def test_layouts_are_seeded_and_start_outside_first_waypoint(layout):
    env = SequentialWaypointEnv(layout=layout, count=4)
    try:
        observation, first = env.reset(seed=30)
        other, second = env.reset(seed=30)
        np.testing.assert_array_equal(observation, other)
        np.testing.assert_array_equal(first["waypoints"], second["waypoints"])
        assert len(first["waypoints"]) == 4
        assert np.linalg.norm(observation[:3]) > 0.2
        if layout == "random":
            assert not np.array_equal(first["waypoints"], env.reset(seed=31)[1]["waypoints"])
        assert np.all(np.linalg.norm(np.diff(first["waypoints"], axis=0), axis=1) > 0.4)
    finally:
        env.close()


def test_stop_requires_dwell_then_switches_without_reset():
    env = SequentialWaypointEnv(waypoints=[[0.6, 0, 1], [1.3, 0, 1]], randomization="none")
    try:
        env.reset()
        import pybullet as p

        client = env.sim.getPyBulletClient()
        drone = int(env.sim.getDroneIds()[0])
        p.resetBasePositionAndOrientation(drone, [0.6, 0, 1], [0, 0, 0, 1], physicsClientId=client)
        for k in range(30):
            obs, _, terminated, truncated, info = env.step(np.zeros(4))
            assert not (terminated or truncated)
            assert info["completed"] == int(k == 29)
        assert env.sim.step_counter == 120
        np.testing.assert_allclose(obs[:3], [-0.7, 0, 0], atol=1e-7)
        assert env.step(np.zeros(4))[-1]["progress_m"] == pytest.approx(0, abs=1e-10)
    finally:
        env.close()


def test_fly_sweep_switches_two_targets_in_order_without_reward_jump(monkeypatch):
    env = SequentialWaypointEnv(
        waypoints=[[0.8, 0, 1], [1.7, 0, 1]], mode="fly", randomization="none"
    )
    try:
        env.reset()
        raw = env.state[None, :].copy()
        raw[0, :3] = [2, 0, 1]
        monkeypatch.setattr(env, "_step_motors", lambda rpm: raw)
        _, reward, terminated, truncated, info = env.step(np.zeros(4))
        assert terminated and not truncated and info["is_success"]
        assert info["completed"] == 2 and info["completion_fraction"] == 1
        assert 0 < info["event_times_s"][0] < info["event_times_s"][1] < env.dt
        # Progress .6 m to the first sphere, then .9 m to the second.
        assert info["progress_m"] == pytest.approx(1.5)
        assert reward == pytest.approx(7 - 0.1 * env.dt)
        with pytest.raises(RuntimeError, match="reset"):
            env.step(np.zeros(4))
    finally:
        env.close()


def test_sequence_api_and_timeout():
    env = SequentialWaypointEnv(episode_seconds=0.1)
    try:
        check_env(env)
        env.reset(seed=10)
        for _ in range(6):
            obs, reward, terminated, truncated, info = env.step(np.zeros(4))
        assert truncated and not terminated and info["completed"] == 0
        assert env.observation_space.contains(obs) and np.isfinite(reward)
    finally:
        env.close()


@pytest.mark.parametrize("invalid", ([[0.6, 0, 1], [0.7, 0, 1]], [[0.6, 0, 0]], [[0.6, 0, np.nan]]))
def test_sequence_rejects_bad_waypoints(invalid):
    with pytest.raises(ValueError):
        SequentialWaypointEnv(waypoints=invalid)
