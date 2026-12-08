"""Real headless waypoint task, target reproducibility, progress and stable dwell."""

import numpy as np
import pybullet as p
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from aerorl.envs.waypoint_env import WaypointEnv
from aerorl.utils.waypoint_training import build_model


@pytest.fixture
def env():
    simulation = WaypointEnv()
    try:
        yield simulation
    finally:
        simulation.close()


def test_api_and_observation_action_compatibility(env):
    check_env(env)
    obs, info = env.reset(seed=3)
    assert env.observation_space.contains(obs)
    assert obs.shape == (19,) and env.action_space.shape == (4,)
    np.testing.assert_allclose(obs[:3], info["state"][:3] - info["target"], atol=1e-7)
    _, reward, _, _, info = env.step(np.zeros(4))
    assert np.isfinite(reward)
    assert env.sim.step_counter == 4
    np.testing.assert_allclose(info["requested_wrench"], [env.weight, 0, 0, 0])
    np.testing.assert_allclose(info["achieved_wrench"], info["requested_wrench"], atol=1e-14)


@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard"])
def test_targets_reproducible_nontrivial_and_inside_region(difficulty):
    env = WaypointEnv(difficulty=difficulty)
    try:
        first, first_info = env.reset(seed=5)
        second, second_info = env.reset(seed=5)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first_info["target"], second_info["target"])
        targets = []
        for seed in range(40):
            _, info = env.reset(seed=seed)
            distance = np.linalg.norm(info["target"] - info["state"][:3])
            assert env.min_distance <= distance <= env.max_distance
            assert 0.3 <= info["target"][2] <= 2.4
            targets.append(info["target"])
        assert np.std(np.array(targets)[:, 2]) > 0.05
        assert np.ptp(np.array(targets)[:, 0]) > 0.4
    finally:
        env.close()


def test_fixed_target_and_resets_stay_near_start(env):
    _, info = env.reset(seed=4, options={"target": [1.5, 0.8, 1.3]})
    np.testing.assert_array_equal(env.target, [1.5, 0.8, 1.3])
    assert np.linalg.norm(info["state"][:3] - [0, 0, 1]) < 0.1
    _, next_info = env.reset(seed=7)
    assert np.linalg.norm(next_info["state"][:3] - [0, 0, 1]) < 0.1


def test_progress_matches_change_in_actual_distance(env):
    _, initial = env.reset(
        seed=2,
        options={
            "velocity": [0.2, 0, 0],
            "rpy": [0, 0, 0],
            "omega_body": [0, 0, 0],
            "target": [1, 0, 1],
        },
    )
    _, reward, terminated, _, info = env.step(np.zeros(4))
    assert not terminated
    expected = initial["initial_distance_m"] - info["position_error_m"]
    assert info["progress_m"] == pytest.approx(expected)
    assert expected > 0
    reconstructed = 2 * expected + env.dt * (
        info["hold_reward"] - sum(info["reward_costs"].values())
    )
    assert reward == pytest.approx(reconstructed)


def test_hovering_at_start_has_no_progress_reward():
    env = WaypointEnv(randomization="none")
    try:
        env.reset(seed=0, options={"target": [0.6, 0, 1]})
        for _ in range(20):
            _, reward, terminated, _, info = env.step(np.zeros(4))
            assert reward < 0 and not terminated
            assert info["progress_m"] == pytest.approx(0, abs=1e-12)
            assert info["dwell_s"] == 0
    finally:
        env.close()


def test_success_requires_full_continuous_dwell():
    env = WaypointEnv(randomization="none")
    try:
        env.reset(seed=0, options={"target": [0, 0, 1]})
        for step in range(30):
            _, _, terminated, truncated, info = env.step(np.zeros(4))
            assert not terminated
            assert not truncated
        assert info["is_success"] and info["termination_reason"] is None
        assert info["first_stabilized_s"] == pytest.approx(0.5)
        assert info["dwell_s"] == pytest.approx(0.5)
    finally:
        env.close()


def test_fast_target_crossing_and_dwell_interruption_do_not_count():
    env = WaypointEnv(randomization="none")
    try:
        env.reset(seed=0, options={"target": [0, 0, 1]})
        for _ in range(20):
            env.step(np.zeros(4))
        p.resetBaseVelocity(
            int(env.sim.getDroneIds()[0]),
            [1, 0, 0],
            [0, 0, 0],
            physicsClientId=env.sim.getPyBulletClient(),
        )
        _, _, terminated, _, info = env.step(np.zeros(4))
        assert not terminated and not info["is_success"]
        assert info["position_error_m"] < 0.2 and info["dwell_s"] == 0
    finally:
        env.close()


def test_reaching_early_then_leaving_is_not_episode_success():
    env = WaypointEnv(randomization="none", episode_seconds=1)
    try:
        env.reset(options={"target": [0, 0, 1]})
        for _ in range(30):
            env.step(np.zeros(4))
        p.resetBaseVelocity(
            int(env.sim.getDroneIds()[0]),
            [1, 0, 0],
            [0, 0, 0],
            physicsClientId=env.sim.getPyBulletClient(),
        )
        for _ in range(30):
            _, _, terminated, truncated, info = env.step(np.zeros(4))
        assert truncated and not terminated and not info["is_success"]
        assert info["first_stabilized_s"] == pytest.approx(0.5)
        assert info["dwell_s"] == 0
    finally:
        env.close()


def test_progress_over_closed_position_loop_is_zero():
    env = WaypointEnv(randomization="none")
    try:
        env.reset(options={"target": [0.6, 0, 1]})
        progress, total_reward = 0.0, 0.0
        for x in [0.2, 0.0, 0.2, 0.0]:
            p.resetBasePositionAndOrientation(
                int(env.sim.getDroneIds()[0]),
                [x, 0, 1],
                [0, 0, 0, 1],
                physicsClientId=env.sim.getPyBulletClient(),
            )
            _, reward, _, _, info = env.step(np.zeros(4))
            progress += info["progress_m"]
            total_reward += reward
        assert progress == pytest.approx(0, abs=1e-12)
        assert total_reward < 0
    finally:
        env.close()


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"position": [0, 0, 0.1]}, "unsafe_altitude"),
        ({"position": [0, 0, 2.9]}, "unsafe_altitude"),
        ({"position": [4.1, 0, 1]}, "workspace_limit"),
        ({"rpy": [1.5, 0, 0]}, "attitude_limit"),
    ],
)
def test_safety_termination(env, options, reason):
    env.reset(seed=0, options={**options, "target": [0, 0, 1]})
    obs, reward, terminated, truncated, info = env.step(np.zeros(4))
    assert terminated and not truncated and not info["is_success"]
    assert info["termination_reason"] == reason
    assert np.isfinite(obs).all() and np.isfinite(reward)


def test_time_limit_and_saturation():
    env = WaypointEnv(randomization="none", episode_seconds=0.05)
    try:
        env.reset(seed=0, options={"target": [0.6, 0, 1]})
        _, _, _, _, info = env.step_wrench([env.allocator.max_thrust * 2, 0.01, 0, 0])
        assert info["allocation_limited"]
        assert info["reward_costs"]["allocation"] == 0.1
        assert info["wrench_error"][0] < 0
        env.step(np.zeros(4))
        _, _, terminated, truncated, info = env.step(np.zeros(4))
        assert truncated and not terminated and not info["is_success"]
    finally:
        env.close()


def test_nonfinite_and_ground_contact_failures(env, monkeypatch):
    env.reset(seed=2)
    original = env.sim.step

    def invalid(action):
        obs, *rest = original(action)
        obs[:] = np.nan
        return obs, *rest

    monkeypatch.setattr(env.sim, "step", invalid)
    obs, reward, terminated, _, info = env.step(np.zeros(4))
    assert terminated and info["termination_reason"] == "non_finite_state"
    assert np.isfinite(obs).all() and np.isfinite(reward)
    monkeypatch.setattr(env.sim, "step", original)
    env.reset(seed=2)
    monkeypatch.setattr(p, "getContactPoints", lambda *args, **kwargs: (("contact",),))
    assert env.step(np.zeros(4))[-1]["termination_reason"] == "ground_contact"


def test_invalid_region_action_and_target_are_rejected(env):
    with pytest.raises(ValueError):
        WaypointEnv(min_distance=0.1)
    with pytest.raises(ValueError):
        env.reset(options={"target": [0, 0, 5]})
    env.reset(seed=1)
    for invalid in ([2, 0, 0, 0], [0, 0, np.nan, 0], [0, 0]):
        with pytest.raises(ValueError):
            env.step(invalid)


def test_short_headless_rollout(env):
    obs, _ = env.reset(seed=11)
    random = np.random.default_rng(12)
    for _ in range(120):
        obs, reward, terminated, truncated, info = env.step(random.uniform(-0.1, 0.1, 4))
        assert env.observation_space.contains(obs) and np.isfinite(reward)
        if terminated or truncated:
            break


def test_actor_transfer_resets_critic_optimizer_and_counter(env, tmp_path):
    source = PPO(
        "MlpPolicy",
        env,
        seed=4,
        n_steps=16,
        batch_size=16,
        n_epochs=1,
        policy_kwargs={"net_arch": dict(pi=[64, 64], vf=[64, 64])},
        device="cpu",
    )
    source.learn(32)
    source.save(tmp_path / "source")
    transferred = build_model(env, seed=9, init_hover=tmp_path / "source.zip", smoke=True)
    source_state = source.policy.state_dict()
    for key, value in transferred.policy.state_dict().items():
        if key == "log_std" or key.startswith(("mlp_extractor.policy_net.", "action_net.")):
            np.testing.assert_array_equal(
                value.detach().numpy(), source_state[key].detach().numpy()
            )
    assert transferred.num_timesteps == 0
    assert not transferred.policy.optimizer.state
    assert not np.array_equal(
        transferred.policy.value_net.weight.detach().numpy(),
        source.policy.value_net.weight.detach().numpy(),
    )
    with pytest.raises(ValueError, match="waypoint checkpoint"):
        build_model(env, resume=tmp_path / "source.zip")
    transferred.learn(32)
    transferred.save(tmp_path / "waypoint")
    resumed = build_model(env, resume=tmp_path / "waypoint.zip")
    assert resumed.waypoint_reward_version == 2
    assert resumed.num_timesteps == transferred.num_timesteps
    assert resumed.policy.optimizer.state
