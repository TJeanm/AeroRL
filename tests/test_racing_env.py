import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from aerorl.envs.disturbance import ForcePulse
from aerorl.envs.racing_env import RacingEnv
from aerorl.racing.gates import Gate
from aerorl.racing.tracks import Track, preset_track


@pytest.fixture
def race():
    env = RacingEnv(track=preset_track("straight", collision=False), randomization="none")
    try:
        yield env
    finally:
        env.close()


def test_racing_contract_and_four_simulator_ticks(race):
    check_env(race)
    obs, _ = race.reset(seed=2)
    assert obs.shape == (28,) and race.action_space.shape == (4,)
    np.testing.assert_allclose(obs[19:22], race.active_gate.normal)
    np.testing.assert_allclose(obs[22:25], race.state[:3] - race.track.gates[1].center)
    np.testing.assert_allclose(obs[26:], [1, 0.9])
    obs, reward, terminated, truncated, info = race.step(np.zeros(4))
    assert race.sim.step_counter == 4
    np.testing.assert_allclose(info["achieved_wrench"], [race.weight, 0, 0, 0], atol=1e-13)
    assert race.observation_space.contains(obs) and np.isfinite(reward)
    assert not terminated and not truncated and info["completed"] == 0


def test_actual_fast_forward_passage_credits_gate_in_physics_tick():
    env = RacingEnv(track=preset_track("single"), randomization="none")
    try:
        env.reset(options={"position": [1.1, 0, 1.2], "velocity": [12, 0, 0]})
        _, _, terminated, _, info = env.step(np.zeros(4))
        assert terminated and info["is_success"]
        assert 0 < info["completion_time_s"] < env.dt
        assert info["clearances_m"][0] == pytest.approx(0.45)
    finally:
        env.close()


def test_real_frame_contact_terminates_without_credit():
    env = RacingEnv(track=preset_track("single"), randomization="none")
    try:
        env.reset(options={"position": [1.05, 0.53, 1.2], "velocity": [8, 0, 0]})
        for _ in range(8):
            _, reward, terminated, _, info = env.step(np.zeros(4))
            if terminated:
                break
        assert terminated and not info["is_success"] and info["completed"] == 0
        assert info["frame_collisions"] == 1
        assert info["termination_reason"] == "gate_frame_collision"
        assert reward < 0
    finally:
        env.close()


def synthetic_transition(env, monkeypatch, points, *, collision=False):
    points = [np.asarray(point, dtype=float) for point in points]

    def step(rpm):
        env._segments = [
            (a, b, env.steps * env.dt + i / 240)
            for i, (a, b) in enumerate(zip(points[:-1], points[1:], strict=True))
        ]
        env._frame_contact, env._ground_contact = collision, False
        state = env.state[None, :].copy()
        state[0, :3] = points[-1]
        return state

    monkeypatch.setattr(env, "_step_motors", step)
    return env.step(np.zeros(4))


def test_same_interval_clear_crossing_and_collision_prioritizes_collision(race, monkeypatch):
    race.reset(seed=2)
    _, _, terminated, _, info = synthetic_transition(
        race, monkeypatch, [[0, 0, 1.2], [1.3, 0, 1.2]], collision=True
    )
    assert terminated and info["completed"] == 0
    assert info["progress_m"] == 0 and info["termination_reason"] == "gate_frame_collision"


def test_repeated_gate_and_wrong_order_cannot_earn_credit(race, monkeypatch):
    race.reset(seed=2)
    _, _, _, _, info = synthetic_transition(
        race,
        monkeypatch,
        [[0, 0, 1.2], [3, 0, 1.2], [0, 0, 1.2], [1.5, 0, 1.2], [0, 0, 1.2], [1.5, 0, 1.2]],
    )
    # The first long swept segment passes both gates in order. Returning and
    # crossing the first gate again cannot earn additional credit.
    assert info["completed"] == 2
    assert info["out_of_order_crossings"] == 2


def test_outside_then_reverse_then_correct_crossing_with_no_target_jump(race, monkeypatch):
    race.reset(seed=2)
    _, _, _, _, info = synthetic_transition(
        race, monkeypatch, [[0, 0, 1.2], [0, 1, 1.2], [1.3, 1, 1.2], [2.5, 0, 1.2]]
    )
    assert info["invalid_crossings"] == 1 and info["out_of_order_crossings"] == 1
    assert info["completed"] == 0
    _, _, _, _, info = synthetic_transition(race, monkeypatch, [[2.5, 0, 1.2], [0, 0, 1.2]])
    assert info["reverse_crossings"] == 1
    obs, _, _, _, info = synthetic_transition(race, monkeypatch, [[0, 0, 1.2], [1.3, 0, 1.2]])
    assert info["completed"] == 1
    assert info["progress_m"] == pytest.approx(1.3)
    np.testing.assert_allclose(obs[:3], [-1.1, 0, 0])


def test_oscillation_without_passage_has_negative_reward(race, monkeypatch):
    race.reset(seed=2)
    _, reward, _, _, info = synthetic_transition(
        race, monkeypatch, [[0, 0, 1.2], [0.6, 0, 1.2], [0, 0, 1.2], [0.6, 0, 1.2], [0, 0, 1.2]]
    )
    assert info["progress_m"] == pytest.approx(0)
    assert reward < 0 and info["completed"] == 0


def test_laps_count_ordered_gate_events_only(monkeypatch):
    env = RacingEnv(track=preset_track("circuit", collision=False), laps=2, randomization="none")
    try:
        env.reset()
        position = env.state[:3].copy()
        for index in range(env.total_gates):
            gate = env.active_gate
            center = np.asarray(gate.center)
            # Inject a short approach segment on the correct side of the active gate.
            approach, departure = center - 0.12 * gate.normal, center + 0.12 * gate.normal
            _, _, terminated, _, info = synthetic_transition(
                env, monkeypatch, [position, approach, departure]
            )
            assert info["completed"] == index + 1
            assert info["laps_completed"] == (index + 1) // len(env.track.gates)
            position = departure
        assert terminated and info["is_success"] and len(info["lap_times_s"]) == 2
        assert all(duration > 0 for duration in info["lap_times_s"])
        assert sum(info["lap_times_s"]) == pytest.approx(info["completion_time_s"])
    finally:
        env.close()


def test_ground_failure_timeout_and_exact_force_substeps():
    pulse = ForcePulse(0, 1 / 60, (0.027, 0, 0))
    env = RacingEnv(randomization="none", episode_seconds=1 / 60, disturbance=pulse)
    try:
        env.reset(seed=33)
        _, _, terminated, truncated, info = env.step(np.zeros(4))
        assert truncated and not terminated
        assert info["state"][10] == pytest.approx(1 / 60, rel=0.01)
        assert env.sim.step_counter == 4
        assert info["termination_reason"] == "time_limit"
        env.reset(seed=33, options={"position": [0, 0, 0.15], "velocity": [0, 0, -12]})
        _, _, terminated, _, info = env.step(np.zeros(4))
        assert terminated and info["termination_reason"] == "ground_contact"
        assert info["ground_collisions"] == 1
    finally:
        env.close()


def test_race_rejects_bad_clearance_and_lap_count():
    track = Track("open", (Gate("g", (1, 0, 1.2)),))
    with pytest.raises(ValueError, match="closed"):
        RacingEnv(track=track, laps=2)
    with pytest.raises(ValueError, match="aperture"):
        RacingEnv(track=track, clearance=1)
