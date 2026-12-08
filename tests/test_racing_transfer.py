import numpy as np
import pytest
import torch

from aerorl.envs.hover_env import HoverEnv
from aerorl.envs.racing_env import RacingEnv
from aerorl.utils.course_evaluation import model_input
from aerorl.utils.course_training import FIRST_ACTOR_LAYER, copy_actor, course_model
from aerorl.utils.waypoint_training import fresh_ppo


def test_transfer_expands_only_actor_and_preserves_equivalent_outputs(tmp_path):
    hover, race = HoverEnv(), RacingEnv()
    try:
        original = fresh_ppo(hover, seed=2, smoke=True)
        racing = course_model(race, race.task_contract, seed=7, smoke=True)
        critic = racing.policy.value_net.weight.detach().clone()
        copy_actor(original, racing)
        torch.testing.assert_close(racing.policy.value_net.weight, critic)
        assert not racing.policy.optimizer.state
        assert not racing.policy.state_dict()[FIRST_ACTOR_LAYER][:, 19:].count_nonzero()
        torch.testing.assert_close(racing.policy.log_std, original.policy.log_std)
        base = hover.reset(seed=5)[0]
        observation = np.r_[base, np.zeros(9)].astype(np.float32)
        old_action, _ = original.predict(base, deterministic=True)
        new_action, _ = racing.predict(observation, deterministic=True)
        np.testing.assert_allclose(old_action, new_action, atol=1e-7, rtol=0)
        np.testing.assert_array_equal(model_input(race, original, observation), base)
        racing.save(tmp_path / "racing")
        loaded = course_model(
            race, race.task_contract, seed=7, smoke=True, resume=tmp_path / "racing.zip"
        )
        assert loaded.course_contract == race.task_contract
        with pytest.raises(ValueError, match="incompatible"):
            copy_actor(loaded, original)
        loaded.course_contract = "unknown"
        with pytest.raises(ValueError, match="contract"):
            copy_actor(loaded, racing)
    finally:
        hover.close()
        race.close()
