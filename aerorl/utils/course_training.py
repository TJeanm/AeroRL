"""Validated actor transfer and checkpoint selection over ordered courses."""

import csv

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import FlattenExtractor
from stable_baselines3.common.utils import set_random_seed

from aerorl.utils.course_evaluation import evaluate_episode, summarize
from aerorl.utils.waypoint_training import fresh_ppo

ACTOR_PREFIXES = ("mlp_extractor.policy_net.", "action_net.")
FIRST_ACTOR_LAYER = "mlp_extractor.policy_net.0.weight"


def copy_actor(source, model):
    """Transfer the known AeroRL observation prefix, padding racing features with zero."""
    src_obs, dst_obs = source.observation_space, model.observation_space
    from numpy import array_equal

    src_dim, dst_dim = src_obs.shape, dst_obs.shape
    if (
        (src_dim, dst_dim) not in [((19,), (19,)), ((19,), (28,)), ((28,), (28,))]
        or src_obs.dtype != dst_obs.dtype
        or source.action_space != model.action_space
        or not array_equal(src_obs.low, dst_obs.low[: src_dim[0]])
        or not array_equal(src_obs.high, dst_obs.high[: src_dim[0]])
    ):
        raise ValueError("incompatible AeroRL observation/action spaces for actor transfer")
    if src_dim == (28,) and getattr(source, "course_contract", None) != "racing-v1/28":
        raise ValueError("28-entry source lacks the AeroRL racing observation contract")
    for policy in (source.policy, model.policy):
        if type(policy.features_extractor) is not FlattenExtractor or policy.use_sde:
            raise ValueError("transfer requires a flat MLP policy with diagonal Gaussian actions")
    if source.policy.activation_fn is not model.policy.activation_fn:
        raise ValueError("actor activation functions differ")
    actor = {
        key: value
        for key, value in source.policy.state_dict().items()
        if key == "log_std" or key.startswith(ACTOR_PREFIXES)
    }
    target = {
        key: value
        for key, value in model.policy.state_dict().items()
        if key == "log_std" or key.startswith(ACTOR_PREFIXES)
    }
    if actor.keys() != target.keys():
        raise ValueError("actor layers differ from the AeroRL network")
    if src_dim != dst_dim:
        old_weight = actor[FIRST_ACTOR_LAYER]
        if old_weight.shape != (target[FIRST_ACTOR_LAYER].shape[0], src_dim[0]):
            raise ValueError("first actor layer does not match the AeroRL network")
        expanded = target[FIRST_ACTOR_LAYER].new_zeros(target[FIRST_ACTOR_LAYER].shape)
        expanded[:, : src_dim[0]] = old_weight
        actor[FIRST_ACTOR_LAYER] = expanded
    if any(value.shape != target[key].shape for key, value in actor.items()):
        raise ValueError("actor layer dimensions differ from the AeroRL network")
    model.policy.load_state_dict(actor, strict=False)


def course_model(env, contract, *, seed, smoke, initialize=None, resume=None):
    if resume:
        model = PPO.load(resume, env=env, device="cpu", seed=seed)
        if getattr(model, "course_contract", None) != contract:
            raise ValueError(
                "resume requires a matching task checkpoint. Use --init for actor transfer"
            )
        return model
    model = fresh_ppo(env, seed=seed, smoke=smoke)
    if initialize:
        copy_actor(PPO.load(initialize, device="cpu"), model)
        set_random_seed(seed)
    model.course_contract = contract
    return model


class CourseValidation(BaseCallback):
    """Compare checkpoints on a fixed independent set of seeded cases."""

    def __init__(self, env, directory, *, seeds, interval):
        super().__init__()
        self.env, self.directory = env, directory
        self.seeds, self.interval = seeds, interval
        self.history, self.best_score = [], None
        self.last_step = 0

    def _evaluate(self):
        metrics = [
            evaluate_episode(self.env, seed, model=self.model, record=False)[0]
            for seed in self.seeds
        ]
        result = summarize(metrics)
        score = (
            result["success_rate"],
            result["mean_completion_fraction"],
            -result["mean_capped_time_s"],
            result["mean_reward"],
        )
        row = dict(timesteps=self.num_timesteps, **result)
        self.history.append(row)
        with (self.directory / "validation.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(self.history)
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            self.model.save(self.directory / "best_model")
        self.last_step = self.num_timesteps
        print(f"Validation {self.num_timesteps} {row}", flush=True)

    def _on_training_start(self):
        self._evaluate()

    def _on_step(self):
        if self.num_timesteps - self.last_step >= self.interval:
            self._evaluate()
        return True

    def _on_training_end(self):
        # The last rollout's optimization can change the policy at the same step count.
        if self.num_timesteps:
            self._evaluate()
