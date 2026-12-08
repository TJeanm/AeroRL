"""SB3 initialization and fixed-seed waypoint validation; no learning algorithm reimplementation."""

import csv

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed

from aerorl.envs.waypoint_env import REWARD_VERSION
from aerorl.utils.waypoint_evaluation import rollout, summarize


def fresh_ppo(env, *, seed, smoke):
    return PPO(
        "MlpPolicy",
        env,
        device="cpu",
        seed=seed,
        learning_rate=3e-4,
        n_steps=128 if smoke else 512,
        batch_size=128 if smoke else 256,
        n_epochs=2 if smoke else 10,
        gamma=0.995,
        gae_lambda=0.95,
        policy_kwargs={"net_arch": dict(pi=[64, 64], vf=[64, 64]), "log_std_init": -1.0},
        verbose=1,
    )


def build_model(env, *, seed=0, init_hover=None, resume=None, smoke=False):
    if init_hover is not None and resume is not None:
        raise ValueError("choose actor initialization or resume, not both")
    if resume is not None:
        model = PPO.load(resume, env=env, device="cpu", seed=seed)
        if getattr(model, "waypoint_reward_version", None) != REWARD_VERSION:
            raise ValueError("resume requires a waypoint checkpoint; use --init-hover for hover")
        return model
    model = fresh_ppo(env, seed=seed, smoke=smoke)
    if init_hover is not None:
        source = PPO.load(init_hover, device="cpu")
        if (
            source.observation_space != model.observation_space
            or source.action_space != model.action_space
        ):
            raise ValueError("hover and waypoint observation/action contracts must match")
        actor = {
            key: value
            for key, value in source.policy.state_dict().items()
            if key == "log_std" or key.startswith(("mlp_extractor.policy_net.", "action_net."))
        }
        model.policy.load_state_dict(actor, strict=False)
        # Source loading resets global RNGs; honor this experiment's seed afterward.
        set_random_seed(seed)
    model.waypoint_reward_version = REWARD_VERSION
    return model


class WaypointValidation(BaseCallback):
    """Same validation targets each time; separate final-test seeds are never used."""

    def __init__(self, env, directory, *, frequency=25_000, episodes=8, seed=10_000):
        super().__init__()
        self.env, self.directory = env, directory
        self.frequency, self.episodes, self.seed = frequency, episodes, seed
        self.last_step = 0
        self.best_score = None
        self.history = []

    def _evaluate(self):
        metrics = [
            rollout(self.env, self.model, seed=self.seed + i, record=False)[0]
            for i in range(self.episodes)
        ]
        summary = summarize(metrics)
        # Failure gets the full horizon, not a deceptively fast crash time.
        score = (summary["success_rate"], -summary["mean_capped_time_s"], summary["mean_reward"])
        row = {"timesteps": self.num_timesteps, **summary}
        self.history.append(row)
        with (self.directory / "validation.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(self.history)
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            self.model.save(self.directory / "best_model")
        self.logger.record("validation/success_rate", summary["success_rate"])
        self.logger.record("validation/capped_time_s", summary["mean_capped_time_s"])
        self.logger.record("validation/reward", summary["mean_reward"])
        print(
            f"Validation {self.num_timesteps}: success={summary['success_rate']:.3f}; "
            f"capped_time={summary['mean_capped_time_s']:.3f}; reward={summary['mean_reward']:.3f}",
            flush=True,
        )

    def _on_training_start(self):
        self.last_step = self.num_timesteps
        self._evaluate()

    def _on_step(self):
        if self.num_timesteps - self.last_step >= self.frequency:
            self.last_step = self.num_timesteps
            self._evaluate()
        return True

    def _on_training_end(self):
        if self.history[-1]["timesteps"] != self.num_timesteps:
            self._evaluate()
