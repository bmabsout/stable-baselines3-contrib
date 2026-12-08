from typing import Any, ClassVar

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import (
    ActorCriticCnnPolicy,
    ActorCriticPolicy,
    BasePolicy,
    MultiInputActorCriticPolicy,
)
from stable_baselines3.common.type_aliases import GymEnv
from stable_baselines3.common.utils import explained_variance
from stable_baselines3.common.vec_env import VecEnv
from torch.nn import functional as F

from sb3_contrib.caps.buffers import CAPSDictRolloutBuffer, CAPSRolloutBuffer
from sb3_contrib.caps.losses import (
    ActionDistanceFn,
    CAPSObs,
    PerturbationFn,
    caps_losses,
    euclidean_distance,
    resolve_perturbation,
)


class CAPSPPO(PPO):
    """
    Proximal Policy Optimization (PPO) with Conditioning for Action Policy Smoothness (CAPS).

    CAPS adds a temporal and a spatial smoothness loss on the deterministic action (the mean of the
    Gaussian policy) to the PPO loss, which reduces high-frequency oscillations in the learned controller.

    Paper: https://arxiv.org/abs/2012.06644
    Project page: https://ai.bu.edu/caps/

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, MultiInputPolicy)
    :param env: The environment to learn from (if registered in Gym, can be str)
    :param caps_lambda_t: Weight of the temporal smoothness loss ``D(pi(s_t), pi(s_{t+1}))``
    :param caps_lambda_s: Weight of the spatial smoothness loss ``D(pi(s), pi(s_bar))``
    :param caps_perturbation: Function that maps a batch of observations (a float tensor, or a dict of float
        tensors for Dict observation spaces) to perturbed observations ``s_bar`` for the spatial loss.
        Observations are the ones stored in the rollout buffer, normalized if ``VecNormalize`` is used.
        Defaults to ``gaussian_perturbation(0.05)`` for Box observations and is required for Dict observations,
        for example ``gaussian_perturbation(0.05, keys=["joint_vel"])``.
    :param caps_action_distance: The distance ``D`` between deterministic actions used by both losses. It maps two
        batches of actions to one distance per sample, and defaults to the Euclidean distance.
        The actions are the means of the Gaussian policy, before clipping to the action bounds.
    :param kwargs: Additional arguments passed to :class:`~stable_baselines3.ppo.PPO`
    """

    policy_aliases: ClassVar[dict[str, type[BasePolicy]]] = {
        "MlpPolicy": ActorCriticPolicy,
        "CnnPolicy": ActorCriticCnnPolicy,
        "MultiInputPolicy": MultiInputActorCriticPolicy,
    }
    rollout_buffer: CAPSRolloutBuffer | CAPSDictRolloutBuffer  # type: ignore[assignment]

    def __init__(
        self,
        policy: str | type[ActorCriticPolicy],
        env: GymEnv | str,
        caps_lambda_t: float = 0.01,
        caps_lambda_s: float = 0.05,
        caps_perturbation: PerturbationFn | None = None,
        caps_action_distance: ActionDistanceFn = euclidean_distance,
        **kwargs: Any,
    ):
        if kwargs.get("rollout_buffer_class") not in (None, CAPSRolloutBuffer, CAPSDictRolloutBuffer):
            raise ValueError("CAPSPPO requires the CAPSRolloutBuffer or the CAPSDictRolloutBuffer.")
        assert min(caps_lambda_t, caps_lambda_s) >= 0.0, "CAPS weights must be non-negative"
        self.caps_lambda_t = caps_lambda_t
        self.caps_lambda_s = caps_lambda_s
        self.caps_perturbation = caps_perturbation
        self.caps_action_distance = caps_action_distance
        super().__init__(policy, env, **kwargs)

    def _setup_model(self) -> None:
        if isinstance(self.observation_space, spaces.Dict):
            assert all(
                isinstance(space, spaces.Box) for space in self.observation_space.spaces.values()
            ), "CAPSPPO only supports Dict observation spaces of Box spaces"
            self.rollout_buffer_class = CAPSDictRolloutBuffer
        else:
            assert isinstance(self.observation_space, spaces.Box), "CAPSPPO only supports Box or Dict observation spaces"
            self.rollout_buffer_class = CAPSRolloutBuffer
        assert isinstance(self.action_space, spaces.Box), "CAPSPPO only supports Box action spaces"
        resolve_perturbation(self.caps_perturbation, self.observation_space, self.caps_lambda_s)
        super()._setup_model()

    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: RolloutBuffer,
        n_rollout_steps: int,
    ) -> bool:
        continue_training = super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps)
        if continue_training:
            assert isinstance(rollout_buffer, (CAPSRolloutBuffer, CAPSDictRolloutBuffer))
            # The observations after the last step are needed for the temporal loss of the last stored step
            rollout_buffer.set_last_observations(self._last_obs, self._last_episode_starts)  # type: ignore[arg-type]
        return continue_training

    def _deterministic_actions(self, obs: CAPSObs) -> th.Tensor:
        return self.policy.get_distribution(obs).mode()

    def train(self) -> None:
        """
        Update policy using the currently gathered rollout buffer.
        """
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizer learning rate
        self._update_learning_rate(self.policy.optimizer)
        # Compute current clip range
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        # Optional: clip range for the value function
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        perturbation = resolve_perturbation(self.caps_perturbation, self.observation_space, self.caps_lambda_s)
        entropy_losses = []
        pg_losses, value_losses = [], []
        caps_temporal_losses, caps_spatial_losses = [], []
        clip_fractions = []

        continue_training = True
        # train for n_epochs epochs
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            # Do a complete pass on the rollout buffer
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions

                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                # Normalize advantage
                advantages = rollout_data.advantages
                # Normalization does not make sense if mini batchsize == 1, see GH issue #325
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # ratio between old and new policy, should be one at the first iteration
                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                # clipped surrogate loss
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                # Logging
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    # No clipping
                    values_pred = values
                else:
                    # Clip the difference between old and new value
                    # NOTE: this depends on the reward scaling
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                # Value loss using the TD(gae_lambda) target
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                # Entropy loss favor exploration
                if entropy is None:
                    # Approximate entropy when no analytical form
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)

                entropy_losses.append(entropy_loss.item())

                # CAPS smoothness losses on the deterministic action (Mysore et al., 2021, Eq. 1-3).
                # Pairs that straddle an episode boundary are masked out of the temporal loss.
                caps_temporal_loss, caps_spatial_loss = caps_losses(
                    self._deterministic_actions,
                    rollout_data.observations,
                    rollout_data.next_observations,
                    perturbation,
                    rollout_data.next_valid,
                    self.caps_action_distance,
                )
                caps_temporal_losses.append(caps_temporal_loss.item())
                caps_spatial_losses.append(caps_spatial_loss.item())

                loss = (
                    policy_loss
                    + self.ent_coef * entropy_loss
                    + self.vf_coef * value_loss
                    + self.caps_lambda_t * caps_temporal_loss
                    + self.caps_lambda_s * caps_spatial_loss
                )

                # Calculate approximate form of reverse KL Divergence for early stopping
                # see issue #417: https://github.com/DLR-RM/stable-baselines3/issues/417
                # and discussion in PR #419: https://github.com/DLR-RM/stable-baselines3/pull/419
                # and Schulman blog: http://joschu.net/blog/kl-approx.html
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                # Optimization step
                self.policy.optimizer.zero_grad()
                loss.backward()
                # Clip grad norm
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        # Logs
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/caps_temporal_loss", np.mean(caps_temporal_losses))
        self.logger.record("train/caps_spatial_loss", np.mean(caps_spatial_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)
