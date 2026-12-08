from typing import Any, ClassVar

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import NStepReplayBuffer
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.type_aliases import GymEnv
from stable_baselines3.common.utils import polyak_update
from stable_baselines3.sac.policies import CnnPolicy, MlpPolicy, MultiInputPolicy, SACPolicy
from torch.nn import functional as F

from sb3_contrib.caps.losses import ActionDistanceFn, PerturbationFn, caps_losses, euclidean_distance, resolve_perturbation


class CAPSSAC(SAC):
    """
    Soft Actor-Critic (SAC) with Conditioning for Action Policy Smoothness (CAPS).

    CAPS adds a temporal and a spatial smoothness loss on the deterministic action (the squashed mean of the
    policy, in the normalized ``[-1, 1]`` action range) to the actor loss, which reduces high-frequency oscillations
    in the learned controller.

    Paper: https://arxiv.org/abs/2012.06644
    Project page: https://ai.bu.edu/caps/

    :param policy: The policy model to use (MlpPolicy, CnnPolicy, MultiInputPolicy)
    :param env: The environment to learn from (if registered in Gym, can be str)
    :param caps_lambda_t: Weight of the temporal smoothness loss ``D(pi(s_t), pi(s_{t+1}))``
    :param caps_lambda_s: Weight of the spatial smoothness loss ``D(pi(s), pi(s_bar))``
    :param caps_perturbation: Function that maps a batch of observations (a float tensor, or a dict of float
        tensors for Dict observation spaces) to perturbed observations ``s_bar`` for the spatial loss.
        Observations are the ones stored in the replay buffer, normalized if ``VecNormalize`` is used.
        Defaults to ``gaussian_perturbation(0.05)`` for Box observations and is required for Dict observations,
        for example ``gaussian_perturbation(0.05, keys=["joint_vel"])``.
    :param caps_action_distance: The distance ``D`` between deterministic actions used by both losses. It maps two
        batches of actions to one distance per sample, and defaults to the Euclidean distance.
        The actions are squashed to the normalized ``[-1, 1]`` range, before rescaling to the action bounds.
    :param kwargs: Additional arguments passed to :class:`~stable_baselines3.sac.SAC`
    """

    policy_aliases: ClassVar[dict[str, type[BasePolicy]]] = {
        "MlpPolicy": MlpPolicy,
        "CnnPolicy": CnnPolicy,
        "MultiInputPolicy": MultiInputPolicy,
    }

    def __init__(
        self,
        policy: str | type[SACPolicy],
        env: GymEnv | str,
        caps_lambda_t: float = 0.1,
        caps_lambda_s: float = 0.5,
        caps_perturbation: PerturbationFn | None = None,
        caps_action_distance: ActionDistanceFn = euclidean_distance,
        **kwargs: Any,
    ):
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
            ), "CAPSSAC only supports Dict observation spaces of Box spaces"
        else:
            assert isinstance(self.observation_space, spaces.Box), "CAPSSAC only supports Box or Dict observation spaces"
        # The temporal loss needs one-step successors, n-step replay returns observations n steps ahead
        assert self.n_steps == 1, "CAPSSAC does not support n-step returns"
        resolve_perturbation(self.caps_perturbation, self.observation_space, self.caps_lambda_s)
        super()._setup_model()
        assert not isinstance(self.replay_buffer, NStepReplayBuffer), "CAPSSAC does not support n-step replay buffers"

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizers learning rate
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]

        # Update learning rate according to lr schedule
        self._update_learning_rate(optimizers)

        perturbation = resolve_perturbation(self.caps_perturbation, self.observation_space, self.caps_lambda_s)
        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses = [], []
        caps_temporal_losses, caps_spatial_losses = [], []

        for gradient_step in range(gradient_steps):
            # Sample replay buffer
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)  # type: ignore[union-attr]

            # We need to sample because `log_std` may have changed between two gradient steps
            if self.use_sde:
                self.actor.reset_noise()

            # Action by the current actor for the sampled state
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                # Important: detach the variable from the graph
                # so we don't change it with other losses
                # see https://github.com/rail-berkeley/softlearning/issues/60
                ent_coef = th.exp(self.log_ent_coef.detach())
                assert isinstance(self.target_entropy, float)
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            # Optimize entropy coefficient, also called
            # entropy temperature or alpha in the paper
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                # Select action according to policy
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                # Compute the next Q values: min over all critics targets
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                # add entropy term
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                # td error + entropy term
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

            # Get current Q-values estimates for each critic network
            # using action from the replay buffer
            current_q_values = self.critic(replay_data.observations, replay_data.actions)

            # Compute critic loss
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)  # for type checker
            critic_losses.append(critic_loss.item())  # type: ignore[union-attr]

            # Optimize the critic
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            # Compute actor loss
            # Alternative: actor_loss = th.mean(log_prob - qf1_pi)
            # Min over all critic networks
            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            actor_loss = (ent_coef * log_prob - min_qf_pi).mean()
            actor_losses.append(actor_loss.item())

            # CAPS smoothness losses on the deterministic action (Mysore et al., 2021, Eq. 1-3).
            # The replay buffer's next observations are the true successors, also at episode ends.
            caps_temporal_loss, caps_spatial_loss = caps_losses(
                lambda obs: self.actor(obs, deterministic=True),
                replay_data.observations,
                replay_data.next_observations,
                perturbation,
                action_distance=self.caps_action_distance,
            )
            caps_temporal_losses.append(caps_temporal_loss.item())
            caps_spatial_losses.append(caps_spatial_loss.item())
            actor_loss = actor_loss + self.caps_lambda_t * caps_temporal_loss + self.caps_lambda_s * caps_spatial_loss

            # Optimize the actor
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            # Update target networks
            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                # Copy running stats, see GH issue #996
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        self.logger.record("train/caps_temporal_loss", np.mean(caps_temporal_losses))
        self.logger.record("train/caps_spatial_loss", np.mean(caps_spatial_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
