from collections.abc import Generator
from typing import NamedTuple

import numpy as np
import torch as th
from stable_baselines3.common.buffers import DictRolloutBuffer, RolloutBuffer
from stable_baselines3.common.type_aliases import TensorDict
from stable_baselines3.common.vec_env import VecNormalize


class CAPSRolloutBufferSamples(NamedTuple):
    observations: th.Tensor
    actions: th.Tensor
    old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    returns: th.Tensor
    next_observations: th.Tensor
    next_valid: th.Tensor


class CAPSDictRolloutBufferSamples(NamedTuple):
    observations: TensorDict
    actions: th.Tensor
    old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    returns: th.Tensor
    next_observations: TensorDict
    next_valid: th.Tensor


class CAPSRolloutBuffer(RolloutBuffer):
    """
    Rollout buffer that also returns the successor of each observation, as needed by the CAPS temporal loss.

    The successor of ``observations[t]`` is ``observations[t + 1]``, or the last observation of the rollout for the
    final step. ``next_valid`` is 0 where an episode ended between the two observations (the environment was reset).
    :meth:`set_last_observations` must be called once the rollout is collected.
    """

    next_observations: np.ndarray
    next_valid: np.ndarray

    def reset(self) -> None:
        super().reset()
        self.next_observations = np.zeros_like(self.observations)
        self.next_valid = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

    def set_last_observations(self, last_obs: np.ndarray, last_episode_starts: np.ndarray) -> None:
        """
        Fill the successor observations once the rollout is complete.

        :param last_obs: Observation following the last stored step (one per env)
        :param last_episode_starts: Whether ``last_obs`` starts a new episode (one per env)
        """
        assert self.full, "set_last_observations() must be called on a full buffer"
        self.next_observations[:-1] = self.observations[1:]
        self.next_observations[-1] = np.array(last_obs).reshape((self.n_envs, *self.obs_shape))
        self.next_valid[:-1] = 1.0 - self.episode_starts[1:]
        self.next_valid[-1] = 1.0 - np.array(last_episode_starts, dtype=np.float32)

    def get(self, batch_size: int | None = None) -> Generator[CAPSRolloutBufferSamples, None, None]:  # type: ignore[override]
        if not self.generator_ready:
            self.next_observations = self.swap_and_flatten(self.next_observations)
            self.next_valid = self.swap_and_flatten(self.next_valid)
        yield from super().get(batch_size)  # type: ignore[misc]

    def _get_samples(  # type: ignore[override]
        self,
        batch_inds: np.ndarray,
        env: VecNormalize | None = None,
    ) -> CAPSRolloutBufferSamples:
        return CAPSRolloutBufferSamples(
            *super()._get_samples(batch_inds, env),
            next_observations=self.to_torch(self.next_observations[batch_inds]),
            next_valid=self.to_torch(self.next_valid[batch_inds].flatten()),
        )


class CAPSDictRolloutBuffer(DictRolloutBuffer):
    """
    Dict observation version of :class:`CAPSRolloutBuffer`.

    The successor of ``observations[key][t]`` is ``observations[key][t + 1]``, or the last observation of the rollout
    for the final step. ``next_valid`` is 0 where an episode ended between the two observations.
    :meth:`set_last_observations` must be called once the rollout is collected.
    """

    next_observations: dict[str, np.ndarray]
    next_valid: np.ndarray

    def reset(self) -> None:
        super().reset()
        self.next_observations = {key: np.zeros_like(obs) for key, obs in self.observations.items()}
        self.next_valid = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

    def set_last_observations(self, last_obs: dict[str, np.ndarray], last_episode_starts: np.ndarray) -> None:
        """
        Fill the successor observations once the rollout is complete.

        :param last_obs: Observation following the last stored step (one per env)
        :param last_episode_starts: Whether ``last_obs`` starts a new episode (one per env)
        """
        assert self.full, "set_last_observations() must be called on a full buffer"
        for key, obs in self.observations.items():
            self.next_observations[key][:-1] = obs[1:]
            self.next_observations[key][-1] = np.array(last_obs[key]).reshape((self.n_envs, *self.obs_shape[key]))
        self.next_valid[:-1] = 1.0 - self.episode_starts[1:]
        self.next_valid[-1] = 1.0 - np.array(last_episode_starts, dtype=np.float32)

    def get(  # type: ignore[override]
        self,
        batch_size: int | None = None,
    ) -> Generator[CAPSDictRolloutBufferSamples, None, None]:
        if not self.generator_ready:
            self.next_observations = {key: self.swap_and_flatten(obs) for key, obs in self.next_observations.items()}
            self.next_valid = self.swap_and_flatten(self.next_valid)
        yield from super().get(batch_size)  # type: ignore[misc]

    def _get_samples(  # type: ignore[override]
        self,
        batch_inds: np.ndarray,
        env: VecNormalize | None = None,
    ) -> CAPSDictRolloutBufferSamples:
        return CAPSDictRolloutBufferSamples(
            *super()._get_samples(batch_inds, env),
            next_observations={key: self.to_torch(obs[batch_inds]) for key, obs in self.next_observations.items()},
            next_valid=self.to_torch(self.next_valid[batch_inds].flatten()),
        )
