from collections.abc import Callable, Sequence

import torch as th
from gymnasium import spaces

# Observations as stored by SB3 buffers: a tensor, or a dict of tensors for Dict observation spaces
CAPSObs = th.Tensor | dict[str, th.Tensor]
PerturbationFn = Callable[[CAPSObs], CAPSObs]
# Maps two batches of actions of shape (batch_size, action_dim) to per-sample distances of shape (batch_size,)
ActionDistanceFn = Callable[[th.Tensor, th.Tensor], th.Tensor]


def euclidean_distance(actions: th.Tensor, other_actions: th.Tensor) -> th.Tensor:
    """
    Default CAPS action distance, the Euclidean distance between actions (Mysore et al., 2021).

    :param actions: Batch of actions
    :param other_actions: Batch of actions to compare with
    :return: Per-sample distances
    """
    return th.linalg.vector_norm(actions - other_actions, dim=-1)


def _map_obs(fn: Callable[[th.Tensor], th.Tensor], obs: CAPSObs) -> CAPSObs:
    if isinstance(obs, dict):
        return {key: fn(value) for key, value in obs.items()}
    return fn(obs)


def _cat_obs(batches: list[CAPSObs]) -> CAPSObs:
    first = batches[0]
    if isinstance(first, dict):
        return {key: th.cat([batch[key] for batch in batches]) for key in first}  # type: ignore[index]
    return th.cat(batches)  # type: ignore[arg-type]


def _batch_size(obs: CAPSObs) -> int:
    if isinstance(obs, dict):
        return next(iter(obs.values())).shape[0]
    return obs.shape[0]


DEFAULT_CAPS_SIGMA = 0.05


def gaussian_perturbation(sigma: float, keys: Sequence[str] | None = None) -> PerturbationFn:
    """
    CAPS perturbation that adds Gaussian noise ``N(0, sigma^2)`` to the observations.

    :param sigma: Standard deviation of the noise, in the units of the observations stored in the buffer
    :param keys: For Dict observations, the keys to perturb. The other keys are left unchanged.
        Required for Dict observations and not allowed for tensor observations.
    :return: The perturbation function
    """
    assert sigma >= 0.0, "sigma must be non-negative"

    def perturb(obs: CAPSObs) -> CAPSObs:
        if isinstance(obs, dict):
            if keys is None:
                raise ValueError("gaussian_perturbation needs the keys to perturb for Dict observations")
            missing = set(keys) - set(obs)
            if missing:
                raise KeyError(f"gaussian_perturbation keys not found in the observations: {sorted(missing)}")
            return {key: value + sigma * th.randn_like(value) if key in keys else value for key, value in obs.items()}
        if keys is not None:
            raise ValueError("gaussian_perturbation keys are only supported for Dict observations")
        return obs + sigma * th.randn_like(obs)

    return perturb


def resolve_perturbation(
    perturbation: PerturbationFn | None, observation_space: spaces.Space, lambda_s: float
) -> PerturbationFn:
    """
    Return the CAPS perturbation to use for an observation space.

    Without a user-provided perturbation, Box observations get Gaussian noise with standard deviation
    ``DEFAULT_CAPS_SIGMA``. Dict observations have no default, since which parts to perturb and by how much depends on
    what each key represents. No perturbation is needed when the spatial loss is disabled.

    :param perturbation: User-provided perturbation function, if any
    :param observation_space: Observation space of the algorithm
    :param lambda_s: Weight of the spatial loss
    :return: The perturbation function
    """
    if perturbation is not None:
        return perturbation
    if lambda_s == 0.0:
        return lambda obs: obs
    if isinstance(observation_space, spaces.Dict):
        raise ValueError(
            "CAPS needs a caps_perturbation function for Dict observation spaces, "
            "for example gaussian_perturbation(0.05, keys=[...])"
        )
    return gaussian_perturbation(DEFAULT_CAPS_SIGMA)


def caps_losses(
    deterministic_actions: Callable[[CAPSObs], th.Tensor],
    observations: CAPSObs,
    next_observations: CAPSObs,
    perturbation: PerturbationFn,
    next_valid: th.Tensor | None = None,
    action_distance: ActionDistanceFn = euclidean_distance,
) -> tuple[th.Tensor, th.Tensor]:
    """
    Compute the CAPS temporal and spatial smoothness losses (Mysore et al., 2021, Eq. 2 and 3).

    Both losses are distances between deterministic actions, averaged over the batch:

    - temporal: ``D(pi(s_t), pi(s_{t+1}))``, averaged over the valid pairs only
    - spatial: ``D(pi(s), pi(s_bar))`` with ``s_bar = perturbation(s)``

    :param deterministic_actions: Maps a batch of observations to deterministic actions (with gradients)
    :param observations: Batch of observations ``s_t`` (tensor or dict of tensors)
    :param next_observations: Batch of successor observations ``s_{t+1}``
    :param perturbation: Maps a batch of observations to perturbed observations ``s_bar``.
        Observations are converted to float before being perturbed.
    :param next_valid: Optional mask that is 0 where ``s_{t+1}`` is not the successor of ``s_t`` (episode boundary)
    :param action_distance: The distance ``D`` between two batches of actions, returning one distance per sample
    :return: The unweighted temporal and spatial losses
    """
    observations = _map_obs(lambda x: x.float(), observations)
    next_observations = _map_obs(lambda x: x.float(), next_observations)
    perturbed_observations = perturbation(observations)
    batch_size = _batch_size(observations)
    # A single forward pass for the three batches
    actions = deterministic_actions(_cat_obs([observations, next_observations, perturbed_observations]))
    actions, next_actions, perturbed_actions = th.split(actions, batch_size)

    temporal_distance = action_distance(actions, next_actions)
    assert temporal_distance.shape == (batch_size,), "action_distance must return one distance per sample"
    if next_valid is None:
        temporal_loss = temporal_distance.mean()
    else:
        temporal_loss = (temporal_distance * next_valid).sum() / next_valid.sum().clamp(min=1.0)
    spatial_loss = action_distance(actions, perturbed_actions).mean()
    return temporal_loss, spatial_loss
