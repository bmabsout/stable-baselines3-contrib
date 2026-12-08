import gymnasium as gym
import numpy as np
import pytest
import torch as th
from gymnasium import spaces

from sb3_contrib import CAPSPPO, CAPSSAC
from sb3_contrib.caps import CAPSDictRolloutBuffer, CAPSRolloutBuffer, euclidean_distance, gaussian_perturbation
from sb3_contrib.caps.losses import caps_losses


class DictPendulum(gym.ObservationWrapper):
    """Pendulum with its observation split into a Dict of two Box spaces."""

    def __init__(self):
        super().__init__(gym.make("Pendulum-v1"))
        self.observation_space = spaces.Dict(
            {
                "angle": spaces.Box(-1.0, 1.0, (2,), np.float32),
                "velocity": spaces.Box(-8.0, 8.0, (1,), np.float32),
            }
        )

    def observation(self, obs):
        return {"angle": obs[:2], "velocity": obs[2:]}


def perturb_velocity_only(obs):
    """Perturb only the velocity, as a custom perturbation would for a single noisy sensor."""
    return {"angle": obs["angle"], "velocity": obs["velocity"] + 0.1 * th.randn_like(obs["velocity"])}


def test_rollout_buffer_pairs_successors_and_masks_resets():
    n_steps, n_envs = 4, 2
    buffer = CAPSRolloutBuffer(
        n_steps, spaces.Box(-np.inf, np.inf, (1,), np.float32), spaces.Box(-1, 1, (1,), np.float32), n_envs=n_envs
    )
    for step in range(n_steps):
        obs = np.array([[10.0 * step + env] for env in range(n_envs)], dtype=np.float32)
        # Env 1 is reset before step 2
        episode_start = np.array([0.0, float(step == 2)], dtype=np.float32)
        buffer.add(obs, np.zeros((n_envs, 1)), np.zeros(n_envs), episode_start, th.zeros(n_envs), th.zeros(n_envs))
    last_obs = np.array([[10.0 * n_steps + env] for env in range(n_envs)], dtype=np.float32)
    buffer.set_last_observations(last_obs, np.array([True, False]))

    samples = next(buffer.get())

    obs = samples.observations.flatten()
    next_obs = samples.next_observations.flatten()
    assert th.allclose(next_obs, obs + 10.0)
    invalid = th.sort(obs[samples.next_valid == 0.0]).values
    # Env 1 at step 1 precedes a reset, env 0 at the last step is followed by a reset
    assert th.allclose(invalid, th.tensor([11.0, 30.0]))


def test_caps_losses_match_reference_distances():
    observations = th.tensor([[0.0, 0.0], [1.0, 1.0]])
    next_observations = th.tensor([[3.0, 4.0], [100.0, 100.0]])

    temporal_loss, spatial_loss = caps_losses(
        lambda obs: obs, observations, next_observations, gaussian_perturbation(0.0), next_valid=th.tensor([1.0, 0.0])
    )

    assert temporal_loss.item() == pytest.approx(5.0)
    assert spatial_loss.item() == pytest.approx(0.0)


def test_caps_losses_are_differentiable():
    linear = th.nn.Linear(3, 2)
    temporal_loss, spatial_loss = caps_losses(linear, th.randn(8, 3), th.randn(8, 3), gaussian_perturbation(0.1))
    (temporal_loss + spatial_loss).backward()
    assert linear.weight.grad is not None
    assert linear.weight.grad.abs().sum() > 0.0


def test_caps_losses_use_custom_perturbation():
    observations = {"a": th.zeros(4, 2), "b": th.zeros(4, 1)}

    def shift_b(obs):
        return {"a": obs["a"], "b": obs["b"] + 2.0}

    _, spatial_loss = caps_losses(lambda obs: th.cat([obs["a"], obs["b"]], dim=1), observations, observations, shift_b)

    assert spatial_loss.item() == pytest.approx(2.0)


def test_dict_rollout_buffer_pairs_successors_and_masks_resets():
    n_steps, n_envs = 3, 2
    observation_space = spaces.Dict(
        {"x": spaces.Box(-np.inf, np.inf, (1,), np.float32), "y": spaces.Box(-np.inf, np.inf, (2,), np.float32)}
    )
    buffer = CAPSDictRolloutBuffer(n_steps, observation_space, spaces.Box(-1, 1, (1,), np.float32), n_envs=n_envs)
    for step in range(n_steps):
        x = np.array([[10.0 * step + env] for env in range(n_envs)], dtype=np.float32)
        obs = {"x": x, "y": np.repeat(-x, 2, axis=1)}
        episode_start = np.array([float(step == 1), 0.0], dtype=np.float32)
        buffer.add(obs, np.zeros((n_envs, 1)), np.zeros(n_envs), episode_start, th.zeros(n_envs), th.zeros(n_envs))
    x = np.array([[10.0 * n_steps + env] for env in range(n_envs)], dtype=np.float32)
    buffer.set_last_observations({"x": x, "y": np.repeat(-x, 2, axis=1)}, np.array([False, True]))

    samples = next(buffer.get())

    assert th.allclose(samples.next_observations["x"], samples.observations["x"] + 10.0)
    assert th.allclose(samples.next_observations["y"], samples.observations["y"] - 10.0)
    invalid = th.sort(samples.observations["x"].flatten()[samples.next_valid == 0.0]).values
    # Env 0 at step 0 precedes a reset, env 1 at the last step is followed by a reset
    assert th.allclose(invalid, th.tensor([0.0, 21.0]))


@pytest.mark.parametrize("model_class", [CAPSPPO, CAPSSAC])
def test_dict_observations_with_custom_perturbation(model_class, tmp_path):
    kwargs = dict(n_steps=64, batch_size=32) if model_class is CAPSPPO else dict(learning_starts=50, buffer_size=500)
    model = model_class(
        "MultiInputPolicy",
        DictPendulum(),
        caps_perturbation=perturb_velocity_only,
        policy_kwargs=dict(net_arch=[16]),
        **kwargs,
    )
    model.learn(total_timesteps=128)
    assert model.logger.name_to_value["train/caps_spatial_loss"] > 0.0

    model.save(tmp_path / "model.zip")
    loaded = model_class.load(tmp_path / "model.zip")
    assert loaded.caps_perturbation is not None
    loaded.set_env(model.get_env())
    loaded.learn(total_timesteps=64)


class DiscreteObsEnv(gym.Env):
    observation_space = spaces.Discrete(4)
    action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)

    def reset(self, *, seed=None, options=None):
        return 0, {}

    def step(self, action):
        return 0, 0.0, False, False, {}


@pytest.mark.parametrize("model_class", [CAPSPPO, CAPSSAC])
def test_rejects_discrete_observations(model_class):
    with pytest.raises(AssertionError, match="CAPS"):
        model_class("MlpPolicy", DiscreteObsEnv())


def test_gaussian_perturbation_requires_keys_for_dicts():
    obs = {"a": th.zeros(4, 2), "b": th.zeros(4, 1)}

    with pytest.raises(ValueError, match="keys"):
        gaussian_perturbation(0.1)(obs)
    with pytest.raises(KeyError):
        gaussian_perturbation(0.1, keys=["c"])(obs)
    with pytest.raises(ValueError, match="Dict"):
        gaussian_perturbation(0.1, keys=["a"])(th.zeros(4, 2))

    perturbed = gaussian_perturbation(0.1, keys=["b"])(obs)
    assert th.equal(perturbed["a"], obs["a"])
    assert not th.equal(perturbed["b"], obs["b"])


@pytest.mark.parametrize("model_class", [CAPSPPO, CAPSSAC])
def test_dict_observations_need_a_perturbation(model_class):
    with pytest.raises(ValueError, match="caps_perturbation"):
        model_class("MultiInputPolicy", DictPendulum())
    # Without the spatial loss, no perturbation is needed
    model_class("MultiInputPolicy", DictPendulum(), caps_lambda_s=0.0)
    # A Gaussian perturbation on chosen keys is accepted
    model_class("MultiInputPolicy", DictPendulum(), caps_perturbation=gaussian_perturbation(0.05, keys=["velocity"]))


def l1_distance(actions, other_actions):
    return (actions - other_actions).abs().sum(dim=-1)


def test_caps_losses_use_custom_action_distance():
    observations = th.tensor([[0.0, 0.0]])
    next_observations = th.tensor([[3.0, 4.0]])
    no_noise = gaussian_perturbation(0.0)

    temporal_l2, _ = caps_losses(lambda obs: obs, observations, next_observations, no_noise)
    temporal_l1, _ = caps_losses(lambda obs: obs, observations, next_observations, no_noise, action_distance=l1_distance)

    assert temporal_l2.item() == pytest.approx(euclidean_distance(observations, next_observations).item())
    assert temporal_l1.item() == pytest.approx(7.0)
    with pytest.raises(AssertionError, match="one distance per sample"):
        caps_losses(lambda obs: obs, observations, next_observations, no_noise, action_distance=lambda a, b: a - b)


@pytest.mark.parametrize("model_class", [CAPSPPO, CAPSSAC])
def test_custom_action_distance_is_saved(model_class, tmp_path):
    kwargs = dict(n_steps=64, batch_size=32) if model_class is CAPSPPO else dict(learning_starts=50, buffer_size=500)
    model = model_class(
        "MlpPolicy", "Pendulum-v1", caps_action_distance=l1_distance, policy_kwargs=dict(net_arch=[16]), **kwargs
    )
    model.learn(total_timesteps=128)
    model.save(tmp_path / "model.zip")
    assert model_class.load(tmp_path / "model.zip").caps_action_distance is l1_distance
