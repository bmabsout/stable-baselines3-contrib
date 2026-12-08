(caps)=

```{eval-rst}
.. automodule:: sb3_contrib.caps

```

# CAPS

Implementation of Conditioning for Action Policy Smoothness (CAPS) for PPO and SAC, proposed in:

`Mysore S.*, Mabsout B.*, Mancuso R., Saenko K. Regularizing Action Policies for Smooth Control with Reinforcement Learning. ICRA 2021.`

Policies trained with deep RL often produce jittery, high-frequency control signals, which is a problem on real
hardware (motor heating, wear and power draw).
CAPS is a policy regularizer that encourages smooth state-to-action mappings.
It adds two terms to the policy loss, both computed on the deterministic action $\pi(s)$:

- a temporal term $L_T = D(\pi(s_t), \pi(s_{t+1}))$ that keeps consecutive actions close,
- a spatial term $L_S = D(\pi(s), \pi(\bar{s}))$, where $\bar{s}$ is a perturbed copy of $s$ (in the paper,
  $\bar{s} \sim \mathcal{N}(s, \sigma^2)$), that keeps actions for nearby states close.

The regularized objective is $J^{CAPS}_\pi = J_\pi - \lambda_T L_T - \lambda_S L_S$.
In the paper, $D$ is the Euclidean distance.
`CAPSPPO` and `CAPSSAC` are `PPO` and `SAC` with these two extra terms, everything else is unchanged.

## Notes

- Original paper: <https://arxiv.org/abs/2012.06644>
- Project page and original code: <https://ai.bu.edu/caps/>
- Logged metrics: `train/caps_temporal_loss` and `train/caps_spatial_loss`. Since they are computed on the
  deterministic policy, the temporal loss is also a direct measure of how smooth the current policy is (lower is smoother).

## Can I use?

- Recurrent policies: ❌
- Multi processing: ✔️
- Gym spaces:

| Space         | Action | Observation |
| ------------- | ------ | ----------- |
| Discrete      | ❌     | ❌          |
| Box           | ✔️     | ✔️          |
| MultiDiscrete | ❌     | ❌          |
| MultiBinary   | ❌     | ❌          |
| Dict          | ❌     | ✔️ (of Box) |

## Example

```python
from sb3_contrib import CAPSPPO, CAPSSAC

model = CAPSSAC("MlpPolicy", "Pendulum-v1", caps_lambda_t=1.0, caps_lambda_s=5.0, verbose=1)
model.learn(total_timesteps=20_000)

model = CAPSPPO("MlpPolicy", "Hopper-v4", caps_lambda_t=0.1, caps_lambda_s=0.5, verbose=1)
model.learn(total_timesteps=1_000_000)
```

### Choosing the perturbation

The spatial loss compares the actions at $s$ and at a perturbed observation $\bar{s}$, and `caps_perturbation` is the
function that produces $\bar{s}$ from a batch of observations.
It receives a float tensor, or a dict of float tensors for Dict observation spaces, and must return the same structure.
The perturbation should reflect the expected sensor noise or tolerance of the system, so it is worth choosing
explicitly.

- Box observations default to `gaussian_perturbation(0.05)`, Gaussian noise with standard deviation 0.05 on every
  dimension.
- Dict observations have no default, because which keys to perturb and by how much depends on what they represent.
  Pass a function, for example `gaussian_perturbation(0.05, keys=["joint_vel"])`, which leaves the other keys unchanged.
- No perturbation is needed when `caps_lambda_s=0`.

```python
import torch as th

from sb3_contrib import CAPSPPO, CAPSSAC
from sb3_contrib.caps import gaussian_perturbation

# Gaussian noise with a chosen scale
model = CAPSSAC("MlpPolicy", "Pendulum-v1", caps_perturbation=gaussian_perturbation(0.01))

# Gaussian noise on some keys of a Dict observation
model = CAPSPPO("MultiInputPolicy", env, caps_perturbation=gaussian_perturbation(0.05, keys=["joint_vel", "imu"]))

# Any function, here with per-dimension noise scales
noise_scale = th.tensor([0.01, 0.01, 0.2])


def perturb(obs: th.Tensor) -> th.Tensor:
    return obs + noise_scale.to(obs.device) * th.randn_like(obs)


model = CAPSSAC("MlpPolicy", "Pendulum-v1", caps_perturbation=perturb)
```

The function is saved with the model, so prefer module-level functions over lambdas or closures when the model will be
loaded elsewhere.

### Choosing the action distance

Both losses measure a distance $D$ between deterministic actions, and `caps_action_distance` chooses it.
It maps two batches of actions of shape `(batch_size, action_dim)` to one distance per sample, of shape `(batch_size,)`.
The default, `euclidean_distance`, is the distance used in the paper.
A custom distance is useful when action dimensions have different scales or importance, or when they are not Euclidean,
such as angles.

```python
import torch as th

from sb3_contrib import CAPSSAC

# Weight some actuators more than others
weights = th.tensor([1.0, 1.0, 4.0])


def weighted_distance(actions: th.Tensor, other_actions: th.Tensor) -> th.Tensor:
    return th.linalg.vector_norm(weights.to(actions.device) * (actions - other_actions), dim=-1)


model = CAPSSAC("MlpPolicy", env, caps_action_distance=weighted_distance)
```

`CAPSPPO` compares the means of the Gaussian policy, before clipping to the action bounds.
`CAPSSAC` compares actions in the normalized `[-1, 1]` range, before rescaling to the action bounds.
Like the perturbation, the distance is saved with the model.

## Results

Benchmark results against the original paper are pending.

## Comments

- `CAPSPPO` regularizes the mean of the Gaussian policy. Successor observations come from the rollout buffer
  (`CAPSRolloutBuffer`), and pairs separated by an episode reset are excluded from the temporal loss.
- `CAPSSAC` regularizes the squashed mean of the policy, in the normalized `[-1, 1]` action range, so the weights do not
  depend on the action bounds. Successor observations come from the replay buffer. With
  `optimize_memory_usage=True`, the stored successor of a terminal transition is the next reset observation, so a small
  fraction of temporal pairs is approximate. n-step returns are not supported, because the replay buffer then returns
  observations several steps ahead.
- Perturbations act on the observations stored in the buffers, which are normalized when `VecNormalize` is used.
- Default weights follow the paper: $\lambda_T = 0.01, \lambda_S = 0.05$ for PPO and $\lambda_T = 0.1, \lambda_S = 0.5$
  for SAC. Good values depend on the reward scale and on how much smoothness is needed, so they should be tuned per task.
- Gradients flow through both actions of each pair, as in the original implementation.

## Parameters

```{eval-rst}
.. autoclass:: CAPSPPO
  :members:
  :inherited-members:
```

```{eval-rst}
.. autoclass:: CAPSSAC
  :members:
  :inherited-members:
```

```{eval-rst}
.. autoclass:: CAPSRolloutBuffer
  :members:
```

```{eval-rst}
.. autoclass:: CAPSDictRolloutBuffer
  :members:
```

```{eval-rst}
.. autofunction:: gaussian_perturbation
```
