# delay-gym

Constant observation, action and reward delays for [Gymnasium](https://gymnasium.farama.org)
environments and the [PettingZoo](https://pettingzoo.farama.org) Parallel API. Each agent can have
its own delays. No deep learning framework is required.

> **Status:** in development. The interface may still change.

## Installation

```bash
pip install delay-gym
```

Python 3.11 or later is required.

## Usage

### One agent

```python
import gymnasium as gym

from delay_gym import DelayWrapper

env = DelayWrapper(gym.make("HalfCheetah-v5"), obs_delay=2, action_delay=1)
obs, info = env.reset(seed=0)
done = False
while not done:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

| Argument | Meaning | Default |
|---|---|---|
| `obs_delay` | Delay `k_o` of observations, and of the environment's own `info` | 0 |
| `action_delay` | Delay `k_a` of actions | 0 |
| `reward_delay` | Delay `k_r` of rewards | `obs_delay` |
| `initial_actions` | Who chooses the [first actions](#first-actions), steps `0` to `k_a - 1` | zeros |
| `blind_actions` | Who chooses the next `k_o` actions | the agent |
| `initial_obs` | Observation shown until the first one arrives: a value, or `"true"` for `o_0` | zeros |
| `drain` | Whether to continue until all feedback [has arrived](#end-of-an-episode) | `False` |

The agent sees only the last observation it received. `info["delay"]` describes the rest of what it
knows:

| Entry | Meaning |
|---|---|
| `time` | Current time. Missing while the action buffer is being filled |
| `step` | Step at which the next action takes effect |
| `action_used` | `False` if the next action will be ignored, because it is prescribed or the environment has ended |
| `obs_time`, `reward_time` | When the observation and the reward that just arrived were generated. Missing if none arrived |
| `recent_actions` | The agent's last `k_o + k_a` actions |
| `pending_actions` | Those that have not been executed yet |
| `in_transit` | Only when the episode ends: `obs`, `infos` and `rewards` not yet delivered, by generation time |

- `env.action_history()` returns all the actions of the episode. Entry `t` takes effect at step `t`.
- `env.true_state()` returns the latest time, observation, reward and `info` without delay. Using it
  to act or learn during an episode gives the agent information that the delays should withhold.

Put time limits inside the wrapper, as `gym.make` does. `terminated` and `truncated` are not delayed.

### Several agents

`ParallelDelayWrapper` takes the same arguments. Except for `drain`, each one is either one value for
all agents or a dictionary with one value per agent.

```python
from gymnasium_robotics import mamujoco_v1

from delay_gym import ParallelDelayWrapper

env = ParallelDelayWrapper(
    mamujoco_v1.parallel_env("HalfCheetah", "2x3"),
    obs_delay={"agent_0": 2, "agent_1": 0},
    action_delay=1,
)
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}
    obs, rewards, terminated, truncated, infos = env.step(actions)
```

- Action buffers are private. `infos[agent]` never shows the actions of another agent.
- `env.action_history(agent)` returns the actions of one agent.
- `env.true_state()` also contains the global `state`, if the environment defines it. `env.state()`
  is not delayed either.
- All agents must start and end the episode together. Otherwise `step()` raises
  `NotImplementedError`.

### Observation-action histories

`StackHistory` and `ParallelStackHistory` replace the last observation by a fixed-length history. The
policy then receives the same input for every division of the total delay `K = k_o + k_a`.

```python
from delay_gym import ParallelStackHistory

env = ParallelStackHistory(env)  # Last observation and last K actions of each agent
obs, infos = env.reset(seed=0)
print(obs["agent_0"])  # {"obs": (o,), "actions": (a, a, a)}, oldest first
```

| Argument | Meaning | Default |
|---|---|---|
| `n_obs` | Number of observations | 1 |
| `n_actions` | Number of actions | `K` |
| `pad_action` | Stands for the actions missing at the start. A number fills the shape of an action. Any other value, such as `None`, is used as is | 0 |
| `flatten` | Return a single vector, observations first. `pad_action` must then be a valid action | `False` |

Observations missing at the start are the initial observation. `info["delay"]` contains
`valid_obs` and `valid_actions`, the number of entries that are not padding. Policies given as
`initial_actions` or `blind_actions` receive the same stacked input as the agent.

At the end of an episode, `in_transit` contains the original observations, not stacked ones.

## Timing rules

Agent `i` has three constant delays, given as non-negative integers: `k_o` for observations, `k_a`
for actions and `k_r` for rewards. By default `k_r = k_o`, so each reward arrives together with the
observation that follows it.

Time starts at 0. The environment generates the observation `o_0`. The joint action `a_t` takes
effect at step `t` and generates the reward `r_{t+1}` and the observation `o_{t+1}`. At each time
`s`, in this order:

1. **Receive.** Agent `i` receives the observation `o_{s - k_o}` and the reward `r_{s - k_r}`, if
   they exist. There is no reward `r_0`.
2. **Decide.** Agent `i` selects the action that takes effect at step `s + k_a`. It joins the
   agent's private first-in, first-out buffer.
3. **Execute.** The actions scheduled for step `s` are applied together.

`reset()` performs the first *Receive*. `step(action)` performs *Decide*, *Execute* and the next
*Receive*.

With total delay `K = k_o + k_a`, the action of step `t` is therefore always selected from the
observations up to `o_{t-K}` and the agent's own actions up to `a_{t-1}`. Dividing `K` differently
between `k_o` and `k_a` changes when the action is selected, not what the agent knows.

Example with `K = 2`, for the action that takes effect at step 5:

| `k_o` | `k_a` | Selected at time | Latest observation | Own actions since then |
|:---:|:---:|:---:|:---:|:---:|
| 2 | 0 | 5 | `o_3` | `a_3`, `a_4`, both executed |
| 1 | 1 | 4 | `o_3` | `a_3` executed, `a_4` pending |
| 0 | 2 | 3 | `o_3` | `a_3`, `a_4`, both pending |

### First actions

The first `K` actions are selected before any observation arrives.

- **Steps `0` to `k_a - 1`** must be in the action buffer before the episode starts. They come from
  `initial_actions`. The default is zero, which requires a continuous action space that contains it.
- **Steps `k_a` to `K - 1`** are selected during the episode, without an observation. By default the
  agent chooses them. With `blind_actions`, they are prescribed and the agent's choice is ignored.

Both arguments accept a sequence or a policy:

- In a **sequence**, entry `t` is the action of step `t`. The same sequence of `K` actions can
  therefore be given to both arguments, whatever the division of `K`.
- A **policy** is a function `policy(obs, info)` with the same inputs as the agent. It is called once
  per action and does not see `o_0`, unless `initial_obs="true"`.

Two divisions of the same `K` give the same trajectories only if these first actions follow the same
rule in both. For example, an action buffer filled with no-ops matches a pure observation delay only
if the first `K` actions are also no-ops there.

Before the first observation arrives, the agent sees a default observation, zero unless specified.
With `initial_obs="true"`, the agent sees its own `o_0` from the start instead, including when the
action buffer is filled.

### End of an episode

The episode ends for all agents at the step where the environment ends. Actions still pending are
never executed. Feedback still in transit is not lost. There are two modes:

- **Immediate (default).** The episode ends at once and the remaining feedback is handed over in the
  final `info`, under `in_transit`. The rewards returned by `step()` do not include it.
- **Drain** (`drain=True`). `step()` keeps returning delayed feedback until everything has arrived, and ignores the
  actions it is given. The rewards returned by `step()` then sum to the full return.

## Development

```bash
uv run pytest
uv run ruff check
uv run ruff format --check
```

`tests/reference.py` is a direct implementation of the rules above, independent of the wrappers.
`tests/test_theory.py` checks on it when different divisions of the same total delay are equivalent.
`tests/test_wrappers.py` checks that the wrappers give the same results as this reference.

To release a version, update it in `pyproject.toml`, run `uv lock`, commit, then push the matching tag,
for example `v0.1.0`. GitHub Actions tests, builds and publishes it to PyPI.

## License

MIT
