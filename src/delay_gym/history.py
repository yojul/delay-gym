"""Fixed-length observation-action histories, identical for all divisions of a total delay."""

from collections import deque
from copy import deepcopy
from numbers import Real

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Dict, Tuple, flatten, flatten_space
from pettingzoo.utils import BaseParallelWrapper

from delay_gym.core import check_count, per_agent
from delay_gym.parallel import ParallelDelayWrapper
from delay_gym.single_agent import DelayWrapper


class Window:
    """The last observations and actions of one agent, padded to a fixed length."""

    def __init__(
        self, timeline, observation_space, action_space, *, n_obs, n_actions, pad_action, flatten
    ):
        self.timeline = timeline
        self.n_obs = check_count("n_obs", n_obs, minimum=1)
        self.n_actions = (
            timeline.total_delay if n_actions is None else check_count("n_actions", n_actions)
        )
        if action_space.shape and isinstance(pad_action, Real) and not isinstance(pad_action, bool):
            pad_action = np.full(action_space.shape, pad_action, action_space.dtype)
        self.pad_action = pad_action

        observations = [observation_space] * self.n_obs
        actions = [action_space] * self.n_actions
        self.flat = Tuple(observations + actions) if flatten else None
        if not flatten:
            self.space = Dict({"obs": Tuple(observations), "actions": Tuple(actions)})
        elif not self.flat.is_np_flattenable:
            raise ValueError(f"flatten=True does not support {observation_space}, {action_space}")
        elif actions and not action_space.contains(pad_action):
            raise ValueError(f"flatten=True needs a pad_action in {action_space}")
        else:
            self.space = flatten_space(self.flat)
        timeline.policy_view = lambda info: self._stack((), info)

    def reset(self, obs, info):
        self.received = deque(maxlen=self.n_obs)
        return self.add(obs, info)

    def add(self, obs, info):
        if "obs_time" in info["delay"]:
            self.received.append(deepcopy(obs))
        return self._stack(self.received, info)

    def _stack(self, received, info):
        actions = self.timeline.actions[-self.n_actions :] if self.n_actions else []
        info["delay"]["valid_obs"] = len(received)
        info["delay"]["valid_actions"] = len(actions)
        obs = [self.timeline.default_obs] * (self.n_obs - len(received)) + list(received)
        actions = [self.pad_action] * (self.n_actions - len(actions)) + actions
        if self.flat is not None:
            return flatten(self.flat, (*obs, *actions))
        return {"obs": deepcopy(tuple(obs)), "actions": deepcopy(tuple(actions))}


class StackHistory(gym.Wrapper, gym.utils.RecordConstructorArgs):
    """Replace the observation of a `DelayWrapper` by the agent's last observations and actions.

    By default this is the augmented state: the last observation received and the last `K` actions,
    where `K` is the total delay. The result is `{"obs": (...), "actions": (...)}`, oldest first.
    `info["delay"]` gives the number of entries that are not padding, `valid_obs` and
    `valid_actions`. A policy given to the `DelayWrapper` receives the same stacked input.

    Args:
        env: The `DelayWrapper`.
        n_obs: Number of observations. Missing ones are the initial observation.
        n_actions: Number of actions, `K` by default.
        pad_action: Stands for missing actions. A number fills the shape of an action. Any other
            value is used as is, even if it is not in the action space.
        flatten: Return a single vector instead, with the observations before the actions.
            Discrete values are one-hot encoded and `pad_action` must be in the action space.
    """

    def __init__(self, env, n_obs=1, n_actions=None, pad_action=0, flatten=False):
        if not isinstance(env, DelayWrapper):
            raise TypeError(f"StackHistory must wrap a DelayWrapper directly, got {env}")
        options = {
            "n_obs": n_obs,
            "n_actions": n_actions,
            "pad_action": pad_action,
            "flatten": flatten,
        }
        gym.utils.RecordConstructorArgs.__init__(self, **options)
        gym.Wrapper.__init__(self, env)
        self._window = Window(env._timeline, env.observation_space, env.action_space, **options)
        self.observation_space = self._window.space

    def reset(self, *, seed=None, options=None):
        """Reset the environment and return the stacked observation."""
        obs, info = self.env.reset(seed=seed, options=options)
        return self._window.reset(obs, info), info

    def step(self, action):
        """Step the environment and return the stacked observation."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._window.add(obs, info), reward, terminated, truncated, info

    def true_state(self):
        """See `DelayWrapper.true_state`."""
        return self.env.true_state()

    def action_history(self):
        """See `DelayWrapper.action_history`."""
        return self.env.action_history()


class ParallelStackHistory(BaseParallelWrapper):
    """`StackHistory` for a `ParallelDelayWrapper`.

    Except for `flatten`, each argument is either a single value for all agents or a dictionary
    with one value per agent.
    """

    def __init__(self, env, n_obs=1, n_actions=None, pad_action=0, flatten=False):
        if not isinstance(env, ParallelDelayWrapper):
            raise TypeError(
                f"ParallelStackHistory must wrap a ParallelDelayWrapper directly, got {env}"
            )
        super().__init__(env)
        arguments = per_agent(
            env.possible_agents, n_obs=n_obs, n_actions=n_actions, pad_action=pad_action
        )
        self._windows = {
            agent: Window(
                env._timelines[agent],
                env.observation_space(agent),
                env.action_space(agent),
                flatten=flatten,
                **kwargs,
            )
            for agent, kwargs in arguments.items()
        }

    def observation_space(self, agent):
        """Space of the stacked observations of `agent`."""
        return self._windows[agent].space

    def reset(self, seed=None, options=None):
        """Reset the environment and return the stacked observations."""
        obs, infos = self.env.reset(seed=seed, options=options)
        return {a: self._windows[a].reset(o, infos[a]) for a, o in obs.items()}, infos

    def step(self, actions):
        """Step the environment and return the stacked observations."""
        obs, rewards, terminated, truncated, infos = self.env.step(actions)
        obs = {a: self._windows[a].add(o, infos[a]) for a, o in obs.items()}
        return obs, rewards, terminated, truncated, infos
