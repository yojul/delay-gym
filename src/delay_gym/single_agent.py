"""Delays for Gymnasium environments."""

from copy import deepcopy

import gymnasium as gym
from gymnasium.error import ResetNeeded

from delay_gym.core import Timeline


class DelayWrapper(gym.Wrapper, gym.utils.RecordConstructorArgs):
    """Add constant observation, action and reward delays to a Gymnasium environment.

    Args:
        env: The environment. Time limits belong inside, as `gym.make` does.
        obs_delay: Steps before the agent receives an observation and its info.
        action_delay: Steps before a selected action takes effect.
        reward_delay: Steps before the agent receives a reward. Same as `obs_delay` by default.
        initial_actions: Actions of steps 0 to `action_delay - 1`, which fill the action buffer
            in `reset`. A sequence or a policy. Zeros by default if the action space has a zero.
        blind_actions: Actions of the next `obs_delay` steps, selected before any observation
            arrives. A sequence or a policy. By default the agent chooses them.
        initial_obs: Observation returned until the first one arrives. Zeros by default, or
            "true" for the first observation of the environment, or any other value.
        drain: Whether to continue after the environment ends until all feedback has arrived.

    In both sequences, entry `t` is the action that takes effect at step `t`. A policy is a
    function `policy(obs, info)` with the same inputs as the agent.
    """

    def __init__(
        self,
        env,
        obs_delay=0,
        action_delay=0,
        reward_delay=None,
        *,
        initial_actions=None,
        blind_actions=None,
        initial_obs=None,
        drain=False,
    ):
        options = {
            "obs_delay": obs_delay,
            "action_delay": action_delay,
            "reward_delay": reward_delay,
            "initial_actions": initial_actions,
            "blind_actions": blind_actions,
            "initial_obs": initial_obs,
        }
        gym.utils.RecordConstructorArgs.__init__(
            self, _disable_deepcopy=True, drain=drain, **options
        )
        gym.Wrapper.__init__(self, env)
        self.drain = drain
        self._timeline = Timeline(env.observation_space, env.action_space, **options)
        self._true_state = None
        self._ended = (False, False)
        self._done = True

    def reset(self, *, seed=None, options=None):
        """Reset the environment and fill the action buffer."""
        obs, info = self.env.reset(seed=seed, options=options)
        self._true_state = {"time": 0, "obs": obs, "reward": None, "info": info}
        self._ended = (False, False)
        self._done = False
        return self._timeline.reset(obs, info)

    def step(self, action):
        """Select an action, execute the one that is due and return the feedback that arrives."""
        if self._done:
            raise ResetNeeded("Call reset() before step()")
        line = self._timeline
        line.select(action)
        if line.end is None:
            obs, reward, *ended, info = self.env.step(line.due_action())
            self._ended = tuple(ended)
            line.advance(obs, reward, info, any(ended))
            self._true_state = {"time": line.time, "obs": obs, "reward": reward, "info": info}
        else:
            line.wait()
        obs, reward, info = line.receive()

        self._done = line.end is not None and not (self.drain and line.is_waiting)
        if not self._done:
            return obs, reward, False, False, info
        info["delay"]["in_transit"] = line.in_transit
        return obs, reward, *self._ended, info

    def true_state(self):
        """The latest time, observation, reward and info of the environment, without delay."""
        if self._true_state is None:
            raise ResetNeeded("Call reset() before true_state()")
        return deepcopy(self._true_state)

    def action_history(self):
        """All actions selected so far. Entry `t` takes effect at step `t`."""
        return deepcopy(tuple(self._timeline.actions))
