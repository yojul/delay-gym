"""Delays for PettingZoo environments with the Parallel API."""

from copy import deepcopy

from gymnasium.error import ResetNeeded
from pettingzoo.utils import BaseParallelWrapper

from delay_gym.core import Timeline, per_agent


class ParallelDelayWrapper(BaseParallelWrapper):
    """Add constant observation, action and reward delays to each agent of a parallel environment.

    The arguments are those of `DelayWrapper`. Except for `drain`, each one is either a single
    value for all agents or a dictionary with one value per agent.

    Each agent has a private action buffer: its `info` never shows the actions of the others.
    All agents must start and end the episode together. With `drain`, they all continue until the
    slowest one has received its feedback.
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
        super().__init__(env)
        arguments = per_agent(
            env.possible_agents,
            obs_delay=obs_delay,
            action_delay=action_delay,
            reward_delay=reward_delay,
            initial_actions=initial_actions,
            blind_actions=blind_actions,
            initial_obs=initial_obs,
        )
        self.drain = drain
        self.agents = []
        self._timelines = {
            agent: Timeline(env.observation_space(agent), env.action_space(agent), **kwargs)
            for agent, kwargs in arguments.items()
        }
        self._true_state = None
        self._ended = None

    def reset(self, seed=None, options=None):
        """Reset the environment and fill the action buffers."""
        obs, infos = self.env.reset(seed=seed, options=options)
        self.agents = list(self.env.agents)
        self._true_state = {"time": 0, "obs": obs, "reward": None, "info": infos}
        self._ended = None
        received = {a: self._timelines[a].reset(obs[a], infos[a]) for a in self.agents}
        return tuple({a: r[n] for a, r in received.items()} for n in range(2))

    def step(self, actions):
        """Select actions, execute those that are due and return the feedback that arrives."""
        if not self.agents:
            raise ResetNeeded("Call reset() before step()")
        lines = {agent: self._timelines[agent] for agent in self.agents}
        for agent, line in lines.items():
            line.select(actions[agent] if line.action_used else None)
        if self._ended is None:
            self._step_env(lines)
        else:
            for line in lines.values():
                line.wait()
        received = {agent: line.receive() for agent, line in lines.items()}
        obs, rewards, infos = ({a: r[n] for a, r in received.items()} for n in range(3))

        waiting = any(line.is_waiting for line in lines.values())
        if self._ended is None or (self.drain and waiting):
            return obs, rewards, dict.fromkeys(lines, False), dict.fromkeys(lines, False), infos
        for agent, line in lines.items():
            infos[agent]["delay"]["in_transit"] = line.in_transit
        self.agents = []
        return obs, rewards, *self._ended, infos

    def _step_env(self, lines):
        due = {agent: line.due_action() for agent, line in lines.items()}
        obs, rewards, terminated, truncated, infos = self.env.step(due)
        ended = {agent: terminated.get(agent) or truncated.get(agent) for agent in lines}
        if set(obs) != set(lines) or len({bool(e) for e in ended.values()}) > 1:
            raise NotImplementedError("All agents must start and end the episode together")
        done = all(ended.values())
        for agent, line in lines.items():
            line.advance(obs[agent], rewards[agent], infos[agent], done)
        if done:
            self._ended = terminated, truncated
        time = self._true_state["time"] + 1
        self._true_state = {"time": time, "obs": obs, "reward": rewards, "info": infos}

    def true_state(self):
        """The latest time, observations, rewards, infos and global state, without delay.

        `state` is missing if the environment does not define it.
        """
        if self._true_state is None:
            raise ResetNeeded("Call reset() before true_state()")
        result = dict(self._true_state)
        try:
            result["state"] = self.env.state()
        except NotImplementedError:
            pass
        return deepcopy(result)

    def action_history(self, agent):
        """All actions selected so far by `agent`. Entry `t` takes effect at step `t`."""
        return deepcopy(tuple(self._timelines[agent].actions))
