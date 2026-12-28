"""Timing of one agent. The wrappers use one `Timeline` per agent."""

from copy import deepcopy
from operator import index

from gymnasium.spaces import Box
from gymnasium.wrappers.utils import create_zero_array


class Timeline:
    """Decisions and feedback of one agent, following the timing rules of the README."""

    def __init__(
        self,
        observation_space,
        action_space,
        *,
        obs_delay,
        action_delay,
        reward_delay=None,
        initial_actions=None,
        blind_actions=None,
        initial_obs=None,
    ):
        self.obs_delay = check_count("obs_delay", obs_delay)
        self.action_delay = check_count("action_delay", action_delay)
        self.reward_delay = (
            self.obs_delay if reward_delay is None else check_count("reward_delay", reward_delay)
        )
        self.total_delay = self.obs_delay + self.action_delay

        if initial_actions is None and self.action_delay > 0:
            initial_actions = [_zero_action(action_space)] * self.action_delay
        self.initial_actions = initial_actions
        self.blind_actions = blind_actions
        if self.action_delay > 0:
            _check_length("initial_actions", initial_actions, self.action_delay)
        if self.obs_delay > 0:
            _check_length("blind_actions", blind_actions, self.total_delay)

        self.reveal_first = isinstance(initial_obs, str) and initial_obs == "true"
        self.initial_obs = (
            create_zero_array(observation_space) if initial_obs is None else initial_obs
        )
        # Set by the history wrappers, so that policies receive the same input as the agent.
        self.policy_view = None

    def reset(self, obs, info):
        """Start an episode, fill the action buffer and return the feedback of time 0."""
        self.time = None  # None until the action buffer is full
        self.end = None  # Time at which the environment ended
        self.actions = []  # actions[t] takes effect at step t
        self.in_transit = {"obs": {}, "infos": {}, "rewards": {}}  # Keyed by generation time
        self.default_obs = deepcopy(obs if self.reveal_first else self.initial_obs)
        self.latest_obs = self.default_obs
        self._send(0, obs, info)
        for t in range(self.action_delay):
            self.actions.append(self._prescribed(self.initial_actions, t))
        self.time = 0
        obs, _, info = self.receive()
        return obs, info

    @property
    def action_used(self):
        """Whether the agent chooses the next action."""
        return self.end is None and not self._is_blind_prescribed()

    def select(self, action):
        """Add the action that takes effect `action_delay` steps from now to the buffer.

        `action` is ignored if it is prescribed or if the environment has ended.
        """
        if self.end is not None:
            return
        if not self.action_used:
            action = self._prescribed(self.blind_actions, len(self.actions))
        self.actions.append(deepcopy(action))

    def due_action(self):
        """The action that takes effect now."""
        return deepcopy(self.actions[self.time])

    def advance(self, obs, reward, info, ended):
        """Move to the next time, with the feedback that the environment has just generated."""
        self.time += 1
        self._send(self.time, obs, info)
        self.in_transit["rewards"][self.time] = deepcopy(reward)
        if ended:
            self.end = self.time

    def wait(self):
        """Move to the next time after the environment has ended."""
        self.time += 1

    def receive(self):
        """Return the observation, reward and info that reach the agent now."""
        obs_time = self.time - self.obs_delay
        reward_time = self.time - self.reward_delay
        delay = {"time": self.time, **self._decision_info()}
        info, reward = {}, 0.0
        if obs_time in self.in_transit["obs"]:
            self.latest_obs = self.in_transit["obs"].pop(obs_time)
            info = self.in_transit["infos"].pop(obs_time)
            delay["obs_time"] = obs_time
        if reward_time in self.in_transit["rewards"]:
            reward = self.in_transit["rewards"].pop(reward_time)
            delay["reward_time"] = reward_time
        info["delay"] = delay
        return deepcopy(self.latest_obs), reward, info

    @property
    def is_waiting(self):
        """Whether some feedback has not reached the agent yet."""
        return any(self.in_transit.values())

    def _send(self, time, obs, info):
        self.in_transit["obs"][time] = deepcopy(obs)
        self.in_transit["infos"][time] = deepcopy(info)

    def _is_blind_prescribed(self):
        return self.blind_actions is not None and len(self.actions) < self.total_delay

    def _prescribed(self, rule, t):
        if callable(rule):
            info = {"delay": {**self._decision_info(), "action_used": True}}
            obs = deepcopy(self.default_obs) if self.policy_view is None else self.policy_view(info)
            action = rule(obs, info)
        else:
            action = rule[t]
        return deepcopy(action)

    def _decision_info(self):
        """What the agent knows about its next decision and its own actions."""
        step = len(self.actions)
        executed = 0 if self.time is None else self.time if self.end is None else self.end
        recent = deepcopy(tuple(self.actions[max(0, step - self.total_delay) :]))
        return {
            "step": step,
            "action_used": self.action_used,
            "recent_actions": recent,
            "pending_actions": recent[len(recent) - (step - executed) :],
        }


def per_agent(agents, **arguments):
    """Arguments of each agent. A dictionary has one value per agent, others apply to all."""
    result = {agent: {} for agent in agents}
    for name, values in arguments.items():
        if not isinstance(values, dict):
            values = dict.fromkeys(agents, values)
        elif set(values) != set(agents):
            raise ValueError(
                f"The dictionary {name} must have one entry per agent {list(agents)}, "
                f"got {list(values)}"
            )
        for agent in agents:
            result[agent][name] = values[agent]
    return result


def check_count(name, value, minimum=0):
    """Return `value` as an integer, or raise if it is not one or is too small."""
    try:
        count = index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None
    if count < minimum or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer of at least {minimum}, got {value!r}")
    return count


def _zero_action(space):
    if isinstance(space, Box):
        zero = create_zero_array(space)
        if not zero.any():
            return zero
    raise ValueError(
        f"initial_actions is required with an action delay: {space} has no natural zero action"
    )


def _check_length(name, actions, steps):
    if actions is not None and not callable(actions) and len(actions) < steps:
        raise ValueError(
            f"{name} has {len(actions)} actions but must cover steps 0 to {steps - 1}. "
            "Entry t is the action that takes effect at step t."
        )
