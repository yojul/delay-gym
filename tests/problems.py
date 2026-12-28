"""Small cooperative problems and agents with known answers."""

import zlib

import numpy as np
from reference import Agents


def draw(*key):
    """Random generator determined by `key`, so that randomness is paired across delay splits."""
    return np.random.default_rng(zlib.crc32(repr(key).encode()))


class RandomProblem:
    """Stochastic problem with coupled agents, partial observations and early termination."""

    def __init__(self, n, horizon=8):
        self.n, self.horizon = n, horizon

    def reset(self, seed):
        self.seed, self.t = seed, 0
        self.x = draw("initial", seed).integers(0, 5, self.n)
        return self._obs()

    def _obs(self):
        noise = draw("obs", self.seed, self.t).integers(0, 2, self.n)
        return [int(o) for o in (self.x + np.roll(self.x, 1) + noise) % 5]

    def step(self, actions):
        noise = draw("state", self.seed, self.t).integers(0, 2, self.n)
        self.x = (self.x + np.array(actions) * (1 + np.roll(actions, 1)) + noise) % 5
        self.t += 1
        done = self.t >= self.horizon or bool(self.t >= 4 and self.x[0] == 4)
        return self._obs(), int(self.x.sum()), done


class RandomPolicies(Agents):
    """Stochastic policies that depend on everything `view` keeps of the local history."""

    def __init__(self, seed, view=lambda i, t, h: h):
        self.seed, self.view = seed, view

    def act(self, i, t, history):
        return int(draw("policy", self.seed, i, t, self.view(i, t, history)).integers(0, 3))


class Recorder(RandomPolicies):
    """Keeps the feedback of each agent, and how much of it came before the episode ended."""

    def __init__(self, seed, n):
        super().__init__(seed)
        self.received = [[] for _ in range(n)]

    def receive(self, j, transition):
        self.received[j].append(transition)

    def end_episode(self, in_transit, episode):
        self.on_time = [len(r) for r in self.received]
        for j, transition in in_transit:
            self.receive(j, transition)


class RandomLearner(Agents):
    """Learner whose policy changes with every piece of data it is allowed to use.

    uses[i] is the set of agents whose feedback can change the policy of agent i during an
    episode. Complete past episodes are always available.
    """

    def __init__(self, seed, uses):
        self.seed, self.uses = seed, uses
        self.past, self.data = [], {i: [] for i in uses}

    def receive(self, j, transition):
        for i, sources in self.uses.items():
            if j in sources:
                self.data[i].append((j, transition))

    def act(self, i, t, history):
        key = (self.seed, i, t, history, self.data[i], self.past)
        return int(draw("learner", *key).integers(0, 3))

    def end_episode(self, in_transit, episode):
        self.past.append(episode.trajectory)
        self.data = {i: [] for i in self.uses}


class TablePolicies(Agents):
    """Deterministic policies given by one function per agent."""

    def __init__(self, *functions):
        self.functions = functions

    def act(self, i, t, history):
        return self.functions[i](t, history)


class CountOnes:
    """One agent earns 1 whenever its executed action is 1."""

    n = 1

    def __init__(self, horizon):
        self.horizon = horizon

    def reset(self, seed):
        self.t = 0
        return [0]

    def step(self, actions):
        self.t += 1
        return [0], int(actions[0] == 1), self.t == self.horizon


class HiddenBit:
    """Two steps with a hidden bit x: r_1 = x reveals it, then r_2 = 1 if a_1 = x."""

    n = 1

    def __init__(self, x):
        self.x = x

    def reset(self, seed):
        self.t = 0
        return [0]

    def step(self, actions):
        self.t += 1
        return [0], self.x if self.t == 1 else int(actions[0] == self.x), self.t == 2


class MovingBit:
    """Agent 0 sees a bit x, which then moves to the local state of agent 1.

    The only reward is r_3 = 1 if agent 0 plays 0 at step 1 and x at step 2.
    """

    n = 2

    def __init__(self, x):
        self.x = x

    def reset(self, seed):
        self.t = 0
        return [self.x, None]

    def step(self, actions):
        self.t += 1
        if self.t == 1:
            return [None, self.x], 0, False
        if self.t == 2:
            self.first = actions[0]
            return [None, (self.x, self.first)], 0, False
        return [None, None], int(self.first == 0 and actions[0] == self.x), True


class SharedMistake:
    """Agent 0 is penalized for action 0 at step 0. Agent 1 can learn from it at step 1."""

    n = 2

    def reset(self, seed):
        self.t = 0
        return ["x", "x"]

    def step(self, actions):
        self.t += 1
        reward = -int(actions[0] == 0) if self.t == 1 else int(actions[1] == 1)
        return ["y", "y"], reward, self.t == 2


class QLearning(Agents):
    """Greedy online Q-learning on the latest observation. Agents of a group share a table."""

    def __init__(self, groups, alpha=0.5, gamma=1.0, default_obs="y"):
        tables = {g: {} for g in groups}
        self.q = [tables[g] for g in groups]
        self.alpha, self.gamma, self.default_obs = alpha, gamma, default_obs
        self.last_obs = [None] * len(groups)

    def act(self, i, t, history):
        o = history.obs[-1] if history.obs else self.default_obs
        q = self.q[i]
        return int(q.get((o, 1), 0.0) > q.get((o, 0), 0.0))

    def receive(self, j, transition):
        previous, self.last_obs[j] = self.last_obs[j], transition.obs
        if transition.u == 0:
            return
        q, key = self.q[j], (previous, transition.action)
        target = transition.reward
        if not transition.done:
            target += self.gamma * max(q.get((transition.obs, a), 0.0) for a in (0, 1))
        q[key] = (1 - self.alpha) * q.get(key, 0.0) + self.alpha * target

    def end_episode(self, in_transit, episode):
        for j, transition in in_transit:
            self.receive(j, transition)
