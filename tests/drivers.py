"""Run the problems through the wrappers, with the same interface as `reference.run`."""

from functools import partial

import gymnasium as gym
from gymnasium.spaces import Discrete
from pettingzoo import ParallelEnv
from reference import Episode, History, Transition

from delay_gym import DelayWrapper, ParallelDelayWrapper


class ProblemEnv(gym.Env):
    """One-agent problem as a Gymnasium environment. It records what it executes."""

    observation_space = Discrete(5)
    action_space = Discrete(3)

    def __init__(self, problem):
        self.problem = problem

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        (obs,) = self.problem.reset(options)
        self.episode = Episode(obs=[(obs,)])
        return obs, {"generated_at": 0}

    def step(self, action):
        (obs,), reward, done = self.problem.step((action,))
        self.episode.actions.append((action,))
        self.episode.obs.append((obs,))
        self.episode.rewards.append(reward)
        return obs, reward, done, False, {"generated_at": len(self.episode.actions)}


class ProblemParallelEnv(ParallelEnv):
    """Problem as a PettingZoo environment, with agents 0, 1, ... It records what it executes."""

    def __init__(self, problem):
        self.metadata = {"name": "problem"}
        self.problem = problem
        self.possible_agents = list(range(problem.n))

    def observation_space(self, agent):
        return ProblemEnv.observation_space

    def action_space(self, agent):
        return ProblemEnv.action_space

    def reset(self, seed=None, options=None):
        self.agents = list(self.possible_agents)
        obs = tuple(self.problem.reset(seed if options is None else options))
        self.episode = Episode(obs=[obs])
        return dict(enumerate(obs)), {i: {"generated_at": 0, "agent": i} for i in self.agents}

    def step(self, actions):
        joint = tuple(actions[i] for i in self.agents)
        obs, reward, done = self.problem.step(joint)
        self.episode.actions.append(joint)
        self.episode.obs.append(tuple(obs))
        self.episode.rewards.append(reward)
        ids = self.agents
        infos = {i: {"generated_at": len(self.episode.actions), "agent": i} for i in ids}
        if done:
            self.agents = []
        return (
            dict(enumerate(obs)),
            dict.fromkeys(ids, reward),
            dict.fromkeys(ids, done),
            dict.fromkeys(ids, False),
            infos,
        )


class OneAgent:
    """Gives a wrapped Gymnasium environment the interface of a parallel one with agent 0."""

    def __init__(self, env):
        self.env, self.unwrapped = env, env.unwrapped

    def reset(self, options):
        return tuple({0: x} for x in self.env.reset(options=options))

    def step(self, actions):
        return tuple({0: x} for x in self.env.step(actions[0]))

    def action_history(self, agent):
        return self.env.action_history()


def make_wrapper(problem, delays, parallel, **kwargs):
    """The delay wrapper of `problem`, with per-agent arguments given as tuples."""
    k_r = delays.reward or [None] * problem.n
    if parallel:
        delays = [dict(enumerate(k)) for k in (delays.obs, delays.action, k_r)]
        return ParallelDelayWrapper(ProblemParallelEnv(problem), *delays, **kwargs)
    kwargs = {k: v[0] if isinstance(v, dict) else v for k, v in kwargs.items()}
    return DelayWrapper(ProblemEnv(problem), delays.obs[0], delays.action[0], k_r[0], **kwargs)


def run_wrapper(
    problem,
    agents,
    delays,
    *,
    parallel,
    seed=0,
    initial_actions=None,
    blind_actions=None,
    reveal_first=False,
):
    """Same as `reference.run`, but the agents only use what the wrapper gives them."""
    ids = range(problem.n)
    histories, times = {}, {}
    shown, seen_obs, seen_rewards = ([[] for _ in ids] for _ in range(3))

    def decide(i, obs, info):
        delay, actions = info["delay"], env.action_history(i)
        t, k_a, k = delay["step"], delays.action[i], delays.total[i]
        assert t == len(actions)
        assert delay["recent_actions"] == actions[max(0, t - k) :]
        assert delay["pending_actions"] == actions[delay.get("time", 0) :]
        assert delay["action_used"] == (blind_actions is None or not k_a <= t < k)
        shown[i].append(obs)
        first = shown[i][0] if reveal_first else None
        assert obs == (seen_obs[i][-1] if seen_obs[i] else first if reveal_first else 0)
        histories[i, t] = History(first, tuple(seen_obs[i]), actions, tuple(seen_rewards[i]))
        times[i, t] = delay.get("time")
        return agents.act(i, t, histories[i, t]) if delay["action_used"] else "ignored"

    def transition(i, u, obs, reward):
        action = env.action_history(i)[u - 1] if u else None
        return i, Transition(u, action, obs, reward, done and u == len(episode.actions))

    def collect(i, obs, reward, info):
        u = info["delay"].get("obs_time")
        assert info.get("generated_at") == u
        assert info.get("agent", i) == i
        if "reward_time" in info["delay"]:
            seen_rewards[i].append(reward)
        else:
            assert not reward
            reward = None
        if u is None:
            return []
        seen_obs[i].append(obs)
        return [transition(i, u, obs, reward)]

    env = make_wrapper(
        problem,
        delays,
        parallel,
        initial_actions=(
            {i: partial(decide, i) for i in ids} if initial_actions is None else initial_actions
        ),
        blind_actions=blind_actions,
        initial_obs="true" if reveal_first else None,
    )
    env = env if parallel else OneAgent(env)
    done = False
    obs, infos = env.reset(options=seed)
    episode = env.unwrapped.episode
    arrived = [z for i in ids for z in collect(i, obs[i], 0, infos[i])]
    while not done:
        for z in arrived:
            agents.receive(*z)
        actions = {i: decide(i, obs[i], infos[i]) for i in ids}
        obs, rewards, ended, _, infos = env.step(actions)
        done = ended[0]
        assert all(ended[i] == done for i in ids)
        arrived = [z for i in ids for z in collect(i, obs[i], rewards[i], infos[i])]
    rest = [(i, u, infos[i]["delay"]["in_transit"]) for i in ids for u in range(len(episode.obs))]
    rest = [(i, u, r["obs"][u], r["rewards"].get(u)) for i, u, r in rest if u in r["obs"]]
    rest.sort(key=lambda x: (x[1] + delays.obs[x[0]], x[0]))
    agents.end_episode(arrived + [transition(*x) for x in rest], episode)
    episode.histories, episode.decision_times = histories, times
    return episode
