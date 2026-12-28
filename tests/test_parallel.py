"""Behaviour specific to the PettingZoo wrapper."""

import numpy as np
import pytest
from drivers import ProblemParallelEnv
from gymnasium.error import ResetNeeded
from pettingzoo.test import parallel_api_test
from problems import RandomProblem

from delay_gym import ParallelDelayWrapper, ParallelStackHistory


def problem_env(n=2):
    return ProblemParallelEnv(RandomProblem(n))


@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("drain", [False, True])
def test_pettingzoo_api(drain, stacked):
    env = ParallelDelayWrapper(
        problem_env(3), {0: 2, 1: 0, 2: 1}, 1, initial_actions=[0], drain=drain
    )
    parallel_api_test(ParallelStackHistory(env) if stacked else env, num_cycles=200)


def test_arguments_per_agent():
    env = ParallelDelayWrapper(
        problem_env(),
        1,
        {0: 2, 1: 0},
        initial_actions={0: [1, 2], 1: None},
        initial_obs={0: 3, 1: 4},
    )
    obs, infos = env.reset(seed=0)
    assert obs == {0: 3, 1: 4}
    assert [infos[i]["delay"]["step"] for i in (0, 1)] == [2, 0]
    assert env.action_history(0) == (1, 2)
    assert env.action_history(1) == ()
    with pytest.raises(ValueError, match="obs_delay must have one entry per agent"):
        ParallelDelayWrapper(problem_env(), {0: 1})
    with pytest.raises(ValueError, match="action_delay must have one entry per agent"):
        ParallelDelayWrapper(problem_env(), 0, {0: 1, 1: 1, 2: 1})


def test_step_requires_reset():
    env = ParallelDelayWrapper(problem_env(), 1)
    with pytest.raises(ResetNeeded):
        env.step({0: 0, 1: 0})
    with pytest.raises(ResetNeeded):
        env.true_state()
    env.reset(seed=0)
    while env.agents:
        env.step({0: 0, 1: 0})
    with pytest.raises(ResetNeeded):
        env.step({0: 0, 1: 0})


def test_missing_action_is_an_error():
    env = ParallelDelayWrapper(problem_env(), 1)
    env.reset(seed=0)
    with pytest.raises(KeyError):
        env.step({0: 0})


def test_true_state_is_not_delayed():
    env = ParallelDelayWrapper(problem_env(), 3)
    env.reset(seed=0)
    env.step({0: 1, 1: 2})
    episode = env.unwrapped.episode
    truth = env.true_state()
    assert truth["time"] == 1
    assert truth["obs"] == dict(enumerate(episode.obs[1]))
    assert truth["reward"] == dict.fromkeys((0, 1), episode.rewards[0])
    assert "state" not in truth  # This environment does not define it.
    env.unwrapped.state = lambda: np.array([7.0])
    assert env.true_state()["state"] == [7.0]
    env.true_state()["obs"][0] = "changed"
    assert env.true_state()["obs"] == dict(enumerate(episode.obs[1]))


def test_agents_must_end_together():
    class OneEndsFirst(ProblemParallelEnv):
        def step(self, actions):
            obs, rewards, _, truncated, infos = super().step(actions)
            return obs, rewards, {0: True, 1: False}, truncated, infos

    env = ParallelDelayWrapper(OneEndsFirst(RandomProblem(2)), 1)
    env.reset(seed=0)
    with pytest.raises(NotImplementedError, match="end the episode together"):
        env.step({0: 0, 1: 0})


@pytest.mark.parametrize(
    "partition, total",
    [
        (None, {"agent_0": 2}),
        ("2x3", {"agent_0": 3, "agent_1": 1}),
        ("6x1", dict(zip([f"agent_{i}" for i in range(6)], (2, 0, 1, 1, 0, 2), strict=True))),
    ],
)
def test_multi_agent_half_cheetah_policy_transfers(partition, total):
    """One joint policy on the augmented states gives the same trajectory in different splits."""
    mamujoco_v1 = pytest.importorskip("gymnasium_robotics").mamujoco_v1
    rng = np.random.default_rng(0)
    weights = {}

    def policy(agent, obs, info):
        if agent not in weights:
            size = env.action_space(agent).shape[0]
            weights[agent] = rng.normal(size=(size, len(obs))), rng.normal(size=size)
        w, b = weights[agent]
        return np.tanh(w @ obs + b).astype(np.float32)

    def rollout(share):
        nonlocal env
        k_a = {agent: round(k * share) for agent, k in total.items()}
        k_o = {agent: k - k_a[agent] for agent, k in total.items()}
        env = mamujoco_v1.parallel_env("HalfCheetah", partition, max_episode_steps=50)
        policies = {a: lambda obs, info, a=a: policy(a, obs, info) for a in total}
        env = ParallelDelayWrapper(env, k_o, k_a, initial_actions=policies)
        env = ParallelStackHistory(env, flatten=True)
        obs, infos = env.reset(seed=1)
        states = [env.true_state()["state"]]
        while env.agents:
            assert all(env.observation_space(a).contains(o) for a, o in obs.items())
            obs, _, _, _, infos = env.step({a: policy(a, obs[a], infos[a]) for a in env.agents})
            states.append(env.true_state()["state"])
        return np.array(states)

    env = None
    pure_od, mixed, pure_ad = (rollout(share) for share in (0, 0.5, 1))
    assert len(pure_od) == 51
    np.testing.assert_array_equal(mixed, pure_od)
    np.testing.assert_array_equal(pure_ad, pure_od)
