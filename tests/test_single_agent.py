"""Behaviour specific to the Gymnasium wrapper."""

import gymnasium as gym
import numpy as np
import pytest
from drivers import ProblemEnv
from gymnasium.spaces import Box
from gymnasium.utils.env_checker import check_env
from problems import RandomProblem

from delay_gym import DelayWrapper


def test_step_requires_reset():
    env = DelayWrapper(gym.make("CartPole-v1"), obs_delay=1)
    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)
    with pytest.raises(gym.error.ResetNeeded):
        env.true_state()
    env.reset(seed=0)
    while not env.step(0)[2]:
        pass
    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)


def test_reset_clears_the_previous_episode():
    env = DelayWrapper(ProblemEnv(RandomProblem(1)), 2, 1, initial_actions=[0])
    first = env.reset(options=0)
    env.step(1)
    env.step(2)
    assert env.reset(options=0) == first
    assert env.action_history() == (0,)


# Observations, information and copies


class Counter(gym.Env):
    """Reuses one array for all observations and records the actions it executes."""

    observation_space = Box(-1, 100, (1,), np.float32)
    action_space = Box(-1, 1, (1,), np.float32)

    def reset(self, *, seed=None, options=None):
        self.obs, self.info, self.executed = np.full(1, 10, np.float32), {"n": 10}, []
        return self.obs, self.info

    def step(self, action):
        self.executed.append(float(action[0]))
        action[:] = -1
        self.obs += 1
        self.info["n"] += 1
        return self.obs, float(self.obs[0]), False, False, self.info


def test_initial_observation():
    def shown(**kwargs):
        env = DelayWrapper(Counter(), obs_delay=2, **kwargs)
        observations = [env.reset()[0]] + [env.step(np.zeros(1))[0] for _ in range(3)]
        return [float(o[0]) for o in observations]

    assert shown() == [0, 0, 10, 11]
    assert shown(initial_obs=np.array([-1.0])) == [-1, -1, 10, 11]
    assert shown(initial_obs="true") == [10, 10, 10, 11]


def test_changing_arrays_in_place_has_no_effect():
    """Neither the environment nor the agent can alter what is in transit or pending."""
    env = DelayWrapper(Counter(), obs_delay=1, action_delay=2)
    obs, info = env.reset()
    action = np.zeros(1, np.float32)
    for n in range(6):
        action[:] = n / 10
        obs, _, _, _, info = env.step(action)
        assert obs[0] == 10 + n
        assert info["n"] == 10 + n
        obs[:] = -1
        for a in info["delay"]["recent_actions"] + env.action_history():
            a[:] = -1
        env.true_state()["obs"][:] = -1
    assert env.unwrapped.executed == pytest.approx([0, 0, 0, 0.1, 0.2, 0.3])
    history = [float(a[0]) for a in env.action_history()]
    assert history == pytest.approx([0, 0, 0, 0.1, 0.2, 0.3, 0.4, 0.5])


def test_true_state_is_not_delayed():
    env = DelayWrapper(Counter(), obs_delay=3)
    env.reset()
    assert env.true_state() == {"time": 0, "obs": [10], "reward": None, "info": {"n": 10}}
    env.step(np.zeros(1))
    assert env.true_state() == {"time": 1, "obs": [11], "reward": 11, "info": {"n": 11}}


# Arguments


def test_invalid_arguments():
    env = ProblemEnv(RandomProblem(1))
    for delay in (1.0, "1", None):
        with pytest.raises(TypeError, match="obs_delay"):
            DelayWrapper(env, obs_delay=delay)
    for delay in (-1, True):
        with pytest.raises(ValueError, match="action_delay"):
            DelayWrapper(env, action_delay=delay)
    with pytest.raises(ValueError, match="no natural zero action"):
        DelayWrapper(env, action_delay=1)
    with pytest.raises(ValueError, match="initial_actions has 1 actions"):
        DelayWrapper(env, action_delay=2, initial_actions=[0])
    with pytest.raises(ValueError, match="blind_actions has 2 actions"):
        DelayWrapper(env, 2, 1, initial_actions=[0], blind_actions=[0, 0])
    DelayWrapper(env, np.int64(2), np.int64(0))


# Real environments


@pytest.mark.parametrize("drain", [False, True])
def test_gymnasium_compatibility(drain):
    env = DelayWrapper(gym.make("Pendulum-v1").unwrapped, 2, 1, drain=drain)
    check_env(env, skip_render_check=True)

    def make():
        return DelayWrapper(gym.make("CartPole-v1"), 2, 1, initial_actions=[0], drain=drain)

    assert gym.make(make().spec).get_wrapper_attr("drain") == drain
    # Sub-environments end at different times, so feedback is missing in some of them only.
    envs = gym.vector.SyncVectorEnv([make] * 3)
    envs.action_space.seed(0)
    envs.reset(seed=0)
    infos = [envs.step(envs.action_space.sample())[4]["delay"] for _ in range(50)]
    assert any(0 < sum(info.get("_obs_time", [])) < 3 for info in infos)


def test_half_cheetah_policy_transfers():
    """One policy on the latest observation and the last K actions, in every split of K = 3."""
    rng = np.random.default_rng(0)
    weights, bias = rng.normal(size=(6, 17 + 3 * 6)), rng.normal(size=6)

    def policy(obs, info):
        actions = [np.zeros(6)] * 3 + list(info["delay"]["recent_actions"])
        inputs = np.concatenate([obs, *actions[-3:]])
        return np.tanh(weights @ inputs + bias).astype(np.float32)

    def rollout(k_o, k_a, **kwargs):
        env = gym.make("HalfCheetah-v5", max_episode_steps=100)
        env = DelayWrapper(env, k_o, k_a, **kwargs)
        obs, info = env.reset(seed=1)
        trajectory, done = [env.true_state()["obs"]], False
        while not done:
            obs, _, _, done, info = env.step(policy(obs, info))
            assert ("x_velocity" in info) == bool(info["delay"].get("obs_time"))
            trajectory.append(env.true_state()["obs"])
        return np.array(trajectory)

    warm = [rollout(3 - k_a, k_a, initial_actions=policy) for k_a in range(4)]
    zeros = np.zeros((3, 6), np.float32)
    cold = [rollout(3 - k_a, k_a, initial_actions=zeros, blind_actions=zeros) for k_a in range(4)]
    assert len(warm[0]) == 101
    for k_a in range(1, 4):
        np.testing.assert_array_equal(warm[k_a], warm[0])
        np.testing.assert_array_equal(cold[k_a], cold[0])
        # No-ops imposed only by the action buffer give another trajectory.
        assert not np.array_equal(rollout(3 - k_a, k_a), warm[0])
