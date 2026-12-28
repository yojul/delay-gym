"""StackHistory and ParallelStackHistory."""

import gymnasium as gym
import numpy as np
import pytest
from drivers import make_wrapper
from gymnasium.utils.env_checker import check_env
from problems import RandomPolicies, RandomProblem
from reference import Delays, run, splits

from delay_gym import DelayWrapper, ParallelStackHistory, StackHistory


@pytest.mark.parametrize("reveal_first", [False, True])
@pytest.mark.parametrize("n_obs, n_actions, pad", [(1, None, 0), (3, 6, None), (2, 0, False)])
@pytest.mark.parametrize("total, parallel", [((3,), False), ((2, 0, 3), True)])
def test_same_input_in_every_split(total, parallel, n_obs, n_actions, pad, reveal_first):
    """Agents and policies that fill the buffer see the padded local history of each step."""
    ids = range(len(total))

    def expected_input(i, t, h):
        size = total[i] if n_actions is None else n_actions
        obs, actions = h.obs[-n_obs:], h.actions[-size:] if size else ()
        first = h.info if reveal_first else 0
        return (
            (first,) * (n_obs - len(obs)) + obs,
            (pad,) * (size - len(actions)) + actions,
            len(obs),
            len(actions),
        )

    def act(i, seed, obs, info):
        delay = info["delay"]
        obs, actions = tuple(int(o) for o in obs["obs"]), obs["actions"]
        seen = obs, actions, delay["valid_obs"], delay["valid_actions"]
        return RandomPolicies(seed, lambda i, t, x: x).act(i, delay["step"], seen)

    for seed in range(8):
        for delays in splits(total):
            expected = run(
                RandomProblem(len(total)),
                RandomPolicies(seed, expected_input),
                delays,
                seed=seed,
                reveal_first=reveal_first,
            )
            policies = {i: lambda obs, info, i=i, seed=seed: act(i, seed, obs, info) for i in ids}
            env = make_wrapper(
                RandomProblem(len(total)),
                delays,
                parallel,
                initial_actions=policies,
                blind_actions=policies if seed % 2 else None,
                initial_obs="true" if reveal_first else None,
            )
            env = (ParallelStackHistory if parallel else StackHistory)(env, n_obs, n_actions, pad)
            for _ in range(2):  # Nothing may remain from the first episode in the second one.
                obs, info = env.reset(options=seed)
                done = False
                while not done:
                    if parallel:
                        actions = {i: act(i, seed, obs[i], info[i]) for i in ids}
                        obs, _, ended, _, info = env.step(actions)
                        done = ended[0]
                    else:
                        obs, _, done, _, info = env.step(act(0, seed, obs, info))
                assert env.unwrapped.episode.trajectory == expected.trajectory


def test_flatten_puts_observations_first():
    env = DelayWrapper(gym.make("Pendulum-v1"), 1, 1, initial_actions=np.array([[0.5]]))
    raw = DelayWrapper(gym.make("Pendulum-v1"), 1, 1, initial_actions=np.array([[0.5]]))
    env = StackHistory(env, n_obs=2, n_actions=3, pad_action=-1, flatten=True)
    assert env.observation_space.shape == (2 * 3 + 3,)
    raw.reset(seed=0)
    obs, info = env.reset(seed=0)
    np.testing.assert_array_equal(obs, [0] * 6 + [-1, -1, 0.5])
    assert (info["delay"]["valid_obs"], info["delay"]["valid_actions"]) == (0, 1)
    first = raw.true_state()["obs"]
    obs, _, _, _, info = env.step(np.array([1.5]))
    np.testing.assert_allclose(obs, [0, 0, 0, *first, -1, 0.5, 1.5])
    assert (info["delay"]["valid_obs"], info["delay"]["valid_actions"]) == (1, 2)
    assert env.observation_space.contains(obs)


def test_changing_the_result_has_no_effect():
    env = StackHistory(DelayWrapper(gym.make("Pendulum-v1"), 1, 1), n_obs=3, n_actions=3)
    other = StackHistory(DelayWrapper(gym.make("Pendulum-v1"), 1, 1), n_obs=3, n_actions=3)
    (obs, _), (expected, _) = env.reset(seed=0), other.reset(seed=0)
    for n in range(6):
        np.testing.assert_equal(obs, expected)
        for array in obs["obs"] + obs["actions"]:
            array[:] = 9
        obs, expected = env.step(np.full(1, n / 10))[0], other.step(np.full(1, n / 10))[0]


def test_invalid_arguments():
    env = DelayWrapper(gym.make("Pendulum-v1"), 1, 1)
    with pytest.raises(TypeError, match="must wrap a DelayWrapper"):
        StackHistory(gym.make("Pendulum-v1"))
    with pytest.raises(TypeError, match="must wrap a ParallelDelayWrapper"):
        ParallelStackHistory(env)
    with pytest.raises(ValueError, match="n_obs"):
        StackHistory(env, n_obs=0)
    with pytest.raises(ValueError, match="needs a pad_action"):
        StackHistory(env, pad_action=None, flatten=True)


@pytest.mark.parametrize("flatten", [False, True])
def test_gymnasium_compatibility(flatten):
    env = StackHistory(DelayWrapper(gym.make("Pendulum-v1").unwrapped, 2, 1), 2, flatten=flatten)
    check_env(env, skip_render_check=True)

    def make():
        env = DelayWrapper(gym.make("CartPole-v1"), 2, 1, initial_actions=[0])
        return StackHistory(env, n_obs=2, flatten=flatten)

    copy = gym.make(make().spec)
    assert copy.observation_space == make().observation_space
    copy.reset(seed=0)
    assert copy.get_wrapper_attr("action_history")() == (0,)
    assert copy.get_wrapper_attr("true_state")()["time"] == 0
    envs = gym.vector.SyncVectorEnv([make] * 3)
    envs.action_space.seed(0)
    envs.reset(seed=0)
    for _ in range(50):
        envs.step(envs.action_space.sample())


def test_total_delay_differs_between_agents():
    """By default each agent gets its own number of actions."""
    env = make_wrapper(RandomProblem(2), Delays((1, 0), (2, 1)), True, initial_actions=[1, 2])
    obs, _ = ParallelStackHistory(env).reset(options=0)
    assert obs[0]["actions"] == (0, 1, 2)
    assert obs[1]["actions"] == (1,)
    env = make_wrapper(RandomProblem(2), Delays((1, 0), (2, 1)), True, initial_actions=[1, 2])
    obs, _ = ParallelStackHistory(env, n_obs={0: 1, 1: 2}, n_actions=1).reset(options=0)
    assert [len(obs[i]["obs"]) for i in (0, 1)] == [1, 2]
    assert [obs[i]["actions"] for i in (0, 1)] == [(2,), (1,)]
