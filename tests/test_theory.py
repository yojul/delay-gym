"""Properties that constant delays must satisfy, checked on the reference simulator."""

from itertools import combinations, product

import pytest
from problems import (
    CountOnes,
    HiddenBit,
    MovingBit,
    QLearning,
    RandomLearner,
    RandomPolicies,
    RandomProblem,
    Recorder,
    SharedMistake,
    TablePolicies,
)
from reference import Delays, run, splits

SEEDS = range(20)
TOTALS = [(0,), (3,), (3, 2), (0, 4), (2, 0, 1)]
NO_OPS = [0] * 5


# Information available for each action


@pytest.mark.parametrize("reveal_first", [False, True])
@pytest.mark.parametrize("total", TOTALS)
def test_local_history(total, reveal_first):
    """The action of step t is chosen from o_0..o_{t-K}, r_1..r_{t-K} and a_0..a_{t-1}."""
    for delays, seed in product(splits(total), SEEDS):
        problem = RandomProblem(len(total))
        ep = run(problem, RandomPolicies(seed), delays, seed=seed, reveal_first=reveal_first)
        for i, k in enumerate(total):
            for t in range(len(ep.actions)):
                h = ep.histories[i, t]
                assert h.info == (ep.obs[0][i] if reveal_first else None)
                assert h.obs == tuple(o[i] for o in ep.obs[: max(0, t - k + 1)])
                assert h.rewards == tuple(ep.rewards[: max(0, t - k)])
                assert h.actions == tuple(a[i] for a in ep.actions[:t])
                time = ep.decision_times[i, t]
                assert time == (t - delays.action[i] if t >= delays.action[i] else None)


@pytest.mark.parametrize("total", TOTALS)
def test_feedback_arrives_once_in_order(total):
    """Feedback of time u arrives at u + k_o. The rest is handed over when the episode ends."""
    for delays, seed in product(splits(total), SEEDS):
        agents = Recorder(seed, len(total))
        ep = run(RandomProblem(len(total)), agents, delays, seed=seed)
        horizon = len(ep.actions)
        for j, k_o in enumerate(delays.obs):
            received = agents.received[j]
            assert agents.on_time[j] == max(0, horizon - k_o)
            assert [z.u for z in received] == list(range(horizon + 1))
            assert [z.obs for z in received] == [o[j] for o in ep.obs]
            assert [z.reward for z in received[1:]] == ep.rewards
            assert [z.action for z in received[1:]] == [a[j] for a in ep.actions]
            assert [z.done for z in received] == [False] * horizon + [True]


# Fixed policies


def latest_observation(total):
    return lambda i, t, h: h.obs[-1:]


def augmented_state(total):
    return lambda i, t, h: (h.obs[-1:], h.actions[-total[i] :] if total[i] else ())


def full_history(total):
    return lambda i, t, h: h


@pytest.mark.parametrize("view", [full_history, augmented_state, latest_observation])
@pytest.mark.parametrize("prescribed", [None, NO_OPS, [2, 1, 0, 1]])
@pytest.mark.parametrize("total", TOTALS)
def test_fixed_policies_transfer(total, prescribed, view):
    """With matched first actions, all splits execute the same trajectory."""
    for seed in SEEDS:
        policies = RandomPolicies(seed, view(total))
        episodes = [
            run(
                RandomProblem(len(total)),
                policies,
                delays,
                seed=seed,
                initial_actions=prescribed,
                blind_actions=prescribed,
            )
            for delays in splits(total)
        ]
        assert all(ep.trajectory == episodes[0].trajectory for ep in episodes)


def test_first_actions_must_match():
    """No-ops imposed only by the action buffer cost k_a rewards. Imposing them in OD agrees."""
    always_one = TablePolicies(lambda t, h: 1)

    def total_reward(delays, **kwargs):
        return sum(run(CountOnes(5), always_one, delays, **kwargs).rewards)

    od, ad = Delays((2,), (0,)), Delays((0,), (2,))
    assert total_reward(od) == 5
    assert total_reward(ad, initial_actions=NO_OPS) == 3
    assert total_reward(od, blind_actions=NO_OPS) == 3
    assert total_reward(ad) == 5  # the agent fills its own buffer


def best_return(problem, functions, delays, **kwargs):
    """Best expected return over the given policies when x is 0 or 1 with probability 1/2."""
    return max(
        sum(sum(run(problem(x), TablePolicies(*f), delays, **kwargs).rewards) for x in (0, 1)) / 2
        for f in functions
    )


def tables(keys):
    """All functions from `keys` to {0, 1}."""
    return [dict(zip(keys, values)) for values in product((0, 1), repeat=len(keys))]


@pytest.mark.parametrize("delays", list(splits((1, 0))))
def test_augmented_state_can_lose_return(delays):
    """With coupled transitions, the augmented state reaches 1/2 where the full history gets 1."""

    def policies(view):
        """All policies of agent 0 that see `view` of its history at steps 1 and 2."""
        inputs = [(1, view((x,), (0,))) for x in (0, 1)]
        inputs += [(2, view((x, None), (0, a))) for x, a in product((0, 1), repeat=2)]
        for table in tables(list(dict.fromkeys(inputs))):

            def agent_0(t, h, table=table):
                # Under action delays, the last selected actions are never executed.
                return table[t, view(h.obs, h.actions)] if t in (1, 2) else 0

            yield agent_0, lambda t, h: 0

    def full(obs, actions):
        return obs, actions

    def augmented(obs, actions):
        return obs[-1], actions[-1]

    no_ops = {"initial_actions": NO_OPS, "blind_actions": NO_OPS}
    assert best_return(MovingBit, policies(full), delays, **no_ops) == 1
    assert best_return(MovingBit, policies(augmented), delays, **no_ops) == 0.5


# Rewards


def test_immediate_rewards_break_equivalence():
    """Rewards released before the observations help under OD only."""
    policies = [
        (lambda t, h, table=table: table[h.rewards] if t == 1 else 0,)
        for table in tables([(), (0,), (1,)])
    ]

    def second_reward(k_o, k_a, k_r):
        # The first reward is x, with mean 1/2 whatever the policy.
        return best_return(HiddenBit, policies, Delays((k_o,), (k_a,), (k_r,))) - 0.5

    assert second_reward(1, 0, k_r=0) == 1
    assert second_reward(0, 1, k_r=0) == 0.5
    assert second_reward(1, 0, k_r=1) == 0.5


# Learning


def learn(delays, seed, uses, episodes=3):
    learner = RandomLearner(seed, uses)
    for e in range(episodes):
        run(RandomProblem(len(uses)), learner, delays, seed=(seed, e))
    return learner.past


@pytest.mark.parametrize(
    "uses",
    [
        pytest.param({0: {}, 1: {}, 2: {}}, id="between-episodes"),
        pytest.param({0: {0}, 1: {1}, 2: {2}}, id="independent"),
    ],
)
def test_learning_without_sharing_is_equivalent(uses):
    for seed in SEEDS:
        runs = [learn(delays, seed, uses) for delays in splits((2, 1, 1))]
        assert all(r == runs[0] for r in runs)


@pytest.mark.parametrize(
    "uses",
    [
        pytest.param({0: {0, 1}, 1: {0, 1}, 2: {2}}, id="shared-by-0-and-1"),
        pytest.param({0: {0, 1}, 1: {1}, 2: {2}}, id="0-uses-1"),
        pytest.param({0: {0, 1, 2}, 1: {0, 1, 2}, 2: {0, 1, 2}}, id="shared-by-all"),
    ],
)
def test_online_sharing_depends_on_lags(uses):
    """Training agrees exactly when every lag k_o[j] + k_a[i] from data to decision agrees."""

    def lags(delays):
        return {(i, j): delays.obs[j] + delays.action[i] for i in uses for j in uses[i]}

    runs = {delays: [learn(delays, seed, uses) for seed in SEEDS] for delays in splits((2, 1, 1))}
    same_lags = [lags(a) == lags(b) for a, b in combinations(runs, 2)]
    assert any(same_lags) and not all(same_lags)
    for (a, b), same in zip(combinations(runs, 2), same_lags, strict=True):
        assert (runs[a] == runs[b]) == same, (a, b)


@pytest.mark.parametrize(
    "groups, od_return, ad_return", [((0, 0), 0, -1), ((0, 1), -1, -1)], ids=["shared", "separate"]
)
def test_online_q_learning(groups, od_return, ad_return):
    """A shared table lets agent 1 learn from agent 0 in time under OD, but not under AD."""

    def first_return(delays):
        learner = QLearning(groups)
        return sum(
            run(
                SharedMistake(), learner, delays, initial_actions=NO_OPS, blind_actions=NO_OPS
            ).rewards
        )

    assert first_return(Delays((0, 1), (0, 0))) == od_return
    assert first_return(Delays((0, 0), (0, 1))) == ad_return
