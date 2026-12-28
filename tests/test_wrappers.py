"""Both delay wrappers must reproduce the reference simulator exactly."""

import pytest
from drivers import make_wrapper, run_wrapper
from problems import QLearning, RandomLearner, RandomProblem, Recorder, SharedMistake
from reference import Delays, run, splits

SEEDS = range(8)
PRESCRIBED = [2, 1, 0, 1]
NO_OPS = [0, 0]


@pytest.mark.parametrize("reveal_first", [False, True])
@pytest.mark.parametrize("blind_actions", [None, PRESCRIBED])
@pytest.mark.parametrize("initial_actions", [None, PRESCRIBED])
@pytest.mark.parametrize(
    "total, parallel",
    [
        ((0,), False),
        ((1,), False),
        ((4,), False),
        ((3,), True),
        ((3, 2), True),
        ((0, 4), True),
        ((2, 0, 1), True),
    ],
)
def test_matches_reference(total, parallel, initial_actions, blind_actions, reveal_first):
    """Same trajectories, information, decision times and feedback."""
    options = {
        "initial_actions": initial_actions,
        "blind_actions": blind_actions,
        "reveal_first": reveal_first,
    }
    n = len(total)
    for delays in splits(total):
        for seed in SEEDS:
            expected_agents, agents = Recorder(seed, n), Recorder(seed, n)
            expected = run(RandomProblem(n), expected_agents, delays, seed=seed, **options)
            episode = run_wrapper(
                RandomProblem(n), agents, delays, parallel=parallel, seed=seed, **options
            )
            if initial_actions is not None:  # The agents take no part in these decisions.
                for i, k_a in enumerate(delays.action):
                    for t in range(k_a):
                        del expected.histories[i, t], expected.decision_times[i, t]
            assert episode == expected
            assert agents.received == expected_agents.received
            assert agents.on_time == expected_agents.on_time


@pytest.mark.parametrize("k_r", range(4))
@pytest.mark.parametrize("k_o, k_a", [(0, 0), (0, 2), (1, 1), (2, 0), (2, 2)])
def test_reward_delay_matches_reference(k_o, k_a, k_r):
    single = Delays((k_o,), (k_a,), (k_r,))
    several = Delays((k_o, 1, 0), (k_a, 0, 2), (k_r, 2, 0))
    for delays, parallel in [(single, False), (several, True)]:
        n = len(delays.obs)
        for seed in SEEDS:
            expected = run(RandomProblem(n), Recorder(seed, n), delays, seed=seed)
            episode = run_wrapper(
                RandomProblem(n), Recorder(seed, n), delays, parallel=parallel, seed=seed
            )
            assert episode == expected


@pytest.mark.parametrize(
    "uses",
    [
        pytest.param({0: {0}}, id="single-agent"),
        pytest.param({0: {0}, 1: {1}}, id="independent"),
        pytest.param({0: {0, 1}, 1: {0, 1}}, id="shared"),
    ],
)
def test_online_learning_matches_reference(uses):
    """Learners see the same data at the same decisions, so training is identical."""
    n = len(uses)
    for delays in splits((2, 3)[:n]):
        for seed in SEEDS:
            expected, learner = RandomLearner(seed, uses), RandomLearner(seed, uses)
            for e in range(3):
                run(RandomProblem(n), expected, delays, seed=(seed, e))
                run_wrapper(RandomProblem(n), learner, delays, parallel=n > 1, seed=(seed, e))
            assert learner.past == expected.past


@pytest.mark.parametrize(
    "groups, od_return, ad_return", [((0, 0), 0, -1), ((0, 1), -1, -1)], ids=["shared", "separate"]
)
def test_online_q_learning(groups, od_return, ad_return):
    """A shared table lets agent 1 learn from agent 0 in time under OD, but not under AD."""
    for delays, expected in [
        (Delays((0, 1), (0, 0)), od_return),
        (Delays((0, 0), (0, 1)), ad_return),
    ]:
        episode = run_wrapper(
            SharedMistake(),
            QLearning(groups),
            delays,
            parallel=True,
            initial_actions=NO_OPS,
            blind_actions=NO_OPS,
        )
        assert sum(episode.rewards) == expected


@pytest.mark.parametrize(
    "delays, parallel",
    [
        (Delays((0,), (2,), (0,)), False),
        (Delays((3,), (0,), (3,)), False),
        (Delays((1,), (1,), (3,)), False),
        (Delays((3,), (1,), (0,)), False),
        (Delays((9,), (0,), (9,)), False),
        (Delays((3, 0), (0, 2), (3, 0)), True),
        (Delays((0, 1, 2), (1, 0, 2), (4, 0, 2)), True),
    ],
)
def test_drain_delivers_everything(delays, parallel):
    """Draining gives through `step` what the default mode hands over in the last info."""
    n = len(delays.obs)
    for seed in SEEDS:
        streams = []
        for drain in (False, True):
            env = make_wrapper(
                RandomProblem(n), delays, parallel, initial_actions=PRESCRIBED, drain=drain
            )
            streams.append(collect_stream(env, delays, parallel, drain, seed))
        assert streams[0] == streams[1]


def collect_stream(env, delays, parallel, drain, seed):
    """All feedback of each agent by generation time, in order of arrival."""
    ids = range(len(delays.obs))
    episode_env = env.unwrapped

    def as_dict(x):
        return x if parallel else {0: x}

    stream = {i: {"obs": {}, "infos": {}, "rewards": {}} for i in ids}
    used = {i: [] for i in ids}
    obs, infos = map(as_dict, env.reset(options=seed))
    rewards, done, steps = {}, False, 0
    while True:
        delay = {i: infos[i].pop("delay") for i in ids}
        for i in ids:
            used[i].append(delay[i]["action_used"])
            if "obs_time" in delay[i]:
                stream[i]["obs"][delay[i]["obs_time"]] = obs[i]
                stream[i]["infos"][delay[i]["obs_time"]] = infos[i]
            if "reward_time" in delay[i]:
                stream[i]["rewards"][delay[i]["reward_time"]] = rewards[i]
        if done:
            break
        assert not any("in_transit" in delay[i] for i in ids)
        if parallel:
            assert env.agents == list(ids)
        # Actions are not needed once the environment has ended.
        actions = {i: (steps + i) % 3 for i in ids if used[i][-1]}
        obs, rewards, ended, _, infos = map(
            as_dict, env.step(actions if parallel else actions.get(0))
        )
        done = ended[0]
        assert all(ended[i] == done for i in ids)
        steps += 1

    episode = episode_env.episode
    horizon = len(episode.actions)
    assert steps == horizon + (max(delays.obs + delays.reward) if drain else 0)
    if parallel:
        assert env.agents == []
    for i in ids:
        assert used[i] == [n < horizon for n in range(steps + 1)]
        history = env.action_history(i) if parallel else env.action_history()
        assert len(history) == horizon + delays.action[i]
        assert delay[i]["pending_actions"] == history[horizon:]
        rest = delay[i]["in_transit"]
        assert not (drain and any(rest.values()))
        stream[i] = {key: stream[i][key] | rest[key] for key in rest}
        assert list(stream[i]["obs"].items()) == [(u, o[i]) for u, o in enumerate(episode.obs)]
        assert list(stream[i]["rewards"].items()) == list(enumerate(episode.rewards, start=1))
        assert [info["generated_at"] for info in stream[i]["infos"].values()] == list(
            range(horizon + 1)
        )
    return stream
