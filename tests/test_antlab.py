import numpy as np
import pytest

from antlab.cli import main
from antlab.env import ReachEnv, pd_controller
from antlab.nn import MLP, Adam
from antlab.redq import Agent, Config
from antlab.replay import ReplayBuffer
from antlab.train import agent_return, evaluate, random_baseline, train


def numeric_grad(f, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        hi = f()
        x[i] = old - eps
        lo = f()
        x[i] = old
        grad[i] = (hi - lo) / (2 * eps)
    return grad


@pytest.mark.parametrize("tanh_out", [False, True])
def test_mlp_gradients_match_finite_differences(tanh_out: bool) -> None:
    rng = np.random.default_rng(0)
    net = MLP([3, 5, 4, 2], rng, tanh_out=tanh_out)
    x = rng.normal(size=(6, 3))
    target = rng.normal(size=(6, 2))

    def loss() -> float:
        out, _ = net.forward(x)
        return float(0.5 * np.sum((out - target) ** 2))

    out, cache = net.forward(x)
    grads, d_x = net.backward(cache, out - target)
    for param, grad in zip(net.parameters(), grads, strict=True):
        assert np.allclose(grad, numeric_grad(loss, param), atol=1e-5)

    def loss_x() -> float:
        o, _ = net.forward(x)
        return float(0.5 * np.sum((o - target) ** 2))

    assert np.allclose(d_x, numeric_grad(loss_x, x), atol=1e-5)


def test_mlp_rejects_bad_sizes_and_polyak_moves_towards_source() -> None:
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        MLP([3], rng)
    a, b = MLP([2, 3, 1], rng), MLP([2, 3, 1], rng)
    before = np.abs(a.weights[0] - b.weights[0]).sum()
    a.polyak_from(b, 0.5)
    assert np.abs(a.weights[0] - b.weights[0]).sum() == pytest.approx(before * 0.5)
    a.copy_from(b)
    assert np.array_equal(a.weights[0], b.weights[0])


def test_adam_minimises_a_quadratic() -> None:
    p = [np.array([5.0, -3.0])]
    opt = Adam(p, lr=0.1)
    for _ in range(300):
        opt.step([2 * p[0]])
    assert np.abs(p[0]).max() < 0.05


def test_env_moves_towards_force_and_respects_limits() -> None:
    env = ReachEnv(seed=0)
    env.reset()
    env.pos, env.vel, env.target = 0.0, 0.0, 1.0
    obs, reward, _ = env.step(1.0)
    assert obs[1] > 0 and reward < 0
    for _ in range(200):
        env.step(1.0)
    assert env.pos <= ReachEnv.LIMIT


def test_env_episode_length_and_determinism() -> None:
    def run(seed: int) -> list[float]:
        env = ReachEnv(seed=seed, horizon=7)
        env.reset()
        rewards, done = [], False
        while not done:
            _, r, done = env.step(0.3)
            rewards.append(r)
        return rewards

    assert len(run(1)) == 7 and run(1) == run(1) and run(1) != run(2)


def test_pd_controller_is_much_better_than_random() -> None:
    assert evaluate(pd_controller) > random_baseline() + 10


def test_replay_buffer_wraps_and_samples() -> None:
    buf = ReplayBuffer(4, 2, 1)
    for i in range(6):
        buf.add(np.full(2, i), np.array([i]), float(i), np.full(2, i + 1), i == 5)
    assert buf.size == 4
    assert set(buf.obs[:, 0]) == {2.0, 3.0, 4.0, 5.0}
    batch = buf.sample(8, np.random.default_rng(0))
    assert batch.obs.shape == (8, 2) and batch.rew.shape == (8, 1)
    with pytest.raises(ValueError):
        ReplayBuffer(3, 2, 1).sample(1, np.random.default_rng(0))


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        Config(n_critics=2, subset=3)
    with pytest.raises(ValueError):
        Config(utd=0)


def test_target_uses_the_minimum_of_the_chosen_subset() -> None:
    cfg = Config(n_critics=3, subset=3, target_noise=0.0)
    agent = Agent(3, 1, cfg, seed=0)
    buf = ReplayBuffer(16, 3, 1)
    rng = np.random.default_rng(0)
    for _ in range(16):
        buf.add(rng.normal(size=3), rng.uniform(-1, 1, 1), 0.0, rng.normal(size=3), False)
    batch = buf.sample(8, rng)

    a_next, _ = agent.actor_target.forward(batch.next_obs)
    sa = np.hstack([batch.next_obs, np.clip(a_next, -1, 1)])
    expected = cfg.gamma * np.min([t.forward(sa)[0] for t in agent.targets], axis=0)
    assert np.allclose(agent.target_value(batch), expected)


def test_critic_update_reduces_loss_on_a_fixed_batch() -> None:
    cfg = Config(target_noise=0.0)
    agent = Agent(3, 1, cfg, seed=0)
    buf = ReplayBuffer(64, 3, 1)
    rng = np.random.default_rng(0)
    for _ in range(64):
        buf.add(rng.normal(size=3), rng.uniform(-1, 1, 1), -1.0, rng.normal(size=3), True)
    batch = buf.sample(64, rng)
    first = agent.update_critics(batch)
    for _ in range(100):
        last = agent.update_critics(batch)
    assert last < first * 0.5


def test_training_beats_a_random_policy() -> None:
    run = train(Config(), episodes=40, seed=0)
    assert run.env_steps == 40 * 40
    assert agent_return(run.agent) > random_baseline() + 5


def test_cli_compare_runs(capsys) -> None:
    assert main(["compare", "--episodes", "6", "--seeds", "1"]) == 0
    out = capsys.readouterr().out
    assert "utd=1" in out and "utd=5" in out


def test_cli_train_runs(capsys) -> None:
    assert main(["train", "--episodes", "6", "--critics", "3", "--subset", "2", "--utd", "1"]) == 0
    assert "random policy" in capsys.readouterr().out


def test_time_limit_ends_are_not_stored_as_terminal_states() -> None:
    run = train(Config(utd=1), episodes=6, seed=0)
    assert run.buffer.size == 6 * 40
    assert run.buffer.done[: run.buffer.size].sum() == 0
