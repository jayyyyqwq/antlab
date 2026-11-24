"""Training and evaluation loops."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from antlab.env import ACT_DIM, OBS_DIM, ReachEnv
from antlab.redq import Agent, Config
from antlab.replay import ReplayBuffer

WARMUP_STEPS = 200
BUFFER_SIZE = 20_000
EVAL_SEED = 1_000


@dataclass(frozen=True)
class Run:
    returns: list[float]  # training-episode returns, in order
    agent: Agent
    env_steps: int
    critic_updates: int
    buffer: ReplayBuffer


def evaluate(policy: Callable[[np.ndarray], float], episodes: int = 20) -> float:
    """Mean return on a fixed set of start/target pairs, so numbers are comparable."""
    env = ReachEnv(seed=EVAL_SEED)
    total = 0.0
    for _ in range(episodes):
        obs, done = env.reset(), False
        while not done:
            obs, reward, done = env.step(policy(obs))
            total += reward
    return total / episodes


def random_baseline(episodes: int = 20, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    return evaluate(lambda _o: float(rng.uniform(-1.0, 1.0)), episodes)


def agent_return(agent: Agent, episodes: int = 20) -> float:
    return evaluate(lambda o: float(agent.act(o, explore=False)[0]), episodes)


def train(
    cfg: Config,
    episodes: int,
    seed: int = 0,
    on_episode: Callable[[int, float], None] | None = None,
) -> Run:
    env = ReachEnv(seed=seed)
    agent = Agent(OBS_DIM, ACT_DIM, cfg, seed)
    buffer = ReplayBuffer(BUFFER_SIZE, OBS_DIM, ACT_DIM)
    rng = np.random.default_rng(seed + 1)
    returns: list[float] = []
    steps = updates = 0

    for ep in range(1, episodes + 1):
        obs, done, total = env.reset(), False, 0.0
        while not done:
            if steps < WARMUP_STEPS:
                action = rng.uniform(-1.0, 1.0, ACT_DIM)
            else:
                action = agent.act(obs, explore=True)
            next_obs, reward, done = env.step(float(action[0]))
            # The episode ends on a time limit, not because the task is over, so the next
            # state still has value. Storing done=True would teach a false terminal state.
            buffer.add(obs, action, reward, next_obs, False)
            obs, total, steps = next_obs, total + reward, steps + 1

            if buffer.size >= max(WARMUP_STEPS, cfg.batch_size):
                for _ in range(cfg.utd):
                    agent.update_critics(buffer.sample(cfg.batch_size, rng))
                    updates += 1
                agent.update_actor(buffer.sample(cfg.batch_size, rng))
        returns.append(total)
        if on_episode:
            on_episode(ep, total)
    return Run(returns, agent, steps, updates, buffer)
