"""A tiny continuous-control task: push a cart to a target."""

from __future__ import annotations

import numpy as np

OBS_DIM = 3
ACT_DIM = 1


class ReachEnv:
    """A cart on a line. Observation: position, velocity, distance to target.
    Action: a force in [-1, 1]. Reward: minus the distance, minus a small effort
    cost. The episode is fixed-length, so there is no terminal state."""

    DT = 0.1
    FORCE = 3.0
    DRAG = 0.5
    LIMIT = 2.0
    EFFORT = 0.01

    def __init__(self, seed: int = 0, horizon: int = 40) -> None:
        self.rng = np.random.default_rng(seed)
        self.horizon = horizon
        self.pos = self.vel = self.target = 0.0
        self.t = 0

    def reset(self) -> np.ndarray:
        self.pos = float(self.rng.uniform(-1.0, 1.0))
        self.target = float(self.rng.uniform(-1.0, 1.0))
        self.vel, self.t = 0.0, 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        return np.array([self.pos, self.vel, self.target - self.pos])

    def step(self, action: float) -> tuple[np.ndarray, float, bool]:
        a = float(np.clip(action, -1.0, 1.0))
        self.vel += (self.FORCE * a - self.DRAG * self.vel) * self.DT
        self.pos = float(np.clip(self.pos + self.vel * self.DT, -self.LIMIT, self.LIMIT))
        self.t += 1
        reward = -abs(self.target - self.pos) - self.EFFORT * a * a
        return self._obs(), reward, self.t >= self.horizon


def pd_controller(obs: np.ndarray) -> float:
    """A hand-written controller, used as a ceiling to compare learning against."""
    return float(np.clip(2.0 * obs[2] - 1.0 * obs[1], -1.0, 1.0))
