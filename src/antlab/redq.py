"""Critic-ensemble agent in the style of REDQ (Chen et al., 2021).

Three ideas from the paper are implemented:

1. an **ensemble** of ``n_critics`` Q-networks,
2. a **random subset** of ``subset`` of them, per update, whose minimum forms
   the shared target (this limits over-estimation without a fixed pairing),
3. a high **update-to-data** ratio: ``utd`` critic updates per environment step.

Differences from the paper, on purpose: the actor is deterministic (a
DDPG/TD3-style actor with clipped target noise), not a SAC policy with entropy.
The ensemble and subset-minimum are the part under study here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from antlab.nn import MLP, Adam
from antlab.replay import Batch


@dataclass(frozen=True)
class Config:
    n_critics: int = 5
    subset: int = 2
    utd: int = 5
    gamma: float = 0.97
    tau: float = 0.01
    lr: float = 1e-3
    hidden: int = 64
    batch_size: int = 64
    explore_noise: float = 0.2
    target_noise: float = 0.1
    target_noise_clip: float = 0.3

    def __post_init__(self) -> None:
        if not 1 <= self.subset <= self.n_critics:
            raise ValueError("subset must be between 1 and n_critics")
        if self.utd < 1:
            raise ValueError("utd must be at least 1")


class Agent:
    def __init__(self, obs_dim: int, act_dim: int, cfg: Config, seed: int = 0) -> None:
        self.cfg, self.act_dim = cfg, act_dim
        self.rng = np.random.default_rng(seed)
        h = cfg.hidden
        self.actor = MLP([obs_dim, h, h, act_dim], self.rng, tanh_out=True)
        self.actor_target = MLP([obs_dim, h, h, act_dim], self.rng, tanh_out=True)
        self.actor_target.copy_from(self.actor)
        self.critics = [MLP([obs_dim + act_dim, h, h, 1], self.rng) for _ in range(cfg.n_critics)]
        self.targets = [MLP([obs_dim + act_dim, h, h, 1], self.rng) for _ in range(cfg.n_critics)]
        for c, t in zip(self.critics, self.targets, strict=True):
            t.copy_from(c)
        self.actor_opt = Adam(self.actor.parameters(), cfg.lr)
        self.critic_opts = [Adam(c.parameters(), cfg.lr) for c in self.critics]

    def act(self, obs: np.ndarray, explore: bool) -> np.ndarray:
        a, _ = self.actor.forward(obs[None, :])
        a = a[0]
        if explore:
            a = np.clip(a + self.rng.normal(0.0, self.cfg.explore_noise, a.shape), -1.0, 1.0)
        return a

    def target_value(self, batch: Batch) -> np.ndarray:
        """Bellman target: reward plus discounted minimum over a random critic subset."""
        cfg = self.cfg
        a_next, _ = self.actor_target.forward(batch.next_obs)
        noise = np.clip(
            self.rng.normal(0.0, cfg.target_noise, a_next.shape),
            -cfg.target_noise_clip,
            cfg.target_noise_clip,
        )
        a_next = np.clip(a_next + noise, -1.0, 1.0)
        sa = np.hstack([batch.next_obs, a_next])

        chosen = self.rng.choice(cfg.n_critics, size=cfg.subset, replace=False)
        q_next = np.min([self.targets[i].forward(sa)[0] for i in chosen], axis=0)
        return batch.rew + cfg.gamma * (1.0 - batch.done) * q_next

    def update_critics(self, batch: Batch) -> float:
        """One gradient step on every critic towards the shared target. Returns mean loss."""
        y = self.target_value(batch)
        sa = np.hstack([batch.obs, batch.act])
        losses = []
        for critic, target, opt in zip(self.critics, self.targets, self.critic_opts, strict=True):
            q, cache = critic.forward(sa)
            err = q - y
            losses.append(float(np.mean(err**2)))
            grads, _ = critic.backward(cache, 2.0 * err / len(err))
            opt.step(grads)
            target.polyak_from(critic, self.cfg.tau)
        return float(np.mean(losses))

    def update_actor(self, batch: Batch) -> None:
        """Climb the ensemble-mean Q with respect to the actor's action."""
        a, actor_cache = self.actor.forward(batch.obs)
        sa = np.hstack([batch.obs, a])
        d_action = np.zeros_like(a)
        for critic in self.critics:
            _, cache = critic.forward(sa)
            ones = np.full((len(sa), 1), -1.0 / (len(sa) * len(self.critics)))
            _, d_input = critic.backward(cache, ones)
            d_action += d_input[:, -self.act_dim :]
        grads, _ = self.actor.backward(actor_cache, d_action)
        self.actor_opt.step(grads)
        self.actor_target.polyak_from(self.actor, self.cfg.tau)
