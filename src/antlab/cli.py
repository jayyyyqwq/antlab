"""Command line: ``antlab demo`` and ``antlab train``."""

from __future__ import annotations

import argparse

import numpy as np

from antlab.env import pd_controller
from antlab.redq import Config
from antlab.train import agent_return, evaluate, random_baseline, train

CHECKPOINT = 10


def report(cfg: Config, episodes: int, seed: int) -> None:
    print(
        f"{cfg.n_critics} critics, minimum over a random {cfg.subset}, "
        f"{cfg.utd} critic updates per environment step, {episodes} episodes\n"
    )

    def progress(ep: int, _total: float) -> None:
        if ep % CHECKPOINT == 0:
            print(f"  episode {ep:>3}", flush=True)

    run = train(cfg, episodes, seed, progress)
    learned = agent_return(run.agent)
    floor = random_baseline()
    ceiling = evaluate(pd_controller)
    print(f"\n{run.env_steps} environment steps, {run.critic_updates} critic updates per critic")
    print(f"  random policy      {floor:7.2f}")
    print(f"  learned policy     {learned:7.2f}")
    print(f"  hand-tuned PD      {ceiling:7.2f}   (reference)")
    closed = (learned - floor) / (ceiling - floor)
    print(f"  the agent closed {closed:.0%} of the gap between random and the PD controller")
    first, last = np.mean(run.returns[:CHECKPOINT]), np.mean(run.returns[-CHECKPOINT:])
    print(f"  training return: {first:.1f} (first {CHECKPOINT}) -> {last:.1f} (last {CHECKPOINT})")


def compare(episodes: int, seeds: int) -> None:
    """Final return after training with 1 vs 5 critic updates per environment step."""
    print(f"{episodes} episodes, {seeds} seeds each; higher (closer to 0) is better\n")
    for utd in (1, 5):
        scores = [
            agent_return(train(Config(utd=utd), episodes, seed).agent) for seed in range(seeds)
        ]
        spread = ", ".join(f"{s:.1f}" for s in scores)
        print(f"  utd={utd}: mean {np.mean(scores):7.2f}   per seed: {spread}")
    print(f"\n  random policy {random_baseline():.1f}, PD controller {evaluate(pd_controller):.1f}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="antlab", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="train with the default settings")
    c = sub.add_parser("compare", help="update-to-data ratio 1 vs 5 over several seeds")
    c.add_argument("--episodes", type=int, default=40)
    c.add_argument("--seeds", type=int, default=3)
    t = sub.add_parser("train", help="train with your own settings")
    t.add_argument("--episodes", type=int, default=40)
    t.add_argument("--critics", type=int, default=5)
    t.add_argument("--subset", type=int, default=2)
    t.add_argument("--utd", type=int, default=5, help="critic updates per environment step")
    t.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        report(Config(), episodes=40, seed=0)
    elif args.command == "compare":
        compare(args.episodes, args.seeds)
    else:
        cfg = Config(n_critics=args.critics, subset=args.subset, utd=args.utd)
        report(cfg, args.episodes, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
