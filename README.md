# AntLab

A NumPy reinforcement-learning lab for critic ensembles and update-to-data ratios.

In a three-seed cart-control comparison, five critics improved mean return by 0.05 over one critic at five times the critic gradient work. The per-seed results below show how small that difference is.

## Quickstart

Run the simulated control task and compare learned behavior with a hand-written controller.

```sh
uv sync --locked
uv run --locked antlab demo
```

Run `bash run.sh` for checks followed by the demo.

[Critic ensemble and target updates](src/antlab/redq.py) · [Gradient and training checks](tests/test_antlab.py)

## Demo output

![Learned policy return alongside random and hand-tuned controller baselines](docs/images/demo.png)

## What it is

A small lab for studying one idea from REDQ (Randomized Ensembled Double
Q-Learning), the method behind learning a walk on a cheap quadruped in
minutes of real time: **make the value estimate more trustworthy by asking
several critics, then update them many times per step of experience.**

Everything is written out: the network, its backward pass, Adam, the replay
buffer, the environment and the agent. The backward pass is checked against
finite differences in the tests.

```mermaid
flowchart TD
    A[Environment step] --> B[(Replay buffer)]
    B --> C[Repeat UTD times]
    C --> D[Sample a batch]
    D --> E[Pick a random subset<br/>of the critic targets]
    E --> F[Target = reward + gamma x<br/>MIN of the subset's Q]
    F --> G[Every critic<br/>regresses to that target]
    G --> H[Polyak-average<br/>target networks]
    H --> C
    C -- after UTD updates --> I[Actor climbs the<br/>MEAN Q of all critics]
    I --> A
```

| Knob | Setting | Role |
|---|---|---|
| `n_critics` | 5 | size of the ensemble |
| `subset` | 2 | critics whose minimum forms the target |
| `utd` | 5 | critic updates per environment step |

## Run it

The task is deliberately small: push a cart to a random target on a line.

```
1600 environment steps, 7005 critic updates per critic
  random policy      -36.59
  learned policy      -4.27
  hand-tuned PD       -4.55   (reference)
  training return: -20.6 (first 10) -> -4.5 (last 10)
```

The learned policy matches the hand-written controller. That makes this task
nearly saturated, which matters for reading the next section.

## Does a high update-to-data ratio help?

```bash
uv run antlab compare --seeds 3
```

```
40 episodes, 3 seeds each; higher (closer to 0) is better

  utd=1: mean   -5.99   per seed: -5.4, -5.7, -6.9
  utd=5: mean   -4.45   per seed: -4.3, -4.3, -4.8
```

Five critic updates per step beat one on every seed, and land at the level of
the hand-written controller. That is the direction the paper reports. Read it
with care:

- the task is easy, so the ceiling is close and the room to differ is small;
- 3 seeds shows a consistent ordering, not a measured effect size;
- this experiment varies update frequency. The paired comparison below varies ensemble size.

## Does adding critics improve return?

Both arms used 40 episodes, 1,600 environment steps, one target critic per sample, and 7,005 updates per critic. Higher return is better.

| Critics | Seed 0 | Seed 1 | Seed 2 | Mean return |
| ---: | ---: | ---: | ---: | ---: |
| 1 | -5.16 | -4.60 | -4.40 | -4.72 |
| 5 | -4.70 | -4.68 | -4.63 | -4.67 |

Five critics improved mean return by about 0.05 and won on one of three seeds. They required five times as many critic gradient updates in total. This small experiment gives little reason to pay that extra cost on the cart task.

```bash
for critics in 1 5; do
  for seed in 0 1 2; do
    uv run --locked antlab train --episodes 40 --utd 5 --subset 1 --critics "$critics" --seed "$seed"
  done
done
```

### A bug worth knowing about

An earlier version of this lab stored the end of each 40-step episode as a
terminal state. The episode ends on a time limit, not because the task is
over, so the next state still has value, and the agent was being taught that it
did not. With that bug, UTD=5 looked *worse* than UTD=1 (-13.8 against -7.8)
and the learned policy only closed 70% of the gap to the reference. Fixing it
reversed the conclusion. A test now checks that no stored transition is marked
terminal. If a result looks like it contradicts a paper, look for a bug first.

## Differences from REDQ, on purpose

- The actor is deterministic (DDPG/TD3 style with clipped target noise), not a
  SAC policy with entropy. The ensemble and the subset minimum are what is
  being studied.
- The environment is a simple cart task, not a robot. Nothing here ran on hardware.
- 3 seeds and 40 episodes: enough to see a trend, not to publish one.

## Limits

- Not a reproduction of the RealAnt result.
- numpy on a CPU is slow: fine for small tasks, not for locomotion.

## Layout

```
src/antlab/nn.py       MLP with backprop, Adam, Polyak averaging
src/antlab/env.py      the reach task and a PD controller for reference
src/antlab/replay.py   ring buffer
src/antlab/redq.py     the ensemble agent
src/antlab/train.py    training loop, evaluation, baselines
src/antlab/cli.py      demo, train, compare
tests/                 15 tests, including gradient checks and the terminal-state check
```

## Credit

Based on the ideas in "Randomized Ensembled Double Q-Learning" (Chen et al.,
2021). The RealAnt project (MIT) applies REDQ to a low-cost quadruped;
`antlab` is a separate from-scratch study and shares no code with it.

[MIT licence](LICENSE)
