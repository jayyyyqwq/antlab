"""A small multi-layer perceptron with hand-written backprop, and Adam."""

from __future__ import annotations

import numpy as np

Cache = tuple[list[np.ndarray], list[np.ndarray]]


class MLP:
    """ReLU hidden layers; the output is linear or tanh."""

    def __init__(self, sizes: list[int], rng: np.random.Generator, tanh_out: bool = False) -> None:
        if len(sizes) < 2:
            raise ValueError("need at least an input and an output size")
        self.tanh_out = tanh_out
        self.weights = [
            rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_out))
            for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True)
        ]
        self.biases = [np.zeros(n_out) for n_out in sizes[1:]]

    def parameters(self) -> list[np.ndarray]:
        """Flat list [W0, b0, W1, b1, ...]; the arrays are the live parameters."""
        return [p for pair in zip(self.weights, self.biases, strict=True) for p in pair]

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, Cache]:
        inputs, pre = [x], []
        h = x
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            z = h @ w + b
            pre.append(z)
            h = (np.tanh(z) if self.tanh_out else z) if i == last else np.maximum(z, 0.0)
            inputs.append(h)
        return h, (inputs, pre)

    def backward(self, cache: Cache, d_out: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """Gradients for ``parameters()`` and the gradient with respect to the input."""
        inputs, pre = cache
        last = len(self.weights) - 1
        grads: list[np.ndarray] = []
        d_h = d_out
        for i in range(last, -1, -1):
            if i == last:
                d_z = d_h * (1.0 - inputs[i + 1] ** 2) if self.tanh_out else d_h
            else:
                d_z = d_h * (pre[i] > 0.0)
            grads = [inputs[i].T @ d_z, d_z.sum(axis=0), *grads]
            d_h = d_z @ self.weights[i].T
        return grads, d_h

    def copy_from(self, other: MLP) -> None:
        for mine, theirs in zip(self.parameters(), other.parameters(), strict=True):
            mine[...] = theirs

    def polyak_from(self, other: MLP, tau: float) -> None:
        """Move towards ``other`` by a fraction ``tau``."""
        for mine, theirs in zip(self.parameters(), other.parameters(), strict=True):
            mine *= 1.0 - tau
            mine += tau * theirs


class Adam:
    def __init__(
        self, params: list[np.ndarray], lr: float, betas: tuple[float, float] = (0.9, 0.999)
    ) -> None:
        self.params, self.lr, self.betas = params, lr, betas
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray]) -> None:
        self.t += 1
        b1, b2 = self.betas
        for p, g, m, v in zip(self.params, grads, self.m, self.v, strict=True):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            m_hat = m / (1 - b1**self.t)
            v_hat = v / (1 - b2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
