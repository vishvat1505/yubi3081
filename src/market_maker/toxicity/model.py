"""Directional toxicity: probability of an adverse mid-price move over a horizon.

One logistic regression serves both sides: features are expressed relative to a
direction, so P(down) is the model applied to the mirrored features.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..state.estimator import MarketState

FEATURES = ("flow", "obi", "ret_short", "ret_long", "volatility", "spread", "intensity")


def features(state: MarketState, direction: int) -> list[float]:
    return [
        direction * state.flow,
        direction * state.obi,
        direction * state.ret_short,
        direction * state.ret_long,
        math.log1p(state.volatility),
        math.log1p(state.spread),
        math.log1p(state.intensity),
    ]


class ToxicityModel(Protocol):
    def predict(self, state: MarketState) -> tuple[float, float]:
        """Return (p_up, p_down). p_up threatens our ask, p_down threatens our bid."""
        ...


class RuleModel:
    """Transparent baseline: logistic squash of flow and momentum."""

    def predict(self, state: MarketState) -> tuple[float, float]:
        score = 2.0 * state.flow + 0.8 * state.ret_short
        return _sigmoid(score - 1.5), _sigmoid(-score - 1.5)


@dataclass(frozen=True)
class LogisticModel:
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float

    def predict(self, state: MarketState) -> tuple[float, float]:
        up, down = (self._one(features(state, d)) for d in (1, -1))
        return up, down

    def predict_matrix(self, x: np.ndarray) -> np.ndarray:
        z = (x - np.array(self.mean)) / np.array(self.scale) @ np.array(self.weights) + self.bias
        return np.asarray(1 / (1 + np.exp(-np.clip(z, -30, 30))))

    def _one(self, x: list[float]) -> float:
        # Plain Python: faster than numpy for seven features on the hot path.
        z = self.bias
        for value, mean, scale, weight in zip(x, self.mean, self.scale, self.weights, strict=True):
            z += (value - mean) / scale * weight
        return _sigmoid(z)


def _sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1.0) -> LogisticModel:
    """L2-regularised logistic regression by Newton's method (deterministic)."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-9] = 1.0
    design = np.column_stack([(x - mean) / scale, np.ones(len(x))])
    beta = np.zeros(design.shape[1])
    penalty = np.eye(len(beta)) * l2
    penalty[-1, -1] = 0.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(design @ beta, -30, 30)))
        gradient = design.T @ (p - y) + penalty @ beta
        hessian = (design * (p * (1 - p))[:, None]).T @ design + penalty
        step = np.linalg.solve(hessian + 1e-9 * np.eye(len(beta)), gradient)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return LogisticModel(
        tuple(map(float, mean)), tuple(map(float, scale)),
        tuple(map(float, beta[:-1])), float(beta[-1]),
    )
