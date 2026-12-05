"""Dataset generation, labelling and out-of-sample evaluation of toxicity models."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import Config
from ..market.exchange import Exchange
from ..market.paths import generate_path
from ..state.estimator import MarketState, StateEstimator
from .model import FEATURES, LogisticModel, RuleModel, features, fit_logistic

TRAIN_SCENARIOS = ("normal", "toxic_flow", "volatility_shock")


def collect(cfg: Config, scenario: str, seed: int) -> tuple[list[MarketState], np.ndarray]:
    """Observe a market without any agent in it; return states and mids."""
    steps = cfg.toxicity.train_steps
    sc = cfg.scenarios[scenario]
    exchange = Exchange(generate_path(cfg, sc, seed, steps), sc, seed)
    estimator = StateEstimator()
    states: list[MarketState] = []
    mids = np.empty(steps)
    volume = signed = 0
    for step in range(steps):
        exchange.refresh_liquidity(step)
        snap = exchange.snapshot(volume, signed)
        assert snap is not None
        states.append(estimator.update(snap))
        mids[step] = snap.mid
        exchange.run_order_flow()
        volume, signed = exchange.flow_totals()
    return states, mids


def dataset(cfg: Config, seeds: list[int]) -> tuple[np.ndarray, np.ndarray, list[MarketState]]:
    horizon, threshold = cfg.toxicity.horizon, cfg.toxicity.threshold_ticks
    x: list[list[float]] = []
    y: list[bool] = []
    up_states: list[MarketState] = []
    for seed in seeds:
        for scenario in TRAIN_SCENARIOS:
            states, mids = collect(cfg, scenario, seed)
            # Rows whose label window would leave the episode are dropped (no leakage
            # across episodes or into held-out seeds).
            for t in range(20, len(states) - horizon):
                move = mids[t + horizon] - mids[t]
                for direction in (1, -1):
                    x.append(features(states[t], direction))
                    y.append(direction * move >= threshold)
                up_states.append(states[t])
    return np.array(x), np.array(y, dtype=float), up_states


def classification_metrics(p: np.ndarray, y: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = p >= threshold
    tp = int(np.sum(pred & (y == 1)))
    precision = tp / int(pred.sum()) if pred.sum() else None
    recall = tp / int(y.sum()) if y.sum() else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
    order = np.argsort(p, kind="mergesort")
    _, inverse, counts = np.unique(p[order], return_inverse=True, return_counts=True)
    ranks = np.empty(len(p))
    ranks[order] = (np.cumsum(counts) - (counts - 1) / 2)[inverse]  # tie-averaged
    pos, neg = y.sum(), len(y) - y.sum()
    auc = (ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg) if pos and neg else None
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": None if auc is None else float(auc),
        "brier": float(np.mean((p - y) ** 2)),
        "flagged_fraction": float(pred.mean()),
    }


def calibration(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    out = []
    index = np.minimum((p * bins).astype(int), bins - 1)
    for b in range(bins):
        mask = index == b
        if mask.any():
            out.append({"bin": b / bins, "predicted": float(p[mask].mean()),
                        "observed": float(y[mask].mean()), "count": int(mask.sum())})
    return out


def train(cfg: Config) -> tuple[LogisticModel, dict[str, Any]]:
    overlap = set(cfg.toxicity.train_seeds) & (
        set(cfg.toxicity.test_seeds) | set(cfg.evaluation.seeds)
    )
    if overlap:
        raise ValueError(f"data leakage: seeds {sorted(overlap)} used for training and testing")
    x, y, _ = dataset(cfg, cfg.toxicity.train_seeds)
    model = fit_logistic(x, y)
    tx, ty, states = dataset(cfg, cfg.toxicity.test_seeds)
    p = model.predict_matrix(tx)
    rule = RuleModel()
    rule_p = np.array([v for s in states for v in rule.predict(s)])
    threshold = cfg.strategy.toxicity_threshold
    base = float(y.mean())
    report = {
        "train_rows": len(y),
        "test_rows": len(ty),
        "positive_rate_test": float(ty.mean()),
        "brier_constant_baseline": float(np.mean((base - ty) ** 2)),
        "weights": dict(zip(FEATURES, model.weights, strict=True)),
        "bias": model.bias,
        "logistic": {f"at_{t}": classification_metrics(p, ty, t) for t in (0.3, 0.5, threshold)},
        "rule_baseline": {
            f"at_{t}": classification_metrics(rule_p, ty, t) for t in (0.3, 0.5, threshold)
        },
        "calibration": calibration(p, ty),
    }
    return model, report
