import math

import numpy as np
import pytest

from market_maker.config import load_config
from market_maker.evaluation.experiments import interval
from market_maker.evaluation.metrics import sharpe
from market_maker.state.estimator import MarketState
from market_maker.strategy.quoting import QuoteContext, make_strategy
from market_maker.toxicity.model import fit_logistic
from market_maker.toxicity.training import classification_metrics, train

STATE = MarketState(10000.0, 6, 1.0, 0.0, 0.0, 0.0, 0.0, 10.0)


def quote(name, inventory=0, up=0.0, down=0.0):
    cfg = load_config().with_strategy(name)
    return make_strategy(cfg).quote(QuoteContext(STATE, inventory, up, down))


def test_avellaneda_formula():
    q = quote("avellaneda", inventory=20)
    assert q.reservation == pytest.approx(10000 - 2 * 0.1 * 1 * 5)
    half = (0.1 * 5 + 2 / 0.1 * math.log(1 + 0.1 / 0.35)) / 2
    assert q.bid == math.floor(q.reservation - half)
    assert q.ask == math.ceil(q.reservation + half)


@pytest.mark.parametrize("name", ["fixed", "inventory", "avellaneda", "adaptive"])
@pytest.mark.parametrize("inventory", [-100, -50, 0, 50, 100])
def test_quotes_valid_at_all_inventories(name, inventory):
    q = quote(name, inventory)
    assert q.bid_size <= 100 - inventory and q.ask_size <= 100 + inventory
    if q.bid and q.ask:
        assert 0 < q.bid < q.ask
    assert q.explanation


def test_toxicity_withdraws_only_exposing_side():
    q = quote("adaptive", up=0.95)
    assert q.ask is None and q.bid is not None and "withdrawn" in q.explanation
    assert quote("adaptive", inventory=30, up=0.95).ask is not None  # reduces risk


def test_logistic_recovers_signal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 2))
    y = (rng.random(4000) < 1 / (1 + np.exp(-2 * x[:, 0]))).astype(float)
    m = fit_logistic(x, y)
    assert m.weights[0] > 1.5 and abs(m.weights[1]) < 0.2


def test_metrics():
    assert classification_metrics(np.array([0.9, 0.1]), np.array([1.0, 0.0]), 0.5)["roc_auc"] == 1
    assert classification_metrics(np.array([0.5, 0.5]), np.array([1.0, 0.0]), 0.5)["roc_auc"] == 0.5
    assert sharpe(np.ones(1000), 20) is None
    assert interval([1.0, 3.0])["mean"] == 2.0


def test_training_refuses_seed_leakage():
    from dataclasses import replace
    cfg = load_config()
    bad = replace(cfg, toxicity=replace(cfg.toxicity, train_seeds=[11]))
    with pytest.raises(ValueError, match="leakage"):
        train(bad)
