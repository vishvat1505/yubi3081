from dataclasses import replace

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from market_maker.common.types import MICRO
from market_maker.config import STRATEGIES, load_config
from market_maker.engine import run_session
from market_maker.toxicity.model import RuleModel

BASE = load_config()


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10**6), scenario=st.sampled_from(sorted(BASE.scenarios)),
       strategy=st.sampled_from(STRATEGIES), limit=st.integers(5, 100),
       latency=st.integers(0, 5), duplicates=st.floats(0, 1))
def test_invariants_on_random_workloads(seed, scenario, strategy, limit, latency, duplicates):
    cfg = replace(BASE.with_strategy(strategy),
                  simulation=replace(BASE.simulation, duration=200),
                  risk=replace(BASE.risk, max_inventory=limit,
                               max_order_quantity=min(limit, 10)))
    sc = replace(BASE.scenarios[scenario], cancel_latency=latency, duplicate_prob=duplicates)
    result = run_session(cfg, RuleModel(), sc, seed)
    fills = result.fills
    assert len({f.report.exec_id for f in fills}) == len(fills)  # zero double fills
    inventory, cash = 0, round(cfg.simulation.initial_balance / 0.01) * MICRO
    for f in fills:
        inventory += f.report.side.sign * f.report.quantity
        cash -= f.report.side.sign * f.report.quantity * f.report.price * MICRO + f.fee
        assert abs(inventory) <= limit  # after EVERY fill
    assert (inventory, cash) == (result.agent.account.inventory, result.agent.account.cash)
    for order in result.agent.oms.orders.values():
        assert 0 <= order.filled <= order.quantity <= cfg.risk.max_order_quantity
    for d in result.decisions:
        if d.sent_bid is not None and d.sent_ask is not None:
            assert 0 < d.sent_bid < d.sent_ask
        if d.status != "QUOTING":
            assert d.sent_bid is None and d.sent_ask is None
