from dataclasses import replace

import pytest

from market_maker.config import load_config
from market_maker.engine import run_session
from market_maker.evaluation.metrics import summarize
from market_maker.market.paths import parse_csv

NAMES = sorted(load_config().scenarios)


@pytest.mark.parametrize("name", NAMES)
def test_every_scenario_respects_limits(cfg, model, name):
    s = summarize(run_session(cfg, model, cfg.scenarios[name], 999))
    assert s["max_abs_inventory"] <= cfg.risk.max_inventory


def test_data_faults_are_detected_and_stale_data_stops_quoting(cfg, model):
    r = run_session(cfg, model, replace(cfg.scenarios["combined"]), 5)
    assert r.agent.feed_rejects["invalid"] and r.agent.feed_rejects["duplicate_or_old"]
    assert r.stale_steps > 0
    assert all(d.sent_bid is None for d in r.decisions if d.status == "STALE")


def test_duplicate_reports_are_ignored(cfg, model):
    r = run_session(cfg, model, cfg.scenarios["execution_stress"], 3)
    assert r.agent.oms.duplicates_ignored > 0


def test_kill_switch_stops_new_orders(cfg, model):
    tight = replace(cfg.with_strategy("fixed"), risk=replace(cfg.risk, max_loss=1.0))
    r = run_session(tight, model, cfg.scenarios["combined"], 5)
    first = next(i for i, d in enumerate(r.decisions) if d.status == "HALTED")
    assert all(d.status == "HALTED" for d in r.decisions[first:])
    assert sum(rec.orders_sent for rec in r.records[first:]) == 0
    settle = first + tight.scenarios["combined"].cancel_latency + 1
    assert sum(rec.fills for rec in r.records[settle:]) == 0


def test_wide_uploaded_market_with_extreme_jump(cfg, model):
    rows = ["timestamp,bid_price,ask_price,bid_volume,ask_volume,last_price,trade_volume"]
    for i in range(200):
        mid = 100 if i < 100 else 40
        rows.append(f"{i:06d},{mid - 1},{mid + 1},500,0,{mid},100")
    r = run_session(cfg, model, cfg.scenarios["normal"], 1, parse_csv("\n".join(rows), 0.01))
    assert r.max_abs_inventory <= cfg.risk.max_inventory
