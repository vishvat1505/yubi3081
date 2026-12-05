"""Performance metrics computed only from a session's recorded events."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..common.types import MICRO, TERMINAL, OrderStatus
from ..engine import SessionResult


def money(result: SessionResult, micro: float) -> float:
    return micro / MICRO * result.cfg.simulation.tick_size


def sharpe(equity: np.ndarray, bucket: int) -> float | None:
    """Mean/std of per-bucket PnL. Deliberately not annualised: the data is synthetic."""
    samples = np.diff(equity[::bucket])
    if len(samples) < 10 or samples.std(ddof=1) == 0:
        return None
    return float(samples.mean() / samples.std(ddof=1))


def markouts(result: SessionResult) -> dict[str, dict[str, float | None]]:
    """side * (mid[t+h] - fill price): negative means we were adversely selected."""
    tick = result.cfg.simulation.tick_size
    out: dict[str, dict[str, float | None]] = {}
    for h in result.cfg.evaluation.markout_horizons:
        total = adverse = 0.0
        quantity = 0
        for fill in result.fills:
            r = fill.report
            if r.step + h >= len(result.records):
                continue
            value = r.side.sign * (result.records[r.step + h].mid - r.price)
            total += value * r.quantity
            adverse += min(value, 0.0) * r.quantity
            quantity += r.quantity
        out[str(h)] = {
            "mean_per_unit": total / quantity * tick if quantity else None,
            "adverse_per_unit": adverse / quantity * tick if quantity else None,
        }
    return out


def summarize(result: SessionResult) -> dict[str, Any]:
    agent = result.agent
    equity = np.array([money(result, result.initial_equity)]
                      + [money(result, r.equity) for r in result.records])
    peaks = np.maximum.accumulate(equity)
    orders = agent.oms.orders.values()
    accepted = [o for o in orders if o.status is not OrderStatus.REJECTED]
    submitted = sum(o.quantity for o in accepted)
    executed = sum(f.report.quantity for f in result.fills)
    net = float(equity[-1] - equity[0])
    fees = money(result, agent.account.fees)
    return {
        "strategy": result.cfg.strategy.name,
        "scenario": result.scenario,
        "seed": result.seed,
        "steps": len(result.records),
        "net_pnl": net,
        "gross_pnl": net + fees,
        "fees": fees,
        "total_trades": len(result.fills),
        "filled_quantity": executed,
        "submitted_quantity": submitted,
        "fill_ratio": executed / submitted if submitted else None,
        "orders_accepted": len(accepted),
        "orders_rejected": len(agent.oms.orders) - len(accepted),
        "orders_open_at_end": sum(o.status not in TERMINAL for o in orders),
        "final_inventory": agent.account.inventory,
        "max_abs_inventory": result.max_abs_inventory,
        "final_cash": money(result, agent.account.cash),
        "sharpe": sharpe(equity, result.cfg.evaluation.return_bucket),
        "max_drawdown": float(np.max((peaks - equity) / peaks)),
        "max_drawdown_amount": float(np.max(peaks - equity)),
        "markout": markouts(result),
        "kill_state": agent.risk.kill.state.value,
        "kill_reason": agent.risk.kill.reason,
        "stale_steps": result.stale_steps,
        "duplicate_executions_ignored": agent.oms.duplicates_ignored,
        "feed_rejected": dict(agent.feed_rejects),
        "risk_rejections": dict(agent.risk.rejections),
    }


def latency(result: SessionResult) -> dict[str, float]:
    ns = np.array(result.latencies_ns)
    p50, p95, p99 = np.percentile(ns, [50, 95, 99]) / 1000
    return {
        "decision_p50_us": float(p50), "decision_p95_us": float(p95),
        "decision_p99_us": float(p99), "decision_max_us": float(ns.max() / 1000),
        "steps_per_second": len(ns) / result.elapsed if result.elapsed else math.nan,
    }
