"""Deterministic event loop. Each step has one fixed ordering of state changes."""

from __future__ import annotations

import gc
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from .agent import Decision, MarketMaker
from .common.types import ExecutionReport, InvariantViolation, Snapshot
from .config import Config, Scenario
from .market.exchange import Exchange
from .market.paths import MarketPath, generate_path
from .toxicity.model import ToxicityModel


@dataclass(frozen=True)
class Fill:
    report: ExecutionReport
    timestamp: str
    fee: int
    status: str
    inventory_after: int


@dataclass
class StepRecord:
    step: int
    timestamp: str
    snapshot: Snapshot | None
    mid: float
    equity: int
    inventory: int
    toxicity: float
    drawdown: float
    data_age: int
    kill_state: str
    orders_sent: int
    fills: int


@dataclass
class SessionResult:
    cfg: Config
    scenario: str
    seed: int
    agent: MarketMaker
    records: list[StepRecord] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)
    latencies_ns: list[int] = field(default_factory=list)
    initial_equity: int = 0
    max_abs_inventory: int = 0
    stale_steps: int = 0
    elapsed: float = 0.0


@contextmanager
def gc_paused() -> Iterator[None]:
    """The loop creates no reference cycles; cyclic GC only adds latency spikes
    that grow with retained history."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


@gc_paused()
def run_session(
    cfg: Config, model: ToxicityModel, scenario: Scenario, seed: int,
    path: MarketPath | None = None, record_decisions: bool = True,
) -> SessionResult:
    path = path or generate_path(cfg, scenario, seed, cfg.simulation.duration)
    exchange = Exchange(path, scenario, seed)
    agent = MarketMaker(cfg, exchange, model)
    result = SessionResult(cfg, scenario.name, seed, agent)
    opening_mid = round(float(path.fundamental[0]) * 2) / 2
    result.initial_equity = agent.account.equity(opening_mid)
    agent.risk.update_equity(result.initial_equity)
    volume = signed = 0

    def apply_executions(stamp: str) -> int:
        applied = 0
        for report in exchange.drain_reports():
            fee = agent.oms.on_execution(report)
            if fee is None:
                continue
            applied += 1
            inventory = agent.account.inventory
            result.max_abs_inventory = max(result.max_abs_inventory, abs(inventory))
            status = agent.oms.orders[report.order_id].status.value
            result.fills.append(Fill(report, stamp, fee, status, inventory))
        return applied

    started = time.perf_counter()
    for step in range(len(path)):
        stamp = path.timestamps[step]
        # 1. background liquidity moves (may pick off stale agent quotes). Fill reports
        # are applied BEFORE cancel acks, matching the order the exchange produced them.
        exchange.refresh_liquidity(step)
        fills_now = apply_executions(stamp)
        # 2. due cancels are acknowledged
        for order_id in exchange.process_cancels():
            agent.oms.cancel_ack(order_id)
        # 3. market data (possibly faulty), 4. agent decision (timed)
        feed = exchange.publish(exchange.snapshot(volume, signed))
        orders_before = len(agent.oms.orders)
        t0 = time.perf_counter_ns()
        for snap in feed:
            agent.on_market_data(snap)
        decision = agent.decide(step, stamp)
        result.latencies_ns.append(time.perf_counter_ns() - t0)
        # 5. participants trade, 6. execution reports are applied exactly once
        exchange.run_order_flow()
        volume, signed = exchange.flow_totals()
        fills_now += apply_executions(stamp)
        # 7. evaluation observes the true market; it never feeds back into decisions
        mid = round(exchange.mid() * 2) / 2
        if abs(agent.account.inventory) > cfg.risk.max_inventory:
            raise InvariantViolation("inventory limit broken")
        result.stale_steps += decision.status == "STALE"
        result.records.append(StepRecord(
            step, stamp, feed[0] if feed else None, mid, agent.account.equity(mid),
            agent.account.inventory, max(decision.p_up, decision.p_down),
            agent.risk.drawdown, min(agent.data_age(step), step + 1),
            agent.risk.kill.state.value, len(agent.oms.orders) - orders_before, fills_now,
        ))
        if record_decisions:
            result.decisions.append(decision)
    result.elapsed = time.perf_counter() - started
    return result
