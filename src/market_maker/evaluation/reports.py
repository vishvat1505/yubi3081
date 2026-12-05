"""Write engine results to CSV/JSON. The dashboard reads only these files."""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..common.types import Side
from ..engine import SessionResult
from .metrics import latency, money, summarize

MAX_POINTS = 600
TABLE_ROWS = 200


def write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path: Path, header: list[str], rows: Iterable[Iterable[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _price(ticks: float | None, tick: float) -> float | None:
    return None if ticks is None else round(ticks * tick, 6)


def session_tables(result: SessionResult) -> dict[str, tuple[list[str], list[list[Any]]]]:
    tick = result.cfg.simulation.tick_size
    series = [
        [r.step, r.timestamp, _price(r.mid, tick),
         _price(r.snapshot.bid, tick) if r.snapshot else None,
         _price(r.snapshot.ask, tick) if r.snapshot else None,
         r.snapshot.bid_volume if r.snapshot else None,
         r.snapshot.ask_volume if r.snapshot else None,
         r.snapshot.trade_volume if r.snapshot else None,
         round(money(result, r.equity - result.initial_equity), 4), r.inventory,
         round(r.toxicity, 4), round(r.drawdown, 6), r.data_age, r.kill_state,
         r.orders_sent, r.fills]
        for r in result.records
    ]
    decisions = [
        [d.step, d.timestamp, d.status,
         _price(d.quote.fair, tick) if d.quote else None,
         _price(d.quote.reservation, tick) if d.quote else None,
         _price(d.sent_bid, tick), d.bid_size, _price(d.sent_ask, tick), d.ask_size,
         round(d.p_up, 4), round(d.p_down, 4), d.explanation]
        for d in result.decisions
    ]
    trades = [
        [f.timestamp, f.report.step, f.report.exec_id, f.report.order_id, f.report.side.value,
         _price(f.report.price, tick), f.report.quantity, f.status,
         round(money(result, f.fee), 8), f.inventory_after]
        for f in result.fills
    ]
    orders = [
        [o.timestamp, o.order_id, o.side.value, _price(o.price, tick), o.quantity, o.filled,
         o.status.value, o.reason]
        for o in result.agent.oms.orders.values()
    ]
    return {
        "timeseries": (["step", "timestamp", "mid", "bid", "ask", "bid_volume", "ask_volume",
                        "trade_volume", "net_pnl", "inventory", "toxicity", "drawdown",
                        "data_age", "kill_state", "orders_sent", "fills"], series),
        "decisions": (["step", "timestamp", "status", "fair_price", "reservation_price",
                       "buy_quote", "buy_quantity", "sell_quote", "sell_quantity",
                       "p_up", "p_down", "explanation"], decisions),
        "trades": (["timestamp", "step", "exec_id", "order_id", "side", "price", "quantity",
                    "order_status", "fee", "inventory_after"], trades),
        "orders": (["timestamp", "order_id", "side", "price", "quantity", "filled", "status",
                    "reject_reason"], orders),
    }


def _records(table: tuple[list[str], list[list[Any]]], rows: list[list[Any]]) -> list[Any]:
    return [dict(zip(table[0], row, strict=True)) for row in rows]


def session_payload(result: SessionResult, source: str) -> dict[str, Any]:
    cfg, agent = result.cfg, result.agent
    tick = cfg.simulation.tick_size
    tables = session_tables(result)
    summary = summarize(result)
    last = result.records[-1]
    snap = agent.last_snapshot
    n = len(result.records)
    stride = max(1, -(-n // MAX_POINTS))
    header, rows = tables["timeseries"]
    sampled = []
    for start in range(0, n, stride):
        chunk = rows[start : start + stride]
        row = dict(zip(header, chunk[-1], strict=True))
        row["orders_sent"] = sum(c[header.index("orders_sent")] for c in chunk)
        row["fills"] = sum(c[header.index("fills")] for c in chunk)
        row["toxicity"] = max(c[header.index("toxicity")] for c in chunk)
        sampled.append(row)
    mid_money = last.mid * tick
    resting = {s.value: agent.oms.open_quantity(s) for s in Side}
    return {
        "source": source,
        "simulation_only": True,
        "summary": summary,
        "latency": latency(result),
        "market": None if snap is None else {
            "timestamp": snap.timestamp, "price": _price(snap.last, tick),
            "mid": _price(snap.mid, tick), "bid": _price(snap.bid, tick),
            "ask": _price(snap.ask, tick), "bid_volume": snap.bid_volume,
            "ask_volume": snap.ask_volume, "trade_volume": snap.trade_volume,
            "total_trade_volume": sum(r.snapshot.trade_volume for r in result.records
                                      if r.snapshot),
            "volatility_ticks": agent.state.volatility if agent.state else None,
        },
        "decisions": _records(tables["decisions"], tables["decisions"][1][-TABLE_ROWS:]),
        "series": sampled,
        "risk": {
            "limits": cfg.risk.__dict__,
            "inventory": last.inventory,
            "max_abs_inventory": result.max_abs_inventory,
            "exposure": abs(last.inventory) * mid_money,
            "resting_quantity": resting,
            "drawdown": last.drawdown,
            "max_drawdown": summary["max_drawdown"],
            "data_age": last.data_age,
            "stale_steps": result.stale_steps,
            "feed_rejected": summary["feed_rejected"],
            "risk_rejections": summary["risk_rejections"],
            "duplicates_ignored": summary["duplicate_executions_ignored"],
            "kill_state": last.kill_state,
            "kill_reason": agent.risk.kill.reason,
        },
        "trades": _records(tables["trades"], tables["trades"][1][-TABLE_ROWS:]),
    }


def export_session(result: SessionResult, source: str, directory: Path) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    for name, (header, rows) in session_tables(result).items():
        write_csv(directory / f"{name}.csv", header, rows)
        write_json(directory / f"{name}.json", [dict(zip(header, r, strict=True)) for r in rows])
    payload = session_payload(result, source)
    write_json(directory / "summary.json", payload["summary"])
    write_csv(directory / "summary.csv", ["metric", "value"],
              ((k, json.dumps(v) if isinstance(v, dict) else v)
               for k, v in payload["summary"].items()))
    return payload


def export_comparison(comparison: dict[str, Any], directory: Path) -> None:
    write_json(directory / "comparison.json", comparison)
    rows = [
        [scenario, strategy, metric, s["mean"], s["std"], s["ci95"], s["n"]]
        for scenario, block in comparison.items()
        for strategy, metrics in block["strategies"].items()
        for metric, s in metrics.items()
    ]
    write_csv(directory / "comparison.csv",
              ["scenario", "strategy", "metric", "mean", "std", "ci95", "n"], rows)
