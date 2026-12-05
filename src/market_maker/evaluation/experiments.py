"""Multi-seed, paired strategy comparisons, stress tests and throughput benchmarks."""

from __future__ import annotations

import math
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np

from ..config import STRATEGIES, Config
from ..engine import run_session
from ..toxicity.model import LogisticModel, RuleModel, ToxicityModel
from .metrics import latency, summarize

# Two-sided 95% Student-t critical values by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
       9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}


def interval(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "std": None, "ci95": None, "n": 0}
    n = len(values)
    mean = float(np.mean(values))
    if n < 2:
        return {"mean": mean, "std": None, "ci95": None, "n": n}
    std = float(np.std(values, ddof=1))
    t = T95[max(k for k in T95 if k <= n - 1)]
    return {"mean": mean, "std": std, "ci95": t * std / math.sqrt(n), "n": n}


def _row(summary: dict[str, Any]) -> dict[str, float | None]:
    mark = summary["markout"]["5"]
    return {
        "net_pnl": summary["net_pnl"], "sharpe": summary["sharpe"],
        "max_drawdown_amount": summary["max_drawdown_amount"],
        "fill_ratio": summary["fill_ratio"], "markout_5": mark["mean_per_unit"],
        "adverse_markout_5": mark["adverse_per_unit"],
        "total_trades": summary["total_trades"],
        "max_abs_inventory": summary["max_abs_inventory"],
    }


Job = tuple[Config, ToxicityModel, str, int]


def _run(job: Job) -> dict[str, float | None]:
    cfg, model, scenario, seed = job
    return _row(summarize(run_session(cfg, model, cfg.scenarios[scenario], seed,
                                      record_decisions=False)))


def _run_all(jobs: list[Job]) -> list[dict[str, float | None]]:
    """Independent seeded sessions; results keep job order, so parallelism is safe."""
    workers = min(8, os.cpu_count() or 1)
    if workers == 1:
        return [_run(j) for j in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_run, jobs, chunksize=2))


def _table(rows: list[dict[str, float | None]]) -> dict[str, Any]:
    return {m: interval([v for r in rows if (v := r[m]) is not None]) for m in rows[0]}


def _paired(a: list[dict[str, float | None]], b: list[dict[str, float | None]]) -> Any:
    return interval([x["net_pnl"] - y["net_pnl"]  # type: ignore[operator]
                     for x, y in zip(a, b, strict=True)])


def compare(cfg: Config, model: ToxicityModel, scenarios: list[str]) -> dict[str, Any]:
    """All strategies see identical paths and seeds, so differences are paired."""
    seeds = cfg.evaluation.seeds
    jobs = [(cfg.with_strategy(s), model, name, seed)
            for name in scenarios for s in STRATEGIES for seed in seeds]
    results = iter(_run_all(jobs))
    out: dict[str, Any] = {}
    for name in scenarios:
        rows = {s: [next(results) for _ in seeds] for s in STRATEGIES}
        out[name] = {
            "strategies": {s: _table(r) for s, r in rows.items()},
            "adaptive_minus_pnl": {
                s: _paired(rows["adaptive"], rows[s]) for s in STRATEGIES if s != "adaptive"
            },
        }
    return out


class NoToxicity:
    def predict(self, state: object) -> tuple[float, float]:
        return 0.0, 0.0


def ablation(cfg: Config, model: LogisticModel, scenarios: list[str]) -> dict[str, Any]:
    """Does the classifier improve trading, not just classification scores?"""
    variants: dict[str, ToxicityModel] = {
        "logistic": model, "rule": RuleModel(), "none": NoToxicity()
    }
    adaptive = cfg.with_strategy("adaptive")
    seeds = cfg.evaluation.seeds
    jobs = [(adaptive, m, name, seed)
            for name in scenarios for m in variants.values() for seed in seeds]
    results = iter(_run_all(jobs))
    out: dict[str, Any] = {}
    for name in scenarios:
        rows = {v: [next(results) for _ in seeds] for v in variants}
        out[name] = {
            "variants": {v: _table(r) for v, r in rows.items()},
            "logistic_minus_pnl": {v: _paired(rows["logistic"], rows[v])
                                   for v in ("rule", "none")},
        }
    return out


def throughput(cfg: Config, model: ToxicityModel, sizes: list[int]) -> dict[str, Any]:
    results = []
    for size in sizes:
        sized = replace(cfg, simulation=replace(cfg.simulation, duration=size))
        session = run_session(sized, model, cfg.scenarios["normal"], cfg.simulation.random_seed,
                              record_decisions=False)
        results.append({"steps": size, "seconds": session.elapsed, **latency(session),
                        "kill_state": session.agent.risk.kill.state.value})
    return {
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        "system": platform.system()},
        "note": "single thread; one step = liquidity refresh, feed, decision, order flow, fills",
        "results": results,
    }
