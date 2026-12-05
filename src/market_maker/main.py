"""Command line entry point: `python -m market_maker.main <command>`."""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from .config import ROOT, STRATEGIES, Config, load_config
from .dashboard.server import serve
from .engine import run_session
from .evaluation.experiments import ablation, compare, throughput
from .evaluation.reports import export_comparison, export_session, write_csv, write_json
from .market.paths import load_csv
from .toxicity.model import LogisticModel
from .toxicity.training import train

SAMPLE = ROOT / "data" / "market_data.csv"


def run_one(
    cfg: Config, model: LogisticModel, source: str, scenario: str, out: Path,
    csv_path: Path = SAMPLE,
) -> dict[str, Any]:
    path = load_csv(csv_path, cfg.simulation.tick_size) if source == "sample" else None
    name = "normal" if source == "sample" else scenario
    result = run_session(cfg, model, cfg.scenarios[name], cfg.simulation.random_seed, path)
    return export_session(result, "sample CSV replay" if path else f"generated: {name}", out)


def run_all(cfg: Config, out: Path, quick: bool = False) -> None:
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    if quick:
        cfg = replace(cfg, evaluation=replace(cfg.evaluation, seeds=cfg.evaluation.seeds[:3],
                                              benchmark_sizes=[1000, 10000]))
    print("[1/5] training toxicity model (held-out seeds for testing)")
    model, tox = train(cfg)
    write_json(out / "toxicity_model.json", {"model": model.__dict__, "evaluation": tox})
    print("[2/5] simulating sample CSV and generated sessions")
    sessions = {
        "sample": run_one(cfg, model, "sample", "normal", out / "sample"),
        "generated": run_one(cfg, model, "generated", "combined", out / "generated"),
    }
    print(f"[3/5] comparing {len(STRATEGIES)} strategies across "
          f"{len(cfg.scenarios)} scenarios x {len(cfg.evaluation.seeds)} seeds")
    comparison = compare(cfg, model, list(cfg.scenarios))
    export_comparison(comparison, out)
    abl = ablation(cfg, model, ["normal", "toxic_flow", "combined"])
    write_json(out / "ablation.json", abl)
    print("[4/5] throughput and latency benchmark")
    bench = throughput(cfg, model, cfg.evaluation.benchmark_sizes)
    write_json(out / "benchmark.json", bench)
    keys = list(bench["results"][0])
    write_csv(out / "benchmark.csv", keys, ([r[k] for k in keys] for r in bench["results"]))
    print("[5/5] writing dashboard data")
    write_json(out / "dashboard.json", {
        "sessions": sessions, "comparison": comparison, "benchmark": bench,
        "toxicity": tox, "ablation": abl, "strategy_config": cfg.strategy.__dict__,
    })
    for key, payload in sessions.items():
        s = payload["summary"]
        print(f"  {key:9s} net PnL {s['net_pnl']:+9.2f} | trades {s['total_trades']:5d} | "
              f"max |inv| {s['max_abs_inventory']:3d} | kill {s['kill_state']}")
    print(f"done in {time.perf_counter() - started:.1f}s -> {out}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="market_maker", description="Simulation-only agent")
    parser.add_argument("command", choices=["all", "run", "serve", "benchmark"])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--config", type=Path, default=None, help="configuration directory")
    parser.add_argument("--csv", type=Path, default=None, help="market data CSV for `run`")
    parser.add_argument("--scenario", default="normal")
    parser.add_argument("--strategy", choices=STRATEGIES, default=None)
    parser.add_argument("--quick", action="store_true", help="fewer seeds and sizes")
    parser.add_argument("--serve", action="store_true", help="start dashboard after `all`")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 100000, 1000000])
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.strategy:
            cfg = cfg.with_strategy(args.strategy)
        if args.scenario not in cfg.scenarios:
            parser.error(f"unknown scenario; choose from {', '.join(cfg.scenarios)}")
        if args.command == "all":
            run_all(cfg, args.output, args.quick)
        elif args.command == "run":
            model, _ = train(cfg)
            source = "sample" if args.csv else "generated"
            payload = run_one(cfg, model, source, args.scenario, args.output / "run",
                              args.csv or SAMPLE)
            print(payload["summary"])
        elif args.command == "benchmark":
            model, _ = train(cfg)
            args.output.mkdir(parents=True, exist_ok=True)
            bench = throughput(cfg, model, args.sizes)
            write_json(args.output / "benchmark_full.json", bench)
            for row in bench["results"]:
                print(row)
        if args.command == "serve" or args.serve:
            serve(cfg, args.output, args.host, args.port)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
