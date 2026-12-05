"""Create example inputs and real engine outputs for each agent and order status."""

import numpy as np

from market_maker.config import ROOT, load_config
from market_maker.engine import SessionResult, run_session
from market_maker.evaluation.reports import session_tables, write_csv
from market_maker.market.paths import COLUMNS, clock, parse_csv
from market_maker.toxicity.training import train

OUT = ROOT / "data" / "status_examples"
SEED = 42
# name, input file, strategy, participant scenario
RUNS = (
    ("quoting", "input_normal.csv", "adaptive", "normal"),
    ("stale", "input_normal.csv", "adaptive", "data_failure"),
    ("halted", "input_crash.csv", "fixed", "normal"),
    ("execution", "input_normal.csv", "adaptive", "combined"),
    ("generated", "(generated)", "adaptive", "combined"),
)


def market_csv(mids: np.ndarray) -> list[list[object]]:
    rng = np.random.default_rng(5)
    return [
        [clock(i), f"{m - 0.03:.2f}", f"{m + 0.03:.2f}", int(rng.integers(350, 650)),
         int(rng.integers(350, 650)), f"{m:.2f}", int(rng.integers(80, 200))]
        for i, m in enumerate(mids)
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    normal = 100 + np.cumsum(rng.normal(0, 0.01, 600))
    crash = np.r_[100 + rng.normal(0, 0.01, 100), 100 - 0.1 * np.arange(1, 201)]
    for name, mids in (("input_normal.csv", normal), ("input_crash.csv", crash)):
        write_csv(OUT / name, list(COLUMNS), market_csv(mids))

    cfg = load_config()
    model, _ = train(cfg)
    results: dict[str, SessionResult] = {}
    for name, source, strategy, scenario in RUNS:
        path = None
        if source != "(generated)":
            path = parse_csv((OUT / source).read_text(), cfg.simulation.tick_size)
        variant = cfg.with_strategy(strategy)
        results[name] = run_session(variant, model, variant.scenarios[scenario], SEED, path)

    activity: list[list[object]] = []
    orders: list[list[object]] = []
    header: list[str] = []
    order_header: list[str] = []
    for name, source, strategy, scenario in RUNS:
        tables = session_tables(results[name])
        header, rows = tables["decisions"]
        order_header, order_rows = tables["orders"]
        prefix = [name, source, strategy, scenario]
        activity += [prefix + row for row in rows]
        orders += [prefix + row for row in order_rows]
    prefix_header = ["run", "input_file", "strategy", "scenario"]
    write_csv(OUT / "agent_activity_all.csv", prefix_header + header, activity)
    for status in ("QUOTING", "STALE", "HALTED"):
        rows = [r for r in activity if r[len(prefix_header) + header.index("status")] == status]
        if not rows:
            raise SystemExit(f"no {status} rows produced")
        write_csv(OUT / f"agent_{status.lower()}.csv", prefix_header + header, rows)
        print(f"agent {status:17s} {len(rows):5d} rows")
    for status in ("PARTIALLY_FILLED", "FILLED"):
        rows = []
        for name, source, strategy, scenario in RUNS:
            fill_header, fill_rows = session_tables(results[name])["trades"]
            index = fill_header.index("order_status")
            prefix = [name, source, strategy, scenario]
            rows += [prefix + r for r in fill_rows if r[index] == status]
        write_csv(OUT / f"fills_{status.lower()}.csv", prefix_header + fill_header, rows)
        print(f"fill  {status:17s} {len(rows):5d} rows")
    write_csv(OUT / "orders_all.csv", prefix_header + order_header, orders)
    column = len(prefix_header) + order_header.index("status")
    for status in sorted({str(r[column]) for r in orders}):
        rows = [r for r in orders if r[column] == status]
        write_csv(OUT / f"orders_{status.lower()}.csv", prefix_header + order_header, rows)
        print(f"order {status:17s} {len(rows):5d} rows")


if __name__ == "__main__":
    main()
