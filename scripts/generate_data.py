"""Regenerate data/market_data.csv (synthetic sample data, not real market records)."""

from market_maker.common.types import Side
from market_maker.config import ROOT, load_config
from market_maker.evaluation.reports import write_csv
from market_maker.market.exchange import Exchange
from market_maker.market.paths import COLUMNS, generate_path

SEED, ROWS = 7, 1800


def main() -> None:
    cfg = load_config()
    scenario = cfg.scenarios["normal"]
    exchange = Exchange(generate_path(cfg, scenario, SEED, ROWS), scenario, SEED)
    tick = cfg.simulation.tick_size
    rows = []
    for step in range(ROWS):
        exchange.refresh_liquidity(step)
        exchange.run_order_flow()
        snap = exchange.snapshot(*exchange.flow_totals())
        assert snap is not None
        bid, ask = exchange.book.best(Side.BUY), exchange.book.best(Side.SELL)
        assert bid and ask
        rows.append([snap.timestamp, f"{bid * tick:.2f}", f"{ask * tick:.2f}",
                     snap.bid_volume * 5, snap.ask_volume * 5, f"{snap.last * tick:.2f}",
                     snap.trade_volume * 10])
    write_csv(ROOT / "data" / "market_data.csv", list(COLUMNS), rows)


if __name__ == "__main__":
    main()
