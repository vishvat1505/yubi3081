"""Latent fundamental-price paths: generated from a scenario, or replayed from CSV."""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import Config, Scenario

COLUMNS = (
    "timestamp",
    "bid_price",
    "ask_price",
    "bid_volume",
    "ask_volume",
    "last_price",
    "trade_volume",
)
MAX_ROWS = 200_000


@dataclass(frozen=True)
class MarketPath:
    """Hidden state that drives background participants. The agent never sees it."""

    timestamps: list[str]
    fundamental: np.ndarray  # ticks
    half_spread: np.ndarray  # ticks, background liquidity
    bid_depth: np.ndarray
    ask_depth: np.ndarray
    noise_size: np.ndarray  # typical aggressive order size

    def __len__(self) -> int:
        return len(self.timestamps)


def clock(step: int) -> str:
    s = 9 * 3600 + 30 * 60 + step
    return f"{(s // 3600) % 24:02d}:{(s // 60) % 60:02d}:{s % 60:02d}"


def generate_path(cfg: Config, scenario: Scenario, seed: int, steps: int) -> MarketPath:
    rng = np.random.default_rng([seed, 1])
    vol = np.full(steps, scenario.volatility)
    depth = np.full(steps, scenario.depth)
    half = np.full(steps, 3 if scenario.depth >= 20 else 5)
    if scenario.shock:
        a, b = steps * 2 // 5, steps * 3 // 5
        vol[a:b] *= 3.5
        depth[a:b] = max(2, scenario.depth // 3)
        half[a:b] += 3
    # Persistent drift regimes give informed traders something to know in advance.
    drift = np.zeros(steps)
    if scenario.drift:
        i = 0
        while i < steps:
            length = int(rng.integers(30, 120))
            drift[i : i + length] = rng.choice([-1.0, 0.0, 1.0]) * scenario.drift
            i += length
    start = cfg.simulation.initial_price / cfg.simulation.tick_size
    moves = rng.normal(0, 1, steps) * vol + drift
    if scenario.shock:
        moves[steps // 2] -= 60  # one price gap
    # Reflect at a floor so the price stays positive in very long runs.
    floor = start * 0.2
    fundamental = floor + np.abs(start + np.cumsum(moves) - floor)
    return MarketPath(
        [clock(i) for i in range(steps)],
        fundamental,
        half,
        depth,
        depth.copy(),
        np.full(steps, 6),
    )


def parse_csv(text: str, tick_size: float) -> MarketPath:
    """Validate user market data. Any malformed row rejects the whole file."""
    try:
        return _parse(text, tick_size)
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from exc


def _parse(text: str, tick_size: float) -> MarketPath:
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    header = tuple(reader.fieldnames or ())
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    stamps: list[str] = []
    rows: list[tuple[float, float, int, int, int]] = []
    previous = ""
    for line, row in enumerate(reader, start=2):
        try:
            stamp = row["timestamp"].strip()
            bid, ask = float(row["bid_price"]), float(row["ask_price"])
            bid_vol, ask_vol = int(row["bid_volume"]), int(row["ask_volume"])
            last, traded = float(row["last_price"]), int(row["trade_volume"])
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"line {line}: unparseable value") from exc
        if not all(math.isfinite(v) for v in (bid, ask, last)):
            raise ValueError(f"line {line}: non-finite price")
        if not (0 < bid < ask < 1e9 and 0 < last < 1e9):
            raise ValueError(f"line {line}: require 0 < bid < ask and positive last price")
        if not all(0 <= v <= 10**9 for v in (bid_vol, ask_vol, traded)):
            raise ValueError(f"line {line}: volume out of range")
        if len(stamp) > 32 or not stamp or not all(c.isalnum() or c in " :-.+" for c in stamp):
            raise ValueError(f"line {line}: bad timestamp")
        if stamp <= previous:
            raise ValueError(f"line {line}: timestamps must be strictly increasing")
        previous = stamp
        stamps.append(stamp)
        rows.append(((bid + ask) / 2 / tick_size, (ask - bid) / 2 / tick_size,
                     bid_vol, ask_vol, traded))
        if len(rows) > MAX_ROWS:
            raise ValueError(f"more than {MAX_ROWS} rows")
    if len(rows) < 2:
        raise ValueError("need at least 2 data rows")
    mid, half, bv, av, tv = (np.array(c) for c in zip(*rows, strict=True))
    return MarketPath(
        stamps,
        mid.astype(float),
        np.maximum(1, np.rint(half)).astype(int),
        np.clip(bv // 10, 1, 500),
        np.clip(av // 10, 1, 500),
        np.clip(tv // 20, 1, 50),
    )


def load_csv(path: Path, tick_size: float) -> MarketPath:
    return parse_csv(path.read_text(encoding="utf-8"), tick_size)
