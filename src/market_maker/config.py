"""Typed, validated configuration. Unknown or out-of-range keys fail fast."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
STRATEGIES = ("fixed", "inventory", "avellaneda", "adaptive")


@dataclass(frozen=True)
class SimulationConfig:
    initial_balance: float = 100000
    initial_inventory: int = 0
    duration: int = 3000
    random_seed: int = 42
    tick_size: float = 0.01
    initial_price: float = 100.0
    maker_fee_bps: float = 0.1


@dataclass(frozen=True)
class RiskConfig:
    max_inventory: int = 100
    max_order_quantity: int = 10
    max_exposure: float = 15000
    max_drawdown: float = 0.05
    max_loss: float = 500
    stale_after: int = 3
    price_band: float = 0.05


@dataclass(frozen=True)
class StrategyConfig:
    name: str = "adaptive"
    gamma: float = 0.1
    k: float = 0.35
    horizon: float = 5
    fixed_half_spread: int = 3
    inventory_skew: float = 6
    toxicity_threshold: float = 0.7
    toxicity_widen: float = 6
    toxicity_shift: float = 4
    obi_weight: float = 0.5
    vol_weight: float = 0.5


@dataclass(frozen=True)
class ToxicityConfig:
    horizon: int = 5
    threshold_ticks: float = 3
    train_seeds: list[int] = field(default_factory=lambda: [1001, 1002, 1003, 1004])
    test_seeds: list[int] = field(default_factory=lambda: [2001, 2002])
    train_steps: int = 3000


@dataclass(frozen=True)
class EvaluationConfig:
    seeds: list[int] = field(default_factory=lambda: [11, 12, 13, 14, 15, 16, 17, 18])
    markout_horizons: list[int] = field(default_factory=lambda: [1, 5, 20])
    return_bucket: int = 20
    benchmark_sizes: list[int] = field(default_factory=lambda: [1000, 10000, 100000])


@dataclass(frozen=True)
class Scenario:
    name: str
    volatility: float = 1.0
    noise: float = 0.55
    informed: float = 0.1
    momentum: float = 0.08
    depth: int = 40
    drift: float = 0.0
    shock: bool = False
    buy_bias: float = 0.0
    data_faults: bool = False
    cancel_latency: int = 0
    duplicate_prob: float = 0.0


@dataclass(frozen=True)
class Config:
    simulation: SimulationConfig
    risk: RiskConfig
    strategy: StrategyConfig
    toxicity: ToxicityConfig
    evaluation: EvaluationConfig
    scenarios: dict[str, Scenario]

    def with_strategy(self, name: str) -> Config:
        cfg = replace(self, strategy=replace(self.strategy, name=name))
        cfg.validate()
        return cfg

    def validate(self) -> None:
        s, r, st = self.simulation, self.risk, self.strategy
        checks = {
            "initial_balance > 0": s.initial_balance > 0,
            "duration in [1, 2e6]": 1 <= s.duration <= 2_000_000,
            "tick_size > 0": s.tick_size > 0,
            "initial_price > 0": s.initial_price > 0,
            "maker_fee_bps >= 0": s.maker_fee_bps >= 0,
            "max_inventory > 0": r.max_inventory > 0,
            "|initial_inventory| <= max_inventory": abs(s.initial_inventory) <= r.max_inventory,
            "0 < max_order_quantity <= max_inventory": 0 < r.max_order_quantity <= r.max_inventory,
            "max_exposure > 0": r.max_exposure > 0,
            "0 < max_drawdown < 1": 0 < r.max_drawdown < 1,
            "max_loss > 0": r.max_loss > 0,
            "stale_after >= 1": r.stale_after >= 1,
            "strategy name known": st.name in STRATEGIES,
            "gamma > 0 and k > 0": st.gamma > 0 and st.k > 0,
            "0 < toxicity_threshold <= 1": 0 < st.toxicity_threshold <= 1,
        }
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"invalid configuration: {', '.join(failed)}")


def _build(cls: type, data: dict[str, Any]) -> Any:
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(directory: Path | None = None) -> Config:
    directory = directory or ROOT / "config"
    raw = yaml.safe_load((directory / "config.yaml").read_text())
    scen = yaml.safe_load((directory / "scenarios.yaml").read_text())
    cfg = Config(
        simulation=_build(SimulationConfig, raw.get("simulation", {})),
        risk=_build(RiskConfig, raw.get("risk", {})),
        strategy=_build(StrategyConfig, raw.get("strategy", {})),
        toxicity=_build(ToxicityConfig, raw.get("toxicity", {})),
        evaluation=_build(EvaluationConfig, raw.get("evaluation", {})),
        scenarios={n: _build(Scenario, {"name": n, **v}) for n, v in scen.items()},
    )
    cfg.validate()
    return cfg
