"""Interchangeable quoting strategies behind one interface.

Spread convention: `half` is the distance from the reservation price to each quote.
Inventory is measured in lots of max_order_quantity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from ..config import Config, RiskConfig, StrategyConfig
from ..state.estimator import MarketState


@dataclass(frozen=True)
class QuoteContext:
    state: MarketState
    inventory: int
    p_up: float
    p_down: float


@dataclass(frozen=True)
class Quote:
    fair: float
    reservation: float
    bid: int | None
    ask: int | None
    bid_size: int
    ask_size: int
    explanation: str


class Strategy(Protocol):
    name: str

    def quote(self, ctx: QuoteContext) -> Quote: ...


class _Base:
    name = "base"

    def __init__(self, cfg: StrategyConfig, risk: RiskConfig) -> None:
        self.cfg = cfg
        self.risk = risk

    def _build(
        self, ctx: QuoteContext, fair: float, reservation: float,
        bid_half: float, ask_half: float, why: list[str],
        bid_size: int | None = None, ask_size: int | None = None,
    ) -> Quote:
        lot, limit, q = self.risk.max_order_quantity, self.risk.max_inventory, ctx.inventory
        bid_size = lot if bid_size is None else bid_size
        ask_size = lot if ask_size is None else ask_size
        bid_size = max(0, min(bid_size, limit - q, lot))
        ask_size = max(0, min(ask_size, limit + q, lot))
        # Keep quotes passive against the observed market and never crossed.
        best_bid = ctx.state.mid - ctx.state.spread / 2
        best_ask = ctx.state.mid + ctx.state.spread / 2
        bid = max(1, min(math.floor(reservation - bid_half), int(best_ask) - 1))
        ask = max(bid + 1, math.ceil(reservation + ask_half), int(math.ceil(best_bid)) + 1)
        if q >= limit:
            why.append("long inventory limit: bid withheld")
        if -q >= limit:
            why.append("short inventory limit: ask withheld")
        return Quote(
            fair, reservation,
            bid if bid_size else None, ask if ask_size else None,
            bid_size, ask_size, "; ".join(why),
        )


class FixedSpread(_Base):
    name = "fixed"

    def quote(self, ctx: QuoteContext) -> Quote:
        half = self.cfg.fixed_half_spread
        why = [f"fixed half-spread {half} ticks around mid"]
        return self._build(ctx, ctx.state.mid, ctx.state.mid, half, half, why)


class InventoryAware(_Base):
    name = "inventory"

    def quote(self, ctx: QuoteContext) -> Quote:
        half = self.cfg.fixed_half_spread
        skew = self.cfg.inventory_skew * ctx.inventory / self.risk.max_inventory
        why = [f"half-spread {half} ticks",
               f"inventory {ctx.inventory:+d} skews {-skew:+.1f} ticks"]
        mid = ctx.state.mid
        return self._build(ctx, mid, mid - skew, half, half, why)


class AvellanedaStoikov(_Base):
    name = "avellaneda"

    def _core(self, ctx: QuoteContext, fair: float) -> tuple[float, float, float]:
        c = self.cfg
        risk_term = c.gamma * ctx.state.volatility**2 * c.horizon
        lots = ctx.inventory / self.risk.max_order_quantity
        reservation = fair - lots * risk_term
        total = risk_term + 2 / c.gamma * math.log1p(c.gamma / c.k)
        return reservation, total / 2, reservation - fair

    def quote(self, ctx: QuoteContext) -> Quote:
        reservation, half, skew = self._core(ctx, ctx.state.mid)
        why = [f"A-S half-spread {half:.1f} ticks (vol {ctx.state.volatility:.2f})",
               f"inventory {ctx.inventory:+d} shifts reservation {skew:+.1f}"]
        return self._build(ctx, ctx.state.mid, reservation, half, half, why)


class Adaptive(AvellanedaStoikov):
    name = "adaptive"

    def quote(self, ctx: QuoteContext) -> Quote:
        c, state = self.cfg, ctx.state
        tilt = c.obi_weight * state.obi + c.toxicity_shift * (ctx.p_up - ctx.p_down)
        fair = state.mid + tilt
        reservation, half, skew = self._core(ctx, fair)
        half += c.vol_weight * max(0.0, state.volatility - 1.0)
        bid_half = half + c.toxicity_widen * ctx.p_down
        ask_half = half + c.toxicity_widen * ctx.p_up
        why = [f"fair = mid {tilt:+.1f} (imbalance, toxicity)",
               f"base half-spread {half:.1f} (vol {state.volatility:.2f})",
               f"inventory {ctx.inventory:+d} shifts reservation {skew:+.1f}",
               f"toxicity widens bid +{c.toxicity_widen * ctx.p_down:.1f}, "
               f"ask +{c.toxicity_widen * ctx.p_up:.1f}"]
        lot = self.risk.max_order_quantity
        sizes = {}
        for label, p, reduces in (("bid", ctx.p_down, ctx.inventory < 0),
                                  ("ask", ctx.p_up, ctx.inventory > 0)):
            if reduces:
                sizes[label] = lot
            elif p >= c.toxicity_threshold:
                sizes[label] = 0
                why.append(f"{label} withdrawn: toxicity {p:.2f} >= {c.toxicity_threshold}")
            else:
                sizes[label] = max(1, round(lot * (1 - 0.7 * p / c.toxicity_threshold)))
        return self._build(ctx, fair, reservation, bid_half, ask_half, why,
                           sizes["bid"], sizes["ask"])


_REGISTRY: dict[str, type[_Base]] = {
    "fixed": FixedSpread, "inventory": InventoryAware,
    "avellaneda": AvellanedaStoikov, "adaptive": Adaptive,
}


def make_strategy(cfg: Config) -> Strategy:
    return _REGISTRY[cfg.strategy.name](cfg.strategy, cfg.risk)  # type: ignore[return-value]
