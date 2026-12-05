"""Causal market-state estimation: uses only snapshots already received."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from ..common.types import Snapshot


@dataclass(frozen=True)
class MarketState:
    mid: float
    spread: int
    volatility: float  # ticks per step
    obi: float  # order-book imbalance, [-1, 1]
    flow: float  # smoothed signed trade-flow imbalance, [-1, 1]
    ret_short: float  # 3-step return in volatility units
    ret_long: float  # 10-step return in volatility units
    intensity: float  # smoothed traded volume per step


class StateEstimator:
    def __init__(self, window: int = 50) -> None:
        self._mids: deque[float] = deque(maxlen=11)
        self._returns: deque[float] = deque(maxlen=window)
        self._sum = 0.0
        self._squares = 0.0
        self._signed = 0.0
        self._volume = 0.0

    def update(self, snap: Snapshot) -> MarketState:
        mid = snap.mid
        if self._mids:
            change = mid - self._mids[-1]
            if len(self._returns) == self._returns.maxlen:
                old = self._returns[0]
                self._sum -= old
                self._squares -= old * old
            self._returns.append(change)
            self._sum += change
            self._squares += change * change
        self._mids.append(mid)
        n = len(self._returns)
        variance = max(0.0, self._squares / n - (self._sum / n) ** 2) if n > 1 else 1.0
        vol = max(0.5, math.sqrt(variance))
        self._signed = 0.7 * self._signed + 0.3 * snap.signed_volume
        self._volume = 0.7 * self._volume + 0.3 * snap.trade_volume
        depth = snap.bid_volume + snap.ask_volume

        def ret(lag: int) -> float:
            if len(self._mids) <= lag:
                return 0.0
            return (mid - self._mids[-1 - lag]) / (vol * math.sqrt(lag))

        return MarketState(
            mid=mid,
            spread=snap.ask - snap.bid,
            volatility=vol,
            obi=(snap.bid_volume - snap.ask_volume) / depth if depth else 0.0,
            flow=self._signed / self._volume if self._volume > 1e-9 else 0.0,
            ret_short=ret(3),
            ret_long=ret(10),
            intensity=self._volume,
        )
