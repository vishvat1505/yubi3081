"""Shared domain types. Prices are integer ticks, quantities integer units."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

MICRO = 1_000_000  # cash is held in integer micro-ticks, so accounting is exact


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1

    @property
    def opposite(self) -> Side:
        return Side.SELL if self is Side.BUY else Side.BUY


class OrderStatus(StrEnum):
    NEW = "NEW"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    PENDING_CANCEL = "PENDING_CANCEL"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


TERMINAL = frozenset({OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED})


class InvariantViolation(RuntimeError):
    """A safety invariant would be broken. Never swallowed silently."""


@dataclass(frozen=True)
class Snapshot:
    """Market data as published to the agent (external liquidity only)."""

    seq: int
    step: int
    timestamp: str
    bid: int
    ask: int
    bid_volume: int
    ask_volume: int
    last: int
    trade_volume: int
    signed_volume: int  # buyer-initiated minus seller-initiated

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2

    def is_valid(self) -> bool:
        return (
            0 < self.bid < self.ask
            and self.bid_volume >= 0
            and self.ask_volume >= 0
            and self.last > 0
            and self.trade_volume >= abs(self.signed_volume)
        )


@dataclass(frozen=True)
class ExecutionReport:
    exec_id: str
    order_id: str
    side: Side
    price: int
    quantity: int
    step: int
