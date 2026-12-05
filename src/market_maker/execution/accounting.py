"""Exact integer cash and inventory accounting."""

from __future__ import annotations

from ..common.types import MICRO, InvariantViolation, Side


class Account:
    def __init__(self, cash_micro: int, inventory: int, fee_bps: float, max_inventory: int) -> None:
        self.cash = cash_micro
        self.inventory = inventory
        self.fees = 0
        self._fee_per_notional = round(fee_bps * 100)  # micro-ticks per tick of notional
        self._max = max_inventory

    def apply(self, side: Side, price: int, quantity: int) -> int:
        """Apply one fill atomically; returns the fee in micro-ticks."""
        inventory = self.inventory + side.sign * quantity
        if abs(inventory) > self._max:
            raise InvariantViolation(f"inventory {inventory} would exceed {self._max}")
        fee = price * quantity * self._fee_per_notional
        self.cash -= side.sign * price * quantity * MICRO + fee
        self.inventory = inventory
        self.fees += fee
        return fee

    def equity(self, mid: float) -> int:
        # Mids are multiples of half a tick, so this stays exact.
        return self.cash + self.inventory * round(mid * 2) * (MICRO // 2)
