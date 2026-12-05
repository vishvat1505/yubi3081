"""Pre-trade risk gate, independent of the strategy. It has the final say."""

from __future__ import annotations

from ..common.types import MICRO, Side
from ..config import Config
from .kill_switch import KillSwitch


class RiskManager:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg.risk
        self.tick = cfg.simulation.tick_size
        self.kill = KillSwitch()
        self.peak: float | None = None
        self.drawdown = 0.0
        self.loss = 0.0
        self.rejections: dict[str, int] = {}

    def check_order(
        self, side: Side, price: int, quantity: int, inventory: int,
        open_same_side: int, mid: float | None, data_age: int,
    ) -> str | None:
        """Return None if allowed, else the rejection reason.

        Inventory is projected as if every live order on this side (including ones
        with a cancel in flight) and this order all fill. That makes
        |inventory| <= max_inventory hold under cancel races and partial fills.
        """
        reason = self._reason(side, price, quantity, inventory, open_same_side, mid, data_age)
        if reason:
            self.rejections[reason] = self.rejections.get(reason, 0) + 1
        return reason

    def _reason(
        self, side: Side, price: int, quantity: int, inventory: int,
        open_same_side: int, mid: float | None, data_age: int,
    ) -> str | None:
        c = self.cfg
        if not self.kill.allows_orders:
            return "kill_switch"
        if mid is None or data_age > c.stale_after:
            return "stale_data"
        if not 0 < quantity <= c.max_order_quantity:
            return "order_quantity"
        if price <= 0 or abs(price - mid) > c.price_band * mid:
            return "price_band"
        projected = inventory + side.sign * (open_same_side + quantity)
        if side.sign * projected > c.max_inventory:
            return "inventory_limit"
        increases = abs(projected) > abs(inventory)
        if increases and abs(projected) * mid * self.tick > c.max_exposure:
            return "exposure_limit"
        return None

    def update_equity(self, equity_micro: int) -> bool:
        """Track drawdown; return True if this update tripped the kill switch."""
        equity = equity_micro / MICRO * self.tick
        self.peak = equity if self.peak is None else max(self.peak, equity)
        self.loss = self.peak - equity
        self.drawdown = self.loss / self.peak if self.peak > 0 else 1.0
        if self.drawdown >= self.cfg.max_drawdown:
            return self.kill.trip(f"drawdown {self.drawdown:.2%} breached limit")
        if self.loss >= self.cfg.max_loss:
            return self.kill.trip(f"loss from peak {self.loss:.2f} breached limit")
        return False
