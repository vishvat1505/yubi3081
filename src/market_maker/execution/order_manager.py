"""Order lifecycle and idempotent execution handling."""

from __future__ import annotations

from dataclasses import dataclass

from ..common.types import TERMINAL, ExecutionReport, InvariantViolation, OrderStatus, Side
from .accounting import Account

S = OrderStatus
TRANSITIONS: dict[OrderStatus, frozenset[OrderStatus]] = {
    S.NEW: frozenset({S.OPEN, S.REJECTED}),
    S.OPEN: frozenset({S.PARTIALLY_FILLED, S.FILLED, S.PENDING_CANCEL, S.CANCELLED}),
    S.PARTIALLY_FILLED: frozenset({S.PARTIALLY_FILLED, S.FILLED, S.PENDING_CANCEL, S.CANCELLED}),
    S.PENDING_CANCEL: frozenset({S.PENDING_CANCEL, S.FILLED, S.CANCELLED}),
}


@dataclass
class Order:
    order_id: str
    side: Side
    price: int
    quantity: int
    step: int
    timestamp: str
    filled: int = 0
    status: OrderStatus = OrderStatus.NEW
    reason: str = ""

    @property
    def remaining(self) -> int:
        return 0 if self.status in TERMINAL else self.quantity - self.filled

    def move(self, status: OrderStatus) -> None:
        if status not in TRANSITIONS.get(self.status, frozenset()):
            raise InvariantViolation(f"{self.order_id}: illegal {self.status} -> {status}")
        self.status = status


class OrderManager:
    def __init__(self, account: Account) -> None:
        self.account = account
        self.orders: dict[str, Order] = {}
        self.live: dict[str, Order] = {}
        self._seen: set[str] = set()
        self.duplicates_ignored = 0

    def create(self, side: Side, price: int, quantity: int, step: int, timestamp: str) -> Order:
        order = Order(f"MM{len(self.orders) + 1:07d}", side, price, quantity, step, timestamp)
        self.orders[order.order_id] = order
        return order

    def accepted(self, order: Order) -> None:
        order.move(S.OPEN)
        self.live[order.order_id] = order

    def rejected(self, order: Order, reason: str) -> None:
        order.move(S.REJECTED)
        order.reason = reason

    def request_cancel(self, order: Order) -> None:
        order.move(S.PENDING_CANCEL)

    def cancel_ack(self, order_id: str) -> None:
        order = self.live.pop(order_id, None)
        if order:
            order.move(S.CANCELLED)

    def open_quantity(self, side: Side) -> int:
        return sum(o.remaining for o in self.live.values() if o.side is side)

    def on_execution(self, report: ExecutionReport) -> int | None:
        """Apply a fill exactly once. Returns the fee, or None for a duplicate."""
        if report.exec_id in self._seen:
            self.duplicates_ignored += 1
            return None
        order = self.orders.get(report.order_id)
        if order is None or order.side is not report.side:
            raise InvariantViolation(f"execution {report.exec_id} matches no order")
        if not 0 < report.quantity <= order.remaining:
            raise InvariantViolation(f"{order.order_id}: overfill of {report.quantity}")
        fee = self.account.apply(report.side, report.price, report.quantity)
        self._seen.add(report.exec_id)
        order.filled += report.quantity
        if order.filled == order.quantity:
            order.move(S.FILLED)
            del self.live[order.order_id]
        elif order.status is not S.PENDING_CANCEL:
            order.move(S.PARTIALLY_FILLED)
        return fee
