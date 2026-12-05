"""Price-time priority limit order book with integer prices."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from ..common.types import Side


@dataclass
class BookOrder:
    order_id: str
    owner: str
    side: Side
    price: int
    quantity: int


@dataclass(frozen=True)
class Trade:
    maker: BookOrder
    price: int
    quantity: int


class OrderBook:
    def __init__(self) -> None:
        self._levels: dict[Side, dict[int, deque[BookOrder]]] = {Side.BUY: {}, Side.SELL: {}}
        self._prices: dict[Side, list[int]] = {Side.BUY: [], Side.SELL: []}  # ascending
        self._orders: dict[str, BookOrder] = {}

    def __contains__(self, order_id: str) -> bool:
        return order_id in self._orders

    def best(self, side: Side) -> int | None:
        prices = self._prices[side]
        if not prices:
            return None
        return prices[-1] if side is Side.BUY else prices[0]

    def would_cross(self, side: Side, price: int) -> bool:
        other = self.best(side.opposite)
        if other is None:
            return False
        return price >= other if side is Side.BUY else price <= other

    def add(self, order: BookOrder) -> bool:
        """Post-only insert. Returns False if the order would cross the book."""
        if order.order_id in self._orders:
            raise ValueError(f"duplicate order id {order.order_id}")
        if order.quantity <= 0 or order.price <= 0:
            raise ValueError("price and quantity must be positive")
        if self.would_cross(order.side, order.price):
            return False
        level = self._levels[order.side].get(order.price)
        if level is None:
            level = self._levels[order.side][order.price] = deque()
            insort(self._prices[order.side], order.price)
        level.append(order)
        self._orders[order.order_id] = order
        return True

    def cancel(self, order_id: str) -> BookOrder | None:
        order = self._orders.pop(order_id, None)
        if order is None:
            return None
        level = self._levels[order.side][order.price]
        level.remove(order)
        if not level:
            self._drop_level(order.side, order.price)
        return order

    def get(self, order_id: str) -> BookOrder | None:
        return self._orders.get(order_id)

    def market(
        self, side: Side, quantity: int, on_trade: Callable[[Trade], None] | None = None,
        limit: int | None = None,
    ) -> int:
        """Sweep the opposite side in price-time order. Returns filled quantity."""
        resting = side.opposite
        remaining = quantity
        while remaining > 0:
            price = self.best(resting)
            if price is None or (limit is not None and (price - limit) * side.sign > 0):
                break
            level = self._levels[resting][price]
            maker = level[0]
            traded = min(remaining, maker.quantity)
            maker.quantity -= traded
            remaining -= traded
            if maker.quantity == 0:
                level.popleft()
                del self._orders[maker.order_id]
                if not level:
                    self._drop_level(resting, price)
            if on_trade:
                on_trade(Trade(maker, price, traded))
        return quantity - remaining

    def depth(self, side: Side, levels: int = 3, exclude_owner: str = "") -> list[tuple[int, int]]:
        prices = self._prices[side]
        ordered = reversed(prices) if side is Side.BUY else iter(prices)
        out: list[tuple[int, int]] = []
        for price in ordered:
            qty = sum(o.quantity for o in self._levels[side][price] if o.owner != exclude_owner)
            if qty:
                out.append((price, qty))
                if len(out) == levels:
                    break
        return out

    def _drop_level(self, side: Side, price: int) -> None:
        del self._levels[side][price]
        prices = self._prices[side]
        del prices[bisect_left(prices, price)]
