"""Simulated exchange: background liquidity, adversarial participants, faulty feeds.

Every random draw comes from seeded generators, so a (config, seed) pair replays
exactly. Background randomness is consumed independently of the agent's actions.
"""

from __future__ import annotations

import numpy as np

from ..common.types import ExecutionReport, Side, Snapshot
from ..config import Scenario
from .order_book import BookOrder, OrderBook, Trade
from .paths import MarketPath

AGENT = "agent"
LEVELS = 5
INFORMED_LOOKAHEAD = 5


class Exchange:
    def __init__(self, path: MarketPath, scenario: Scenario, seed: int) -> None:
        self.path = path
        self.scenario = scenario
        self.book = OrderBook()
        self._rng = np.random.default_rng([seed, 2])
        self._feed_rng = np.random.default_rng([seed, 3])
        self._exec_rng = np.random.default_rng([seed, 4])
        self._bg: list[str] = []
        self._next_id = 0
        self._exec_seq = 0
        self._pending_cancels: list[tuple[int, str]] = []
        self._reports: list[ExecutionReport] = []
        self._last = int(round(float(path.fundamental[0])))
        self._volume = 0
        self._signed = 0
        self._recent: list[float] = []
        self._previous: Snapshot | None = None
        self._frozen_until = -1
        self.step = 0

    # ---- agent gateway -------------------------------------------------
    def submit(self, order_id: str, side: Side, price: int, quantity: int) -> bool:
        return self.book.add(BookOrder(order_id, AGENT, side, price, quantity))

    def cancel(self, order_id: str) -> None:
        """Request a cancel; it takes effect after the scenario's latency."""
        self._pending_cancels.append((self.step + self.scenario.cancel_latency, order_id))

    def process_cancels(self) -> list[str]:
        """Apply due cancels and return acknowledgements for removed orders."""
        due = [oid for when, oid in self._pending_cancels if when <= self.step]
        self._pending_cancels = [c for c in self._pending_cancels if c[0] > self.step]
        return [oid for oid in due if self.book.cancel(oid) is not None]

    def drain_reports(self) -> list[ExecutionReport]:
        """Execution reports, possibly redelivered (at-least-once semantics)."""
        out: list[ExecutionReport] = []
        for report in self._reports:
            out.append(report)
            if self._exec_rng.random() < self.scenario.duplicate_prob:
                out.append(report)
        self._reports = []
        return out

    # ---- market dynamics -----------------------------------------------
    def refresh_liquidity(self, step: int) -> None:
        """Background providers cancel stale quotes and re-quote around fair price."""
        self.step = step
        self._volume = self._signed = 0  # includes any pick-off trades below
        rng, path = self._rng, self.path
        centre = float(path.fundamental[step])
        survivors = []
        draws = rng.random(len(self._bg))
        for order_id, draw in zip(self._bg, draws, strict=True):
            if order_id not in self.book:
                continue
            if draw < 0.35:  # random cancellation
                self.book.cancel(order_id)
            else:
                survivors.append(order_id)
        self._bg = survivors
        half = int(path.half_spread[step])
        bid_top = max(1, int(np.floor(centre - half)))
        ask_top = max(bid_top + 1, int(np.ceil(centre + half)))
        # Remove quotes left through the new fair price (providers pull stale orders).
        for side, top in ((Side.BUY, bid_top), (Side.SELL, ask_top)):
            while True:
                best = self.book.depth(side, 1, exclude_owner=AGENT)
                if not best or (best[0][0] - top) * side.sign <= 0:
                    break
                for oid in self._bg:
                    order = self.book.get(oid)
                    if order and order.side is side and order.price == best[0][0]:
                        self.book.cancel(oid)
        for side, top, depth in (
            (Side.BUY, bid_top, path.bid_depth),
            (Side.SELL, ask_top, path.ask_depth),
        ):
            have = dict(self.book.depth(side, 4 * LEVELS, exclude_owner=AGENT))
            for level in range(LEVELS):
                price = top - side.sign * level * 2
                want = int(depth[step] * (0.5 + rng.random()))
                missing = want - have.get(price, 0)
                if price > 0 and missing > 0:
                    # A new background order that crosses a stale agent quote trades
                    # with it first: the agent is picked off, not shielded.
                    if self.book.would_cross(side, price):
                        missing -= self._aggress(side, missing, limit=price)
                    if missing <= 0:
                        continue
                    self._next_id += 1
                    oid = f"B{self._next_id}"
                    if self.book.add(BookOrder(oid, "bg", side, price, missing)):
                        self._bg.append(oid)

    def run_order_flow(self) -> None:
        """Noise, informed and momentum traders send aggressive orders."""
        rng, sc, step = self._rng, self.scenario, self.step
        size = int(self.path.noise_size[step])
        arrivals: list[tuple[str, Side, int]] = []
        for _ in range(3):
            if rng.random() < sc.noise:
                side = Side.BUY if rng.random() < 0.5 + sc.buy_bias else Side.SELL
                arrivals.append(("noise", side, int(rng.integers(1, 2 * size + 1))))
        # Informed traders see the fundamental a few steps ahead (adverse selection).
        if rng.random() < sc.informed:
            ahead = min(step + INFORMED_LOOKAHEAD, len(self.path) - 1)
            future = float(self.path.fundamental[ahead])
            edge = future - float(self.path.fundamental[step])
            if abs(edge) > 2:
                side = Side.BUY if edge > 0 else Side.SELL
                arrivals.append(("informed", side, int(rng.integers(size, 4 * size + 1))))
        if rng.random() < sc.momentum and len(self._recent) >= 10:
            move = self._recent[-1] - self._recent[-10]
            if abs(move) > 3:
                side = Side.BUY if move > 0 else Side.SELL
                arrivals.append(("momentum", side, int(rng.integers(1, 2 * size + 1))))
        for index in rng.permutation(len(arrivals)):
            _, side, qty = arrivals[index]
            self._aggress(side, qty)
        self._recent.append(float(self.path.fundamental[step]))
        del self._recent[:-20]

    def _aggress(self, side: Side, quantity: int, limit: int | None = None) -> int:
        def on_trade(trade: Trade) -> None:
            self._last = trade.price
            self._volume += trade.quantity
            self._signed += side.sign * trade.quantity
            if trade.maker.owner == AGENT:
                self._exec_seq += 1
                self._reports.append(
                    ExecutionReport(
                        f"E{self._exec_seq}",
                        trade.maker.order_id,
                        trade.maker.side,
                        trade.price,
                        trade.quantity,
                        self.step,
                    )
                )

        return self.book.market(side, quantity, on_trade, limit)

    # ---- market data ---------------------------------------------------
    def mid(self) -> float:
        bid = self.book.depth(Side.BUY, 1, exclude_owner=AGENT)
        ask = self.book.depth(Side.SELL, 1, exclude_owner=AGENT)
        if bid and ask:
            return (bid[0][0] + ask[0][0]) / 2
        return float(self.path.fundamental[self.step])

    def snapshot(self, volume: int, signed: int) -> Snapshot | None:
        bids = self.book.depth(Side.BUY, 3, exclude_owner=AGENT)
        asks = self.book.depth(Side.SELL, 3, exclude_owner=AGENT)
        if not bids or not asks:
            return None
        return Snapshot(
            self.step + 1,
            self.step,
            self.path.timestamps[self.step],
            bids[0][0],
            asks[0][0],
            sum(q for _, q in bids),
            sum(q for _, q in asks),
            self._last,
            volume,
            signed,
        )

    def flow_totals(self) -> tuple[int, int]:
        return self._volume, self._signed

    def publish(self, snap: Snapshot | None) -> list[Snapshot]:
        """Deliver market data, injecting loss, duplicates, reordering and corruption."""
        if snap is None:
            return []
        previous, self._previous = self._previous, snap
        if not self.scenario.data_faults:
            return [snap]
        rng, step = self._feed_rng, snap.step
        if step <= self._frozen_until:
            return []
        draw = rng.random()
        if draw < 0.004:  # outage
            self._frozen_until = step + int(rng.integers(5, 25))
            return []
        if draw < 0.04:  # lost
            return []
        if draw < 0.08:  # duplicated
            return [snap, snap]
        if draw < 0.12 and previous:  # out of order
            return [snap, previous]
        if draw < 0.14:  # corrupt: crossed market
            return [Snapshot(**{**snap.__dict__, "bid": snap.ask + 5})]
        return [snap]
