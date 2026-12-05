"""The market-making agent: feed validation -> state -> toxicity -> quote -> risk -> orders."""

from __future__ import annotations

from dataclasses import dataclass

from .common.types import MICRO, OrderStatus, Side, Snapshot
from .config import Config
from .execution.accounting import Account
from .execution.order_manager import Order, OrderManager
from .market.exchange import Exchange
from .risk.manager import RiskManager
from .state.estimator import MarketState, StateEstimator
from .strategy.quoting import Quote, QuoteContext, make_strategy
from .toxicity.model import ToxicityModel


@dataclass(frozen=True)
class Decision:
    step: int
    timestamp: str
    status: str  # QUOTING | STALE | HALTED
    quote: Quote | None
    p_up: float
    p_down: float
    sent_bid: int | None
    sent_ask: int | None
    bid_size: int
    ask_size: int
    explanation: str


class MarketMaker:
    def __init__(self, cfg: Config, gateway: Exchange, model: ToxicityModel) -> None:
        sim = cfg.simulation
        cash = round(sim.initial_balance / sim.tick_size) * MICRO
        # Opening inventory is carried at the initial price.
        self.account = Account(cash, sim.initial_inventory, sim.maker_fee_bps,
                               cfg.risk.max_inventory)
        self.oms = OrderManager(self.account)
        self.risk = RiskManager(cfg)
        self.strategy = make_strategy(cfg)
        self.model = model
        self.gateway = gateway
        self.estimator = StateEstimator()
        self.state: MarketState | None = None
        self.last_snapshot: Snapshot | None = None
        self.feed_rejects = {"duplicate_or_old": 0, "invalid": 0}
        self.p_up = self.p_down = 0.0

    def on_market_data(self, snap: Snapshot) -> None:
        if not snap.is_valid():
            self.feed_rejects["invalid"] += 1
            return
        if self.last_snapshot and snap.seq <= self.last_snapshot.seq:
            self.feed_rejects["duplicate_or_old"] += 1
            return
        self.last_snapshot = snap
        self.state = self.estimator.update(snap)
        self.p_up, self.p_down = self.model.predict(self.state)

    def data_age(self, step: int) -> int:
        return 10**9 if self.last_snapshot is None else step - self.last_snapshot.step

    def decide(self, step: int, timestamp: str) -> Decision:
        if self.state is not None:
            if self.risk.update_equity(self.account.equity(self.state.mid)):
                self.cancel_all()
        if not self.risk.kill.allows_orders:
            self.cancel_all()
            return self._idle(step, timestamp, "HALTED", f"kill switch: {self.risk.kill.reason}")
        age = self.data_age(step)
        if self.state is None or age > self.risk.cfg.stale_after:
            self.cancel_all()
            return self._idle(step, timestamp, "STALE", "no fresh market data: quotes withdrawn")
        quote = self.strategy.quote(
            QuoteContext(self.state, self.account.inventory, self.p_up, self.p_down)
        )
        notes = [quote.explanation]
        bid = self._reconcile(Side.BUY, quote.bid, quote.bid_size, step, timestamp, notes)
        ask = self._reconcile(Side.SELL, quote.ask, quote.ask_size, step, timestamp, notes)
        return Decision(step, timestamp, "QUOTING", quote, self.p_up, self.p_down,
                        bid.price if bid else None, ask.price if ask else None,
                        bid.remaining if bid else 0, ask.remaining if ask else 0,
                        "; ".join(notes))

    def _reconcile(
        self, side: Side, price: int | None, size: int, step: int, timestamp: str,
        notes: list[str],
    ) -> Order | None:
        """Keep a matching order (preserving queue priority), else cancel and replace."""
        working = [o for o in self.oms.live.values()
                   if o.side is side and o.status is not OrderStatus.PENDING_CANCEL]
        keep: Order | None = None
        for order in working:
            if keep is None and price == order.price and 0 < order.remaining <= size:
                keep = order
            else:
                self._cancel(order)
        # Immediate cancels free their risk headroom before the replacement is checked.
        for order_id in self.gateway.process_cancels():
            self.oms.cancel_ack(order_id)
        if keep or price is None or size <= 0:
            return keep
        inventory = self.account.inventory
        pending = self.oms.open_quantity(side)
        size = min(size, self.risk.cfg.max_inventory - side.sign * inventory - pending)
        if size <= 0:
            notes.append(f"{side} held back: headroom used by orders awaiting cancel")
            return None
        assert self.state is not None
        reason = self.risk.check_order(side, price, size, inventory, pending,
                                       self.state.mid, self.data_age(step))
        order = self.oms.create(side, price, size, step, timestamp)
        if reason is None and not self.gateway.submit(order.order_id, side, price, size):
            reason = "post_only_cross"
        if reason:
            self.oms.rejected(order, reason)
            notes.append(f"{side} rejected: {reason}")
            return None
        self.oms.accepted(order)
        return order

    def _cancel(self, order: Order) -> None:
        self.oms.request_cancel(order)
        self.gateway.cancel(order.order_id)

    def cancel_all(self) -> None:
        for order in list(self.oms.live.values()):
            if order.status is not OrderStatus.PENDING_CANCEL:
                self._cancel(order)
        for order_id in self.gateway.process_cancels():
            self.oms.cancel_ack(order_id)

    def _idle(self, step: int, timestamp: str, status: str, why: str) -> Decision:
        return Decision(step, timestamp, status, None, self.p_up, self.p_down,
                        None, None, 0, 0, why)
