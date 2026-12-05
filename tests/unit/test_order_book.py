import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from market_maker.common.types import Side
from market_maker.market.order_book import BookOrder, OrderBook


def order(i, side, price, qty):
    return BookOrder(i, "x", side, price, qty)


def test_price_time_priority_and_partial_fill():
    book = OrderBook()
    book.add(order("a", Side.SELL, 101, 5))
    book.add(order("b", Side.SELL, 101, 5))
    book.add(order("c", Side.SELL, 100, 2))
    trades = []
    assert book.market(Side.BUY, 8, trades.append) == 8
    assert [(t.maker.order_id, t.price, t.quantity) for t in trades] == [
        ("c", 100, 2), ("a", 101, 5), ("b", 101, 1)]
    assert book.get("b").quantity == 4


def test_post_only_duplicate_and_bad_quantity():
    book = OrderBook()
    book.add(order("a", Side.SELL, 101, 5))
    assert not book.add(order("b", Side.BUY, 101, 1))
    with pytest.raises(ValueError):
        book.add(order("a", Side.SELL, 102, 1))
    with pytest.raises(ValueError):
        book.add(order("z", Side.BUY, 99, 0))
    assert book.cancel("a") and book.cancel("a") is None


def test_limit_sweep_stops_at_price():
    book = OrderBook()
    book.add(order("a", Side.BUY, 100, 5))
    book.add(order("b", Side.BUY, 98, 5))
    assert book.market(Side.SELL, 20, limit=99) == 5


ops = st.lists(st.tuples(st.sampled_from(["add", "market", "cancel"]), st.sampled_from(list(Side)),
                         st.integers(90, 110), st.integers(1, 20)), max_size=80)


@settings(max_examples=150, deadline=None)
@given(ops)
def test_book_never_crosses_and_conserves_quantity(actions):
    book, added, removed = OrderBook(), 0, 0
    for i, (kind, side, price, qty) in enumerate(actions):
        if kind == "add" and book.add(order(str(i), side, price, qty)):
            added += qty
        elif kind == "market":
            removed += book.market(side, qty)
        elif kind == "cancel":
            gone = book.cancel(str(price - 90))
            removed += gone.quantity if gone else 0
        bid, ask = book.best(Side.BUY), book.best(Side.SELL)
        assert bid is None or ask is None or bid < ask
    resting = sum(q for s in Side for _, q in book.depth(s, 100))
    assert added - removed == resting
