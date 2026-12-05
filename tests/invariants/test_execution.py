import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from market_maker.common.types import MICRO, ExecutionReport, InvariantViolation, OrderStatus, Side
from market_maker.config import load_config
from market_maker.execution.accounting import Account
from market_maker.execution.order_manager import OrderManager
from market_maker.risk.kill_switch import KillState
from market_maker.risk.manager import RiskManager


def setup(qty=10, side=Side.BUY):
    oms = OrderManager(Account(0, 0, 0.0, 100))
    order = oms.create(side, 100, qty, 0, "t")
    oms.accepted(order)
    return oms, order


def report(order, exec_id, qty):
    return ExecutionReport(exec_id, order.order_id, order.side, order.price, qty, 0)


def test_duplicate_execution_changes_nothing():
    oms, order = setup()
    r = report(order, "E1", 4)
    assert oms.on_execution(r) == 0
    before = (oms.account.cash, oms.account.inventory, order.filled)
    for _ in range(5):
        assert oms.on_execution(r) is None
    assert before == (oms.account.cash, oms.account.inventory, order.filled) == (-400 * MICRO, 4, 4)
    assert order.status is OrderStatus.PARTIALLY_FILLED


def test_overfill_and_fill_after_terminal_raise():
    oms, order = setup()
    with pytest.raises(InvariantViolation):
        oms.on_execution(report(order, "E1", 11))
    oms.on_execution(report(order, "E2", 10))
    with pytest.raises(InvariantViolation):
        oms.on_execution(report(order, "E3", 1))
    assert oms.account.inventory == 10


def test_fill_during_pending_cancel_is_accounted():
    oms, order = setup()
    oms.request_cancel(order)
    oms.on_execution(report(order, "E1", 3))
    assert order.status is OrderStatus.PENDING_CANCEL and oms.open_quantity(Side.BUY) == 7
    oms.cancel_ack(order.order_id)
    assert order.status is OrderStatus.CANCELLED and oms.open_quantity(Side.BUY) == 0


@settings(max_examples=200, deadline=None)
@given(st.lists(st.tuples(st.sampled_from(list(Side)), st.integers(1, 10), st.integers(0, 10),
                          st.booleans()), max_size=100))
def test_inventory_never_exceeds_limit_under_any_fill_pattern(actions):
    cfg = load_config()
    risk, account = RiskManager(cfg), Account(0, 0, 0.1, 100)
    oms = OrderManager(account)
    for i, (side, qty, fill, cancel) in enumerate(actions):
        if risk.check_order(side, 10000, qty, account.inventory, oms.open_quantity(side),
                            10000.0, 0) is None:
            oms.accepted(oms.create(side, 10000, qty, i, "t"))
        for order in list(oms.live.values()):
            n = min(fill, order.remaining)
            if n:
                oms.on_execution(report(order, f"{i}-{order.order_id}", n))
            if cancel and order.order_id in oms.live and i % 3 == 0:
                oms.cancel_ack(order.order_id)
            assert abs(account.inventory) <= 100


@pytest.mark.parametrize("kwargs,reason", [
    (dict(quantity=0), "order_quantity"), (dict(quantity=11), "order_quantity"),
    (dict(price=0), "price_band"), (dict(price=20000), "price_band"),
    (dict(data_age=99), "stale_data"), (dict(mid=None), "stale_data"),
    (dict(inventory=95), "inventory_limit"), (dict(open_same_side=95), "inventory_limit"),
])
def test_risk_rejections(kwargs, reason):
    args = dict(side=Side.BUY, price=10000, quantity=10, inventory=0, open_same_side=0,
                mid=10000.0, data_age=0)
    assert RiskManager(load_config()).check_order(**{**args, **kwargs}) == reason


def test_kill_switch_latches_and_requires_explicit_recovery():
    risk = RiskManager(load_config())
    base = 10_000_000 * MICRO
    risk.update_equity(base)
    assert risk.update_equity(base - 60_000 * MICRO)  # 600 currency units > max_loss
    risk.update_equity(base)
    assert risk.kill.state is KillState.HALTED
    assert risk.check_order(Side.BUY, 10000, 1, 0, 0, 10000.0, 0) == "kill_switch"
    risk.kill.health_check(True, True)
    assert risk.kill.state is KillState.HALTED
    with pytest.raises(ValueError):
        risk.kill.reset("")
    risk.kill.reset("operator")
    risk.kill.health_check(False, True)
    assert risk.kill.state is KillState.RECOVERY
    risk.kill.health_check(True, True)
    assert risk.kill.state is KillState.ACTIVE
