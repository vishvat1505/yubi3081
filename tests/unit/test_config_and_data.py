from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from market_maker.config import ROOT, load_config
from market_maker.market.paths import COLUMNS, load_csv, parse_csv

HEADER = ",".join(COLUMNS) + "\n"
GOOD = (HEADER + "09:30:00,99.00,101.00,500,450,100.00,100\n"
        "09:30:01,99.20,101.20,550,400,100.50,120\n")


def test_sample_and_example_rows_load():
    assert len(load_csv(ROOT / "data" / "market_data.csv", 0.01)) == 1800
    assert list(parse_csv(GOOD, 0.01).fundamental) == [10000, 10020]


@pytest.mark.parametrize("text", [
    "", "a,b\n1,2\n", HEADER, HEADER + "09:30:00,101,99,1,1,100,1\n" * 2,
    GOOD.replace("99.20", "nan"), GOOD.replace("550", "-1"), GOOD.replace("09:30:01", "09:29:00"),
    HEADER + "\r0", GOOD.replace("09:30:01", "<script>"), HEADER + "09:30:00,99\n09:30:01,99\n",
])
def test_bad_files_are_rejected(text):
    with pytest.raises(ValueError):
        parse_csv(text, 0.01)


@settings(max_examples=100, deadline=None)
@given(st.text(max_size=300))
def test_parser_only_raises_value_error(text):
    try:
        parse_csv(HEADER + text, 0.01)
    except ValueError:
        pass


def test_invalid_config_fails_fast():
    cfg = load_config()
    with pytest.raises(ValueError):
        cfg.with_strategy("nope")
    with pytest.raises(ValueError):
        replace(cfg, risk=replace(cfg.risk, max_order_quantity=1000)).validate()
