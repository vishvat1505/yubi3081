from dataclasses import replace

import pytest

from market_maker.config import Config, load_config
from market_maker.toxicity.model import RuleModel


@pytest.fixture(scope="session")
def cfg() -> Config:
    base = load_config()
    return replace(base, simulation=replace(base.simulation, duration=600))


@pytest.fixture(scope="session")
def model() -> RuleModel:
    return RuleModel()
