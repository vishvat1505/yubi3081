from market_maker.engine import run_session
from market_maker.evaluation.metrics import latency


def test_latency_and_throughput_floor(cfg, model):
    # Deliberately loose bounds: catches algorithmic regressions, not slow CI machines.
    stats = latency(run_session(cfg, model, cfg.scenarios["normal"], 1))
    assert stats["decision_p99_us"] < 5000
    assert stats["steps_per_second"] > 500
