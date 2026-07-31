import torch

from aegis.risk.metrics import (
    build_risk_report,
    expected_shortfall,
    terminal_returns,
    value_at_risk,
)


def test_risk_metrics_are_ordered() -> None:
    returns = torch.tensor([-0.10, -0.05, 0.00, 0.02, 0.03])
    var = value_at_risk(returns, confidence=0.80)
    es = expected_shortfall(returns, confidence=0.80)
    assert es <= var


def test_risk_report_builds_from_price_paths() -> None:
    prices = torch.tensor(
        [
            [100.0, 101.0, 99.0],
            [100.0, 103.0, 104.0],
            [100.0, 98.0, 96.0],
        ]
    )
    report = build_risk_report(prices, confidence=0.95)
    assert isinstance(report.mean_return, float)
    assert terminal_returns(prices).shape == (3,)
