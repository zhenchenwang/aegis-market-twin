from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class RiskReport:
    mean_return: float
    volatility: float
    maximum_drawdown: float
    value_at_risk: float
    expected_shortfall: float
    confidence: float

    def as_dict(self) -> dict[str, float]:
        return {
            "mean_return": self.mean_return,
            "volatility": self.volatility,
            "maximum_drawdown": self.maximum_drawdown,
            "value_at_risk": self.value_at_risk,
            "expected_shortfall": self.expected_shortfall,
            "confidence": self.confidence,
        }


def terminal_returns(prices: torch.Tensor) -> torch.Tensor:
    if prices.ndim != 2:
        raise ValueError("prices must be a two-dimensional [paths, steps] tensor")
    return prices[:, -1] / prices[:, 0] - 1.0


def maximum_drawdown(prices: torch.Tensor) -> torch.Tensor:
    running_peak = torch.cummax(prices, dim=1).values
    drawdowns = prices / torch.clamp(running_peak, min=1e-12) - 1.0
    return drawdowns.min(dim=1).values


def value_at_risk(
    returns: torch.Tensor, confidence: float = 0.95
) -> torch.Tensor:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    return torch.quantile(returns, 1.0 - confidence)


def expected_shortfall(
    returns: torch.Tensor, confidence: float = 0.95
) -> torch.Tensor:
    threshold = value_at_risk(returns, confidence)
    tail = returns[returns <= threshold]
    if tail.numel() == 0:
        return threshold
    return tail.mean()


def build_risk_report(
    prices: torch.Tensor, confidence: float = 0.95
) -> RiskReport:
    returns = terminal_returns(prices)
    drawdowns = maximum_drawdown(prices)
    return RiskReport(
        mean_return=float(returns.mean().item()),
        volatility=float(returns.std(unbiased=False).item()),
        maximum_drawdown=float(drawdowns.mean().item()),
        value_at_risk=float(value_at_risk(returns, confidence).item()),
        expected_shortfall=float(expected_shortfall(returns, confidence).item()),
        confidence=confidence,
    )
