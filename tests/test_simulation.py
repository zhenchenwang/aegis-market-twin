import torch

from aegis.core.market_state import MarketState
from aegis.core.scenario import ScenarioConfig
from aegis.simulation.engine import CounterfactualMarketEngine


def test_simulation_shapes_and_positive_prices() -> None:
    state = MarketState(
        mid_price=100.0,
        annualised_volatility=0.2,
        bid_ask_spread_bps=2.0,
        available_liquidity=10_000.0,
    )
    scenario = ScenarioConfig(name="unit", paths=8, steps=16, seed=7)
    result = CounterfactualMarketEngine(torch.device("cpu")).simulate(
        state, scenario
    )

    assert result.prices.shape == (8, 16)
    assert result.volumes.shape == (8, 16)
    assert result.spreads_bps.shape == (8, 16)
    assert torch.all(result.prices > 0)
    assert torch.all(result.volumes > 0)
