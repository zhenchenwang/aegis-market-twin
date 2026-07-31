import torch

from aegis.core.market_state import MarketState
from aegis.core.portfolio import OrderIntent
from aegis.core.scenario import ScenarioConfig
from aegis.execution.policies import (
    immediate_execution,
    twap_execution,
    vwap_execution,
)
from aegis.simulation.engine import CounterfactualMarketEngine


def test_execution_policies_return_path_level_results() -> None:
    state = MarketState(
        mid_price=100.0,
        annualised_volatility=0.2,
        bid_ask_spread_bps=2.0,
        available_liquidity=50_000.0,
    )
    scenario = ScenarioConfig(name="unit", paths=8, steps=20, seed=11)
    simulation = CounterfactualMarketEngine(torch.device("cpu")).simulate(
        state, scenario
    )
    order = OrderIntent(quantity=5_000.0)

    for report in (
        immediate_execution(simulation, order),
        twap_execution(simulation, order),
        vwap_execution(simulation, order),
    ):
        assert report.average_price.shape == (8,)
        assert report.fill_ratio.shape == (8,)
        assert torch.all(report.fill_ratio >= 0)
        assert torch.all(report.fill_ratio <= 1)
