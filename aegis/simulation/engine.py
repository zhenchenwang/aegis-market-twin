from dataclasses import dataclass

import torch

from aegis.core.market_state import MarketState
from aegis.core.scenario import ScenarioConfig


@dataclass(frozen=True, slots=True)
class SimulationResult:
    prices: torch.Tensor
    volumes: torch.Tensor
    spreads_bps: torch.Tensor
    liquidity: torch.Tensor
    scenario_name: str
    device: str

    @property
    def paths(self) -> int:
        return int(self.prices.shape[0])

    @property
    def steps(self) -> int:
        return int(self.prices.shape[1])


class CounterfactualMarketEngine:
    """GPU-batched stochastic market simulator.

    The current implementation is deliberately transparent. It combines
    geometric diffusion, stochastic liquidity, variable spreads, volume
    seasonality, and optional jump shocks. It is a research baseline, not a
    calibrated exchange simulator.
    """

    TRADING_SECONDS_PER_YEAR = 252 * 6.5 * 60 * 60

    def __init__(self, device: torch.device) -> None:
        self.device = device

    def simulate(
        self,
        state: MarketState,
        scenario: ScenarioConfig,
    ) -> SimulationResult:
        state.validate()
        scenario.validate()

        generator = torch.Generator(device=self.device)
        generator.manual_seed(scenario.seed)

        dtype = torch.float32
        dt = scenario.step_seconds / self.TRADING_SECONDS_PER_YEAR
        vol = state.annualised_volatility * scenario.volatility_multiplier
        drift = state.annualised_drift + scenario.drift_shift

        normal_shocks = torch.randn(
            scenario.paths,
            scenario.steps - 1,
            device=self.device,
            dtype=dtype,
            generator=generator,
        )

        increments = (
            (drift - 0.5 * vol**2) * dt
            + vol * (dt**0.5) * normal_shocks
        )

        if scenario.jump_probability > 0:
            jump_draws = torch.rand(
                scenario.paths,
                scenario.steps - 1,
                device=self.device,
                dtype=dtype,
                generator=generator,
            )
            jump_mask = jump_draws < scenario.jump_probability
            jump_sizes = (
                scenario.jump_mean
                + scenario.jump_std
                * torch.randn(
                    scenario.paths,
                    scenario.steps - 1,
                    device=self.device,
                    dtype=dtype,
                    generator=generator,
                )
            )
            increments = increments + jump_mask * jump_sizes

        log_price = torch.empty(
            scenario.paths, scenario.steps, device=self.device, dtype=dtype
        )
        log_price[:, 0] = torch.log(
            torch.tensor(state.mid_price, device=self.device, dtype=dtype)
        )
        log_price[:, 1:] = log_price[:, :1] + torch.cumsum(increments, dim=1)
        prices = torch.exp(log_price)

        time_axis = torch.linspace(
            0, 1, scenario.steps, device=self.device, dtype=dtype
        )
        u_shape = 0.75 + 1.25 * torch.abs(time_axis - 0.5)
        base_volume = state.available_liquidity * scenario.liquidity_multiplier
        volume_noise = torch.exp(
            0.25
            * torch.randn(
                scenario.paths,
                scenario.steps,
                device=self.device,
                dtype=dtype,
                generator=generator,
            )
        )
        volumes = torch.clamp(base_volume * u_shape * volume_noise, min=1.0)

        liquidity_noise = torch.exp(
            0.15
            * torch.randn(
                scenario.paths,
                scenario.steps,
                device=self.device,
                dtype=dtype,
                generator=generator,
            )
        )
        liquidity = torch.clamp(
            state.available_liquidity
            * scenario.liquidity_multiplier
            * liquidity_noise,
            min=1.0,
        )

        imbalance_pressure = 1.0 + 0.35 * abs(state.order_imbalance)
        spread_noise = torch.exp(
            0.10
            * torch.randn(
                scenario.paths,
                scenario.steps,
                device=self.device,
                dtype=dtype,
                generator=generator,
            )
        )
        spreads_bps = torch.clamp(
            state.bid_ask_spread_bps
            * imbalance_pressure
            * spread_noise
            / scenario.liquidity_multiplier,
            min=0.01,
        )

        return SimulationResult(
            prices=prices,
            volumes=volumes,
            spreads_bps=spreads_bps,
            liquidity=liquidity,
            scenario_name=scenario.name,
            device=str(self.device),
        )
