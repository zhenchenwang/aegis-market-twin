from dataclasses import dataclass

import torch

from aegis.core.portfolio import OrderIntent
from aegis.execution.impact import temporary_impact_bps
from aegis.simulation.engine import SimulationResult


@dataclass(frozen=True, slots=True)
class ExecutionReport:
    policy: str
    average_price: torch.Tensor
    implementation_shortfall_bps: torch.Tensor
    fill_ratio: torch.Tensor
    market_impact_bps: torch.Tensor

    def summary(self) -> dict[str, float | str]:
        return {
            "policy": self.policy,
            "mean_shortfall_bps": float(
                self.implementation_shortfall_bps.mean().item()
            ),
            "mean_fill_ratio": float(self.fill_ratio.mean().item()),
            "mean_market_impact_bps": float(self.market_impact_bps.mean().item()),
        }


def _evaluate_schedule(
    simulation: SimulationResult,
    order: OrderIntent,
    schedule: torch.Tensor,
    policy_name: str,
) -> ExecutionReport:
    order.validate()
    paths, steps = simulation.prices.shape

    if schedule.shape != (paths, steps):
        raise ValueError(
            f"schedule must have shape {(paths, steps)}, got {tuple(schedule.shape)}"
        )

    side_sign = 1.0 if order.side == "buy" else -1.0
    max_child = simulation.volumes * order.participation_limit
    child_orders = torch.minimum(schedule, max_child)
    filled_quantity = child_orders.sum(dim=1)
    fill_ratio = torch.clamp(filled_quantity / order.quantity, max=1.0)

    impact_bps = temporary_impact_bps(
        child_orders, simulation.liquidity
    )
    half_spread_bps = simulation.spreads_bps / 2.0
    all_in_cost_bps = side_sign * (half_spread_bps + impact_bps)
    execution_prices = simulation.prices * (1.0 + all_in_cost_bps / 10_000.0)

    notional = (execution_prices * child_orders).sum(dim=1)
    average_price = notional / torch.clamp(filled_quantity, min=1e-12)
    arrival_price = simulation.prices[:, 0]
    implementation_shortfall_bps = (
        side_sign * (average_price / arrival_price - 1.0) * 10_000.0
    )

    weighted_impact = (
        impact_bps * child_orders
    ).sum(dim=1) / torch.clamp(filled_quantity, min=1e-12)

    return ExecutionReport(
        policy=policy_name,
        average_price=average_price,
        implementation_shortfall_bps=implementation_shortfall_bps,
        fill_ratio=fill_ratio,
        market_impact_bps=weighted_impact,
    )


def immediate_execution(
    simulation: SimulationResult,
    order: OrderIntent,
) -> ExecutionReport:
    schedule = torch.zeros_like(simulation.prices)
    schedule[:, 0] = order.quantity
    return _evaluate_schedule(simulation, order, schedule, "Immediate")


def twap_execution(
    simulation: SimulationResult,
    order: OrderIntent,
) -> ExecutionReport:
    paths, steps = simulation.prices.shape
    schedule = torch.full(
        (paths, steps),
        fill_value=order.quantity / steps,
        device=simulation.prices.device,
        dtype=simulation.prices.dtype,
    )
    return _evaluate_schedule(simulation, order, schedule, "TWAP")


def vwap_execution(
    simulation: SimulationResult,
    order: OrderIntent,
) -> ExecutionReport:
    weights = simulation.volumes / torch.clamp(
        simulation.volumes.sum(dim=1, keepdim=True), min=1e-12
    )
    schedule = weights * order.quantity
    return _evaluate_schedule(simulation, order, schedule, "VWAP")
