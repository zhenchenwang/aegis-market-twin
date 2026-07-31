from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from aegis.core.market_state import MarketState
from aegis.core.portfolio import OrderIntent
from aegis.core.scenario import ScenarioConfig
from aegis.diagnostics.hardware import inspect_hardware, resolve_device
from aegis.execution.policies import (
    immediate_execution,
    twap_execution,
    vwap_execution,
)
from aegis.risk.metrics import build_risk_report
from aegis.simulation.engine import CounterfactualMarketEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a GPU-batched counterfactual market simulation."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/development.yaml"),
        help="Development configuration file.",
    )
    parser.add_argument(
        "--scenario",
        type=Path,
        default=Path("configs/scenarios/liquidity_shock.yaml"),
        help="Scenario YAML file.",
    )
    return parser.parse_args()


def load_runtime_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def main() -> None:
    args = parse_args()
    runtime = load_runtime_config(args.config)

    hardware = inspect_hardware()
    device = resolve_device(runtime.get("device", "auto"))

    state = MarketState(**runtime["market_state"])
    order = OrderIntent(**runtime["order"])
    scenario = ScenarioConfig.from_yaml(args.scenario)

    engine = CounterfactualMarketEngine(device)
    simulation = engine.simulate(state, scenario)

    reports = [
        immediate_execution(simulation, order),
        twap_execution(simulation, order),
        vwap_execution(simulation, order),
    ]
    risk = build_risk_report(simulation.prices, confidence=0.95)

    print("\nAegis Market Twin")
    print("=" * 60)
    print(f"Device:   {device}")
    if hardware.cuda_device_name:
        print(f"GPU:      {hardware.cuda_device_name}")
        print(f"VRAM:     {hardware.total_vram_gb:.2f} GB")
    print(f"Scenario: {scenario.name}")
    print(f"Paths:    {simulation.paths}")
    print(f"Steps:    {simulation.steps}")

    print("\nExecution comparison")
    print("-" * 60)
    for report in reports:
        summary = report.summary()
        print(
            f"{summary['policy']:<10} | "
            f"mean shortfall: {summary['mean_shortfall_bps']:>9.3f} bps | "
            f"fill ratio: {summary['mean_fill_ratio']:.4f} | "
            f"impact: {summary['mean_market_impact_bps']:.3f} bps"
        )

    print("\nPortfolio risk")
    print("-" * 60)
    print(f"Mean return:            {risk.mean_return: .6f}")
    print(f"Terminal volatility:    {risk.volatility: .6f}")
    print(f"Mean maximum drawdown:  {risk.maximum_drawdown: .6f}")
    print(f"95% Value at Risk:      {risk.value_at_risk: .6f}")
    print(f"95% Expected Shortfall: {risk.expected_shortfall: .6f}")
    print()


if __name__ == "__main__":
    main()
