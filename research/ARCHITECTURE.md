# Aegis Market Twin architecture

## Status

Early research prototype.

## Design objective

Aegis separates market-state representation, scenario generation, execution-policy evaluation, and risk aggregation so that each layer can evolve independently.

## Layer 1 — Market-state representation

The public prototype begins with a compact market state:

- mid-price
- annualised volatility
- spread
- available liquidity
- order-flow imbalance
- drift

Future representations may include event streams, cross-asset context, and learned latent state.

## Layer 2 — Scenario configuration

Scenario files define controlled perturbations rather than embedding assumptions in code. Current controls include:

- volatility multiplier
- liquidity multiplier
- drift shift
- jump probability
- jump distribution
- path count
- simulation horizon
- random seed

## Layer 3 — GPU-parallel market worlds

The engine generates a tensor with shape:

```text
[number of paths, number of time steps]
```

Parallel tensor operations allow large batches of counterfactual paths to be simulated on a CUDA device.

## Layer 4 — Execution policies

The first public baselines are:

- immediate execution
- TWAP
- VWAP

Each policy is evaluated against simulated volume, spread, liquidity, and market impact.

## Layer 5 — Risk aggregation

The first public risk layer reports:

- terminal return distribution
- terminal volatility
- maximum drawdown
- Value at Risk
- Expected Shortfall

## Layer 6 — Governance and reproducibility

The prototype includes:

- explicit configuration files
- deterministic random seeds
- typed state objects
- validation
- tests
- clear separation between implemented features and research directions

## Non-goals of the first release

The first release is not:

- a live trading system
- an exchange simulator
- a brokerage adapter
- a validated price-forecasting model
- a source of investment advice
