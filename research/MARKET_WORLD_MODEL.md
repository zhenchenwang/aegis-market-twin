# Toward a generative market world model

**Status:** Research direction  
**Implementation maturity:** Exploratory

## Motivation

A deterministic backtest evaluates a strategy against one realised historical sequence. A market world model would instead represent a distribution of plausible future states conditioned on current information.

The intended research question is:

> Can heterogeneous market information be compressed into a reusable state representation from which calibrated, liquidity-aware and execution-conditioned futures can be generated?

## Candidate representation

A future market-state encoder may combine:

- limit-order-book events
- trades and quote changes
- realised volatility
- liquidity surfaces
- cross-asset relationships
- market regime indicators
- textual event embeddings
- portfolio and execution context

## Candidate generative objectives

- next-event likelihood
- multi-horizon state forecasting
- conditional order-flow generation
- liquidity-response modelling
- cross-asset contagion
- uncertainty calibration
- counterfactual trajectory generation

## Execution-conditioned rollouts

The long-term architecture should allow simulated futures to depend on a proposed execution policy. This is necessary because sufficiently large orders can alter spread, queue state, liquidity, and short-horizon price formation.

## Research risks

- simulation realism does not guarantee decision usefulness
- calibration may fail under structural breaks
- generated paths may underrepresent rare events
- textual signals may introduce latency and leakage
- high-fidelity order-book models may be computationally expensive
- model outputs may be mistaken for forecasts

## Public implementation boundary

The current public prototype contains transparent stochastic simulation primitives only. Learned world-model components are not represented as completed functionality.
