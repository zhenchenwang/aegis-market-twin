# Aegis Market Twin

**GPU-Native Generative Market Simulation, Execution Intelligence and Portfolio Risk Research**

> Do not predict one future. Simulate possible market futures before capital is committed.

Aegis Market Twin is an experimental institutional research environment for counterfactual market simulation, execution-policy evaluation, and portfolio-risk analysis.

The project focuses on distributions of possible market states rather than single-point price prediction.

## Project status

- **Stage:** Early research prototype
- **Current scope:** Counterfactual simulation, execution baselines, and risk analytics
- **Reference hardware:** NVIDIA RTX 5070 Ti, 16 GB VRAM
- **Fallback mode:** CPU execution is supported for development
- **Live trading:** Not supported
- **Investment use:** Research and educational use only

## Current capabilities

- GPU-parallel generation of counterfactual market paths
- Configurable volatility, liquidity, drift, and jump shocks
- Immediate, TWAP, and VWAP execution baselines
- Simplified market-impact and slippage modelling
- Drawdown, Value at Risk, and Expected Shortfall metrics
- YAML-driven scenarios
- Deterministic seeds and reproducible experiment summaries
- Automated tests and GitHub Actions CI

## Architecture

```text
Initial Market State
        │
        ▼
Scenario Configuration
        │
        ├── Volatility shocks
        ├── Liquidity shocks
        ├── Drift shifts
        └── Jump events
        │
        ▼
GPU-Parallel Counterfactual Worlds
        │
        ▼
Execution Policies
        ├── Immediate
        ├── TWAP
        └── VWAP
        │
        ▼
Risk and Execution Evaluation
        ├── Slippage
        ├── Market impact
        ├── Maximum drawdown
        ├── Value at Risk
        └── Expected shortfall
```

## Quick start

Python 3.11 or later is recommended.

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
pip install -e .[dev]
python examples/run_counterfactual_simulation.py
```

Linux or macOS:

```bash
source .venv/bin/activate
pip install -e .[dev]
python examples/run_counterfactual_simulation.py
```

Run a named scenario:

```bash
python examples/run_counterfactual_simulation.py \
  --scenario configs/scenarios/liquidity_shock.yaml
```

Run tests:

```bash
pytest
```

## Example output

```text
Aegis Market Twin
Device: cuda
Scenario: liquidity_shock
Paths: 512
Steps: 300

Execution comparison
------------------------------------------------------------
Immediate | mean shortfall: 12.41 bps | fill ratio: 1.000
TWAP      | mean shortfall:  8.73 bps | fill ratio: 0.997
VWAP      | mean shortfall:  7.95 bps | fill ratio: 0.994

Portfolio risk
------------------------------------------------------------
Mean return:           -0.0003
Maximum drawdown:       0.0471
95% Value at Risk:     -0.0217
95% Expected Shortfall:-0.0304
```

The exact values depend on the seed, scenario, hardware, and installed PyTorch build.

## Reference workload

| Parameter | Research configuration |
|---|---:|
| Parallel market worlds | 512–4,096 |
| Scenario horizon | 180–1,000 steps |
| Execution policies | 3 currently implemented |
| Tensor precision | FP32 by default |
| Reference GPU | RTX 5070 Ti, 16 GB |
| Lower-resource mode | Fewer paths and shorter horizons |

## Repository map

```text
aegis-market-twin/
├── aegis/
│   ├── core/
│   ├── diagnostics/
│   ├── execution/
│   ├── risk/
│   └── simulation/
├── configs/
│   └── scenarios/
├── examples/
├── research/
├── tests/
└── .github/workflows/
```

## Research direction

The public prototype intentionally concentrates on reproducible simulation primitives. Longer-term research directions are documented separately and include:

- Limit-order-book replay
- Learned market-state representations
- Conditional order-flow generation
- Cross-asset contagion modelling
- Execution-policy learning
- Model-risk monitoring
- Counterfactual portfolio evaluation

See [`research/RESEARCH_ROADMAP.md`](research/RESEARCH_ROADMAP.md).

## Limitations

This repository does not currently provide:

- Live brokerage connectivity
- Exchange-certified market-data adapters
- Production order management
- Real-time risk certification
- Validated alpha signals
- Claims of profitability or market outperformance

Simulation outputs are model-dependent and should not be interpreted as forecasts.

## Notice

No open-source licence is granted at this stage. See [`LICENSE_NOTICE.md`](LICENSE_NOTICE.md).
