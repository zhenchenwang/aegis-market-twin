from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Parameters controlling a batch of counterfactual market worlds."""

    name: str
    paths: int
    steps: int
    step_seconds: int = 1
    volatility_multiplier: float = 1.0
    liquidity_multiplier: float = 1.0
    drift_shift: float = 0.0
    jump_probability: float = 0.0
    jump_mean: float = 0.0
    jump_std: float = 0.0
    seed: int = 42

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("scenario name cannot be blank")
        if self.paths <= 0:
            raise ValueError("paths must be positive")
        if self.steps <= 1:
            raise ValueError("steps must be greater than 1")
        if self.step_seconds <= 0:
            raise ValueError("step_seconds must be positive")
        if self.volatility_multiplier < 0:
            raise ValueError("volatility_multiplier cannot be negative")
        if self.liquidity_multiplier <= 0:
            raise ValueError("liquidity_multiplier must be positive")
        if not 0.0 <= self.jump_probability <= 1.0:
            raise ValueError("jump_probability must be between 0 and 1")
        if self.jump_std < 0:
            raise ValueError("jump_std cannot be negative")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ScenarioConfig":
        raw: dict[str, Any]
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        scenario = cls(**raw)
        scenario.validate()
        return scenario
