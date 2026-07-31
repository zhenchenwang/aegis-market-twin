import torch


def temporary_impact_bps(
    child_quantity: torch.Tensor,
    available_liquidity: torch.Tensor,
    coefficient: float = 12.0,
    exponent: float = 0.60,
) -> torch.Tensor:
    """Simplified concave market-impact model in basis points."""
    participation = torch.clamp(
        child_quantity.abs() / torch.clamp(available_liquidity, min=1.0),
        min=0.0,
    )
    return coefficient * torch.pow(participation, exponent)
