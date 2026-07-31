from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MarketState:
    """Compact state used to initialise a counterfactual market simulation."""

    mid_price: float
    annualised_volatility: float
    bid_ask_spread_bps: float
    available_liquidity: float
    order_imbalance: float = 0.0
    annualised_drift: float = 0.0

    def validate(self) -> None:
        if self.mid_price <= 0:
            raise ValueError("mid_price must be positive")
        if self.annualised_volatility < 0:
            raise ValueError("annualised_volatility cannot be negative")
        if self.bid_ask_spread_bps < 0:
            raise ValueError("bid_ask_spread_bps cannot be negative")
        if self.available_liquidity <= 0:
            raise ValueError("available_liquidity must be positive")
        if not -1.0 <= self.order_imbalance <= 1.0:
            raise ValueError("order_imbalance must be between -1 and 1")
