from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class OrderIntent:
    """A simplified parent order for execution-policy research."""

    quantity: float
    side: str = "buy"
    participation_limit: float = 0.20

    def validate(self) -> None:
        if self.quantity <= 0:
            raise ValueError("quantity must be positive")
        if self.side not in {"buy", "sell"}:
            raise ValueError("side must be 'buy' or 'sell'")
        if not 0 < self.participation_limit <= 1:
            raise ValueError("participation_limit must be in (0, 1]")
