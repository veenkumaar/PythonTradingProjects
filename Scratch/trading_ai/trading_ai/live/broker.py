from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict
from datetime import datetime

@dataclass
class Order:
    symbol: str
    side: str  # 'BUY' or 'SELL'
    quantity: float
    price: float | None = None
    timestamp: datetime = field(default_factory=datetime.utcnow)


class AbstractBroker:
    def submit_order(self, order: Order):  # pragma: no cover - interface
        raise NotImplementedError

    def get_positions(self) -> Dict[str, float]:  # pragma: no cover - interface
        raise NotImplementedError


class PaperBroker(AbstractBroker):
    def __init__(self, starting_cash: float = 100_000.0):
        self.cash = starting_cash
        self.positions: Dict[str, float] = {}
        self.trades: List[Order] = []

    def submit_order(self, order: Order):
        # Simplified: market fill at provided price or placeholder 0
        fill_price = order.price if order.price is not None else 0.0
        if order.side == 'BUY':
            self.cash -= fill_price * order.quantity
            self.positions[order.symbol] = self.positions.get(order.symbol, 0.0) + order.quantity
        else:
            self.cash += fill_price * order.quantity
            self.positions[order.symbol] = self.positions.get(order.symbol, 0.0) - order.quantity
        self.trades.append(order)

    def get_positions(self) -> Dict[str, float]:
        return dict(self.positions)

    def equity(self, price_map: Dict[str, float]) -> float:
        pos_val = sum(q * price_map.get(sym, 0.0) for sym, q in self.positions.items())
        return self.cash + pos_val
