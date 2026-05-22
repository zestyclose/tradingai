import random
from decimal import Decimal

from tradingai.backtest.engine import Order


def buy_and_hold_strategy(state: dict, bar) -> Order | None:
    if state["bar_index"] == 0 and state["position_side"] == 0:
        return Order(side=+1, size_quote=state["cash"] * Decimal("0.99"))
    return None


def make_random_strategy(seed: int, p_action: Decimal = Decimal("0.001")):
    rng = random.Random(seed)

    def strat(state: dict, bar) -> Order | None:
        if Decimal(str(rng.random())) > p_action:
            return None
        if state["position_side"] == 0:
            return Order(
                side=rng.choice([+1, -1]),
                size_quote=state["cash"] * Decimal("0.10"),
            )
        else:
            return Order(
                side=-state["position_side"],
                size_quote=state["position_size_quote"],
            )

    return strat
