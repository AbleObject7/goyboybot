"""demo_v1 with a 30-day breakout instead of 20 (README 6.7: a change = a new file)."""
from strategies.demo_v1 import PARAMS as V1_PARAMS
from strategies.demo_v1 import Strategy as V1Strategy

STRATEGY = {"name": "demo", "version": 2, "parent": "demo_v1.py",
            "description": "demo_v1 with a 30-day breakout"}
PARAMS = {**V1_PARAMS, "lookback": 30}


class Strategy(V1Strategy):
    pass
