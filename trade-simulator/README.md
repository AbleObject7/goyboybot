# Trade simulator

Takes one proposed long trade and one stock's daily bars, and returns what actually happened: fill, exit, exit reason, R multiple and net return after costs. Implements the seven rules of the task brief exactly; everything the brief leaves open is listed under **Assumptions** below.

Requires Python 3.10+ and pandas.

## Run the tests

```bash
pip install -r requirements.txt
python -m pytest
```

69 tests on handmade price series: the brief's worked example (plus its gap variant), each of rules 1 to 7, and the gaps in the specification.

## Usage

```python
import pandas as pd
from trade_simulator import Order, simulate_trade

# bars: index = ascending trading dates, columns = open, high, low, close
order = Order(
    signal_date="2024-01-02",
    order_type="limit",        # "market_open" | "limit" | "stop"
    order_price=100.0,         # not used for market_open
    valid_days=3,              # not used for market_open
    stop_distance=2.0,
    target_distance=4.0,
    max_hold=5,                # default 5
    cost_bps=5.0,              # default 5, per side
)
result = simulate_trade(bars, order)   # a plain dict with the same keys also works
result.exit_reason, result.r_multiple, result.net_return_pct
result.to_dict()                       # for building a trade table
```

`TradeResult` fields: `filled, entry_date, entry_price, stop_price, target_price, exit_date, exit_price, exit_reason, r_multiple, net_return_pct`. Fields that do not apply are `None`. `result["exit_reason"]` also works.

`simulate_trade(..., validate=False)` skips the whole-frame bar checks (for speed once data is clean). Order checks always run.

## Assumptions (where the brief is silent)

1. **The price series ends before the outcome is known.** The result has `exit_reason = "incomplete"`:
   - an order whose validity window is not fully covered by the data and has not filled yet (`filled = False`);
   - a market order signalled on the last bar (`filled = False`);
   - a filled trade that has not hit a barrier and has fewer than `max_hold` sessions of data (`filled = True`, entry fields set, exit fields `None`).

   It is never reported as `not_filled` or forced into a time exit, because either would silently bias results. `not_filled` means the whole window was in the data and nothing filled. A trade that hits a barrier before the data ends is complete as normal. Downstream code should drop or count `incomplete` rows.
2. **Units of `net_return_pct`.** It is the rule 7 formula as a fraction (`0.039` means +3.9%), despite the "pct" in the name. This matches the formula in the brief; the worked example's "+3.90%" is 0.0390.
3. **Gap and range order on a normal day.** The open is the first price of the day, so it is decided first: open at or below the stop exits at the open, then open at or above the target exits at the open, then the range is checked. A day that opens above the target and later crashes through the stop is a target exit at the open; a day that opens below the stop and later rallies through the target is a stop exit at the open. Rule 4 (stop wins) applies when the open is inside the barriers and the range touches both.
4. **Fill day of a limit or stop order: the exit is at the stop price, never the open.** Rule 5 says the stop counts if the low reaches it. A buy stop can open below the position's stop and then rally to trigger (for example open 97, stop order at 100, stop-loss at 98). The open came before the entry, so the gap rule cannot apply; the exit is at the stop price. The fill-day stop exit has `exit_date == entry_date`.
5. **Market orders:** the entry day is checked normally against both barriers, since the rest of the bar comes after the open (as the brief says). A gap exit on the entry day is impossible by construction.
6. **`max_hold = 1`:** exit at the close of the entry day if the stop was not hit. On a limit or stop fill day the target is ignored, so it ends as a time exit.
7. **"Sessions" are rows in `bars`.** Missing rows (halts, data holes) are not detected; the caller supplies a clean trading calendar.
8. **Barrier prices are rounded to 10 decimals** (`entry - stop_distance`, `entry + target_distance`) so floating-point noise (e.g. `100.1 - 2 != 98.1`) cannot flip a touch that is exact in decimal terms. Fill and exit prices that come from the data are used unchanged.
9. **A stop price at or below zero** (stop distance larger than the entry price) is allowed and simply cannot be reached.
10. **`valid_days` and `order_price` are ignored for `market_open`**, including validation.
11. **Bar checks (raise `ValueError`):** missing columns, index not unique and ascending, NaN prices, non-positive prices, `high < low`, `signal_date` not in the index. It does not check that open and close lie inside the high–low range.
12. **Order checks (raise `ValueError`):** unknown `order_type`, non-positive `stop_distance` or `target_distance`, `max_hold` or `valid_days` not an integer >= 1, negative `cost_bps`, missing or non-positive `order_price` for limit and stop orders.
13. **Exit reason naming:** the exit reason for the stop-loss is the string `"stop"`, the same spelling as the stop *order type*. In code the constants are `STOP` (order type) and `STOP_LOSS` (exit reason).
14. **Stateless.** One call simulates one order independently. One-position-per-ticker and signal-skipping logic belong to the portfolio layer, not here.
