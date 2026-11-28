# Data notes

## Phase 3 markouts (planned, not built)
Markouts need an option's fair value at t+N after each trade (e.g. N = 1 s, 10 s, 60 s).
Option quotes are only 5-minute snapshots, so the plan is:

- **Forward at t+N:** last futures trade price at or before t+N, from the dated future matching
  the option's `underlying_index`. Futures quotes are also 5-minute snapshots, so trades are the
  only source at this resolution. If that future has not traded recently, use the perpetual plus
  the latest snapshot basis.
- **IV:** held at the latest option snapshot at or before the trade time t (no lookahead).
- **Fair value at t+N:** Black-76 with that forward and that IV.

**Assumption and limitation:** IV is constant over the markout horizon, so markouts capture
toxicity from forward moves but not from vol moves.

## Possible later upgrade (not built)
Deribit's WebSocket mark price channel (`markprice.options.<index_name>`) streams option mark
prices and mark IV continuously. Recording it would remove the constant-IV assumption.
