-- Raw Deribit tables. Values are stored exactly as the API returns them, in Deribit's units.
-- Timestamps: BIGINT milliseconds since Unix epoch, UTC.
-- Missing values (e.g. an empty bid) are NULL, never 0.
-- IV columns end in _pct because Deribit returns percent (57.29 = 0.5729 as a decimal).
-- Derived quantities (T, mid, our IV, USD values) are NOT stored here; they belong in src/clean/.
-- Idempotent: safe to run repeatedly.

-- One row per execution of one collector job for one currency. Used for gap detection.
CREATE TABLE IF NOT EXISTS collector_runs (
    run_id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    job               TEXT    NOT NULL,  -- allowed values: see collector_runs_job_check below
    currency          TEXT    NOT NULL CHECK (currency IN ('BTC', 'ETH')),
    scheduled_ts_ms   BIGINT  NOT NULL,  -- live jobs: 5-minute grid slot; backfill jobs: UTC day start
    started_ts_ms     BIGINT  NOT NULL,  -- collector clock, UTC
    finished_ts_ms    BIGINT,            -- NULL while running; stays NULL if the process crashed
    status            TEXT    NOT NULL CHECK (status IN ('running', 'ok', 'partial', 'failed')),
    n_requests        INTEGER NOT NULL DEFAULT 0,
    n_errors          INTEGER NOT NULL DEFAULT 0,
    n_rows            INTEGER NOT NULL DEFAULT 0,  -- rows inserted (duplicates skipped are not counted)
    trades_from_ts_ms BIGINT,            -- trades job only: requested window start (inclusive)
    trades_to_ts_ms   BIGINT,            -- trades job only: requested window end (inclusive)
    trades_truncated  BOOLEAN,           -- trades job only: TRUE if paging stopped before the window end
    error             TEXT,              -- error type and message; never credentials
    code_version      TEXT,              -- short git commit hash read from .git files; 'unknown' if unreadable.
                                         -- Before 2026-11-30: '+dirty' suffix if uncommitted changes, NULL if git failed
    UNIQUE (job, currency, scheduled_ts_ms)
);
-- Job values. Dropped and re-added so that re-running this file updates an existing table.
-- Live (5-minute): instruments, quotes, trades, index.
-- Backfill (one row per UTC day): backfill_option_trades, backfill_futures_bars, backfill_perp_bars.
-- n_rows on a redone backfill day counts only rows new in that attempt, not the day's total.
ALTER TABLE collector_runs DROP CONSTRAINT IF EXISTS collector_runs_job_check;
ALTER TABLE collector_runs ADD CONSTRAINT collector_runs_job_check CHECK (job IN (
    'instruments', 'quotes', 'trades', 'index',
    'backfill_option_trades', 'backfill_futures_bars', 'backfill_perp_bars'));

-- Contract specifications. Rows are never deleted; delisted/expired instruments get is_active = FALSE.
CREATE TABLE IF NOT EXISTS instruments (
    instrument_id       INTEGER PRIMARY KEY,           -- Deribit's integer id
    instrument_name     TEXT    NOT NULL UNIQUE,       -- e.g. BTC-25DEC26-84000-C
    kind                TEXT    NOT NULL CHECK (kind IN ('option', 'future')),
    base_currency       TEXT    NOT NULL,              -- BTC or ETH
    settlement_currency TEXT    NOT NULL,              -- BTC or ETH for inverse contracts
    instrument_type     TEXT    NOT NULL,              -- 'reversed' (inverse, coin-settled) or 'linear'
    option_type         TEXT    CHECK (option_type IN ('call', 'put')),  -- NULL for futures
    strike              DOUBLE PRECISION,              -- USD; NULL for futures
    expiration_ts_ms    BIGINT  NOT NULL,              -- ms; perpetual uses placeholder 32503708800000 (year 3000)
    settlement_period   TEXT    NOT NULL,              -- 'day', 'week', 'month', 'perpetual'
    creation_ts_ms      BIGINT  NOT NULL,              -- listing time on Deribit
    tick_size           DOUBLE PRECISION NOT NULL,     -- coin for options, USD for futures
    tick_size_steps     JSONB,                         -- larger tick above a price threshold, raw from API
    contract_size       DOUBLE PRECISION NOT NULL,     -- options: coin per contract (1); futures: USD per contract (10 BTC, 1 ETH)
    min_trade_amount    DOUBLE PRECISION NOT NULL,     -- coin for options, USD for futures
    maker_commission    DOUBLE PRECISION,              -- fraction as reported by API; cross-check only, not the fee model
    taker_commission    DOUBLE PRECISION,              -- fraction as reported by API; cross-check only, not the fee model
    price_index         TEXT    NOT NULL,              -- 'btc_usd' or 'eth_usd'
    is_active           BOOLEAN NOT NULL,              -- FALSE once the instrument drops out of the active list
    first_seen_ts_ms    BIGINT  NOT NULL,              -- our collector's first sighting
    last_seen_ts_ms     BIGINT  NOT NULL               -- our collector's latest sighting of the instrument
);

-- Option book summary snapshots: one row per option per quotes run.
CREATE TABLE IF NOT EXISTS option_quotes (
    run_id           BIGINT  NOT NULL REFERENCES collector_runs (run_id),
    instrument_id    INTEGER NOT NULL REFERENCES instruments (instrument_id),
    exchange_ts_ms   BIGINT  NOT NULL,     -- Deribit creation_timestamp for this row
    recv_ts_ms       BIGINT  NOT NULL,     -- when our collector received the response; row is "known" at this time
    bid_price        DOUBLE PRECISION,     -- coin per contract; NULL if no bid
    ask_price        DOUBLE PRECISION,     -- coin per contract; NULL if no ask
    bid_amount       DOUBLE PRECISION,     -- contracts (= coin); NULL for source 'book_summary'
    ask_amount       DOUBLE PRECISION,     -- contracts (= coin); NULL for source 'book_summary'
    mark_price       DOUBLE PRECISION,     -- coin; Deribit fair value
    mark_iv_pct      DOUBLE PRECISION,     -- percent
    bid_iv_pct       DOUBLE PRECISION,     -- percent; NULL for source 'book_summary'
    ask_iv_pct       DOUBLE PRECISION,     -- percent; NULL for source 'book_summary'
    underlying_price DOUBLE PRECISION,     -- USD; the forward F Deribit uses for this expiry (Black-76 input)
    underlying_index TEXT,                 -- source of F: a future (BTC-25DEC26) or synthetic (SYN.BTC-...)
    index_price      DOUBLE PRECISION,     -- USD; spot index (Deribit estimated_delivery_price)
    interest_rate    DOUBLE PRECISION,     -- decimal; rate Deribit uses in its IV calculation
    open_interest    DOUBLE PRECISION,     -- coin
    volume_24h       DOUBLE PRECISION,     -- coin, rolling 24h
    volume_24h_usd   DOUBLE PRECISION,     -- USD, rolling 24h
    last_price       DOUBLE PRECISION,     -- coin; may be stale, never use as a quote
    source           TEXT    NOT NULL CHECK (source IN ('book_summary', 'ticker')),
    PRIMARY KEY (run_id, instrument_id)
);
CREATE INDEX IF NOT EXISTS option_quotes_instr_ts ON option_quotes (instrument_id, exchange_ts_ms);

-- Futures and perpetual book summary snapshots: one row per future per quotes run.
CREATE TABLE IF NOT EXISTS future_quotes (
    run_id          BIGINT  NOT NULL REFERENCES collector_runs (run_id),
    instrument_id   INTEGER NOT NULL REFERENCES instruments (instrument_id),
    exchange_ts_ms  BIGINT  NOT NULL,
    recv_ts_ms      BIGINT  NOT NULL,
    bid_price       DOUBLE PRECISION,      -- USD per coin; NULL if no bid
    ask_price       DOUBLE PRECISION,      -- USD per coin; NULL if no ask
    bid_amount      DOUBLE PRECISION,      -- USD; NULL for source 'book_summary'
    ask_amount      DOUBLE PRECISION,      -- USD; NULL for source 'book_summary'
    mark_price      DOUBLE PRECISION,      -- USD
    index_price     DOUBLE PRECISION,      -- USD; spot index (estimated_delivery_price)
    open_interest   DOUBLE PRECISION,      -- USD (coin for options: watch units)
    volume_24h      DOUBLE PRECISION,      -- coin, rolling 24h
    volume_24h_usd  DOUBLE PRECISION,      -- USD, rolling 24h
    funding_8h      DOUBLE PRECISION,      -- decimal; perpetual only
    current_funding DOUBLE PRECISION,      -- decimal; perpetual only
    last_price      DOUBLE PRECISION,      -- USD
    source          TEXT    NOT NULL CHECK (source IN ('book_summary', 'ticker')),
    PRIMARY KEY (run_id, instrument_id)
);
CREATE INDEX IF NOT EXISTS future_quotes_instr_ts ON future_quotes (instrument_id, exchange_ts_ms);

-- Public trades. Options: raw, live and backfill. Futures and perpetuals: raw rows exist only from the
-- live collector before 2026-11-30; from then on futures are stored only as 1s bars (futures_bars_1s).
CREATE TABLE IF NOT EXISTS trades (
    trade_id       TEXT    PRIMARY KEY,    -- Deribit unique id; dedupes overlapping fetch windows
    trade_seq      BIGINT  NOT NULL,       -- per-instrument sequence; a jump means missed trades
    instrument_id  INTEGER NOT NULL REFERENCES instruments (instrument_id),
    exchange_ts_ms BIGINT  NOT NULL,
    price          DOUBLE PRECISION NOT NULL,  -- coin for options, USD for futures
    amount         DOUBLE PRECISION NOT NULL,  -- coin (contracts) for options, USD for futures
    direction      TEXT    NOT NULL CHECK (direction IN ('buy', 'sell')),  -- taker side
    mark_price     DOUBLE PRECISION,       -- same units as price
    index_price    DOUBLE PRECISION,       -- USD
    iv_pct         DOUBLE PRECISION,       -- percent; options only
    tick_direction SMALLINT,               -- 0 plus tick, 1 zero-plus, 2 minus, 3 zero-minus
    liquidation    TEXT,                   -- NULL, 'M', 'T' or 'MT' (which side was liquidated)
    block_trade_id TEXT,                   -- set for off-book block trades
    combo_id       TEXT,                   -- set if the trade is one leg of a combo
    run_id         BIGINT  NOT NULL REFERENCES collector_runs (run_id)  -- run that first inserted it
);
CREATE INDEX IF NOT EXISTS trades_instr_ts ON trades (instrument_id, exchange_ts_ms);
CREATE INDEX IF NOT EXISTS trades_ts ON trades (exchange_ts_ms);

-- 1-second bars of dated futures and BTC-/ETH-PERPETUAL. Written by the backfill from
-- history.deribit.com (backfill_futures_bars, backfill_perp_bars: a day is deleted and rebuilt)
-- and by the live trades job (each pass overwrites every bar in its window). A later backfill of
-- a day replaces the live bars of that day. Filter by
-- instruments.settlement_period to separate them. Only seconds with at least one trade are
-- stored; readers take the latest bar at or before a time. Block trades and combo legs are
-- excluded (negotiated prices, not on-book).
CREATE TABLE IF NOT EXISTS futures_bars_1s (
    instrument_id    INTEGER NOT NULL REFERENCES instruments (instrument_id),
    bar_start_ms     BIGINT  NOT NULL,           -- UTC second start; bar covers [start, start + 1000)
    last_price       DOUBLE PRECISION NOT NULL,  -- USD per coin, last trade in the bar (by trade_seq)
    last_trade_ts_ms BIGINT  NOT NULL,           -- time of that trade; last_price is known only from here
    volume_usd       DOUBLE PRECISION NOT NULL,  -- sum of trade amounts (inverse futures trade in USD)
    n_trades         INTEGER NOT NULL,
    run_id           BIGINT  NOT NULL REFERENCES collector_runs (run_id),
    PRIMARY KEY (instrument_id, bar_start_ms)
);

-- Spot index series. The endpoint returns no timestamp, so recv_ts_ms is the timestamp
-- (accurate to within request latency).
CREATE TABLE IF NOT EXISTS index_prices (
    index_name               TEXT   NOT NULL,  -- 'btc_usd' or 'eth_usd'
    recv_ts_ms               BIGINT NOT NULL,
    index_price              DOUBLE PRECISION NOT NULL,  -- USD
    estimated_delivery_price DOUBLE PRECISION,           -- USD
    run_id                   BIGINT NOT NULL REFERENCES collector_runs (run_id),
    PRIMARY KEY (index_name, recv_ts_ms)
);

-- Quote coverage (derived, never stored): every due 5-minute slot per currency, whether a 'quotes'
-- run succeeded for it, the gaps (maximal runs of missed slots) and daily coverage.
-- Due slot: s from the first recorded quotes slot, step 5 min, with s + 5 min <= now.
-- Covered: a quotes run for (currency, s) with status 'ok'. Same definitions as src/collect/health.py.
-- Views are recomputed on every query, so a gap can never be missed or double-counted.
CREATE OR REPLACE VIEW quote_slots AS
WITH bounds AS (
    SELECT min(scheduled_ts_ms) AS lo, (extract(epoch FROM now()) * 1000)::bigint AS now_ms
    FROM collector_runs WHERE job = 'quotes'
)
SELECT c.currency, s.slot_ms,
       EXISTS (SELECT 1 FROM collector_runs r
               WHERE r.job = 'quotes' AND r.status = 'ok'
                 AND r.currency = c.currency AND r.scheduled_ts_ms = s.slot_ms) AS covered
FROM bounds
CROSS JOIN (VALUES ('BTC'), ('ETH')) AS c (currency)
CROSS JOIN LATERAL generate_series(bounds.lo, bounds.now_ms - 300000, 300000) AS s (slot_ms);

-- One row per gap. gap_end_ms is exclusive (start of the first slot after the gap).
-- ongoing = TRUE if the gap reaches the most recent due slot (still open).
CREATE OR REPLACE VIEW quote_gaps AS
WITH missed AS (
    SELECT currency, slot_ms,
           slot_ms - 300000 * row_number() OVER (PARTITION BY currency ORDER BY slot_ms) AS grp
    FROM quote_slots WHERE NOT covered
), last_due AS (
    SELECT max(slot_ms) AS slot_ms FROM quote_slots
)
SELECT m.currency,
       min(m.slot_ms)          AS gap_start_ms,
       max(m.slot_ms) + 300000 AS gap_end_ms,
       count(*)                AS n_slots,
       to_timestamp(min(m.slot_ms) / 1000.0) AT TIME ZONE 'UTC'          AS gap_start_utc,
       to_timestamp((max(m.slot_ms) + 300000) / 1000.0) AT TIME ZONE 'UTC' AS gap_end_utc,
       max(m.slot_ms) = (SELECT slot_ms FROM last_due) AS ongoing
FROM missed m
GROUP BY m.currency, m.grp;

-- Daily coverage per currency (UTC days). The first and current day are partial by construction.
CREATE OR REPLACE VIEW quote_coverage_daily AS
SELECT (to_timestamp(slot_ms / 1000.0) AT TIME ZONE 'UTC')::date AS day_utc,
       currency,
       count(*)                                   AS due_slots,
       count(*) FILTER (WHERE covered)            AS covered_slots,
       count(*) FILTER (WHERE NOT covered)        AS missed_slots,
       round(100.0 * count(*) FILTER (WHERE covered) / count(*), 2) AS coverage_pct
FROM quote_slots
GROUP BY 1, 2;
