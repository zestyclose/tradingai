CREATE TABLE IF NOT EXISTS ohlcv (
    symbol           TEXT                     NOT NULL,
    interval         TEXT                     NOT NULL,
    open_time        TIMESTAMPTZ              NOT NULL,
    close_time       TIMESTAMPTZ              NOT NULL,
    open             NUMERIC(20, 10)          NOT NULL,
    high             NUMERIC(20, 10)          NOT NULL,
    low              NUMERIC(20, 10)          NOT NULL,
    close            NUMERIC(20, 10)          NOT NULL,
    volume           NUMERIC(28, 10)          NOT NULL,
    quote_volume     NUMERIC(28, 10)          NOT NULL,
    trades           INTEGER                  NOT NULL,
    taker_buy_base   NUMERIC(28, 10)          NOT NULL,
    taker_buy_quote  NUMERIC(28, 10)          NOT NULL,
    ingested_at      TIMESTAMPTZ              NOT NULL DEFAULT NOW(),
    source           TEXT                     NOT NULL DEFAULT 'binance_futures',
    PRIMARY KEY (symbol, interval, open_time)
);

CREATE INDEX IF NOT EXISTS idx_ohlcv_symbol_interval_time
    ON ohlcv (symbol, interval, open_time DESC);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    id           BIGSERIAL    PRIMARY KEY,
    started_at   TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    finished_at  TIMESTAMPTZ,
    source       TEXT         NOT NULL,
    symbol       TEXT         NOT NULL,
    interval     TEXT         NOT NULL,
    start_time   TIMESTAMPTZ  NOT NULL,
    end_time     TIMESTAMPTZ  NOT NULL,
    rows_fetched INTEGER      NOT NULL DEFAULT 0,
    rows_upserted INTEGER     NOT NULL DEFAULT 0,
    status       TEXT         NOT NULL DEFAULT 'running'
                              CHECK (status IN ('running', 'ok', 'error')),
    error        TEXT
);

CREATE TABLE IF NOT EXISTS funding_rates (
    symbol        TEXT NOT NULL,
    funding_time  TIMESTAMPTZ NOT NULL,
    funding_rate  NUMERIC(12, 10) NOT NULL,
    mark_price    NUMERIC(20, 10),
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source        TEXT NOT NULL DEFAULT 'binance_futures',
    PRIMARY KEY (symbol, funding_time)
);
CREATE INDEX IF NOT EXISTS funding_rates_symbol_time_idx
    ON funding_rates (symbol, funding_time DESC);

CREATE TABLE IF NOT EXISTS forex_candles (
    instrument    TEXT NOT NULL,
    granularity   TEXT NOT NULL,
    open_time     TIMESTAMPTZ NOT NULL,
    close_time    TIMESTAMPTZ NOT NULL,
    bid_open      NUMERIC(14, 8) NOT NULL,
    bid_high      NUMERIC(14, 8) NOT NULL,
    bid_low       NUMERIC(14, 8) NOT NULL,
    bid_close     NUMERIC(14, 8) NOT NULL,
    ask_open      NUMERIC(14, 8) NOT NULL,
    ask_high      NUMERIC(14, 8) NOT NULL,
    ask_low       NUMERIC(14, 8) NOT NULL,
    ask_close     NUMERIC(14, 8) NOT NULL,
    mid_open      NUMERIC(14, 8) NOT NULL,
    mid_high      NUMERIC(14, 8) NOT NULL,
    mid_low       NUMERIC(14, 8) NOT NULL,
    mid_close     NUMERIC(14, 8) NOT NULL,
    volume        BIGINT NOT NULL,
    complete      BOOLEAN NOT NULL,
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source        TEXT NOT NULL DEFAULT 'oanda',
    PRIMARY KEY (instrument, granularity, open_time)
);
CREATE INDEX IF NOT EXISTS forex_candles_inst_gran_time_idx
    ON forex_candles (instrument, granularity, open_time DESC);

CREATE TABLE IF NOT EXISTS system_log (
    id        BIGSERIAL    PRIMARY KEY,
    ts        TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    level     TEXT         NOT NULL,
    component TEXT         NOT NULL,
    message   TEXT         NOT NULL,
    context   JSONB
);
