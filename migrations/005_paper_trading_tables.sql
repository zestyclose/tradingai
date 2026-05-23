CREATE TABLE IF NOT EXISTS paper_signals (
    id BIGSERIAL PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL,
    strategy_name TEXT NOT NULL,
    epic TEXT NOT NULL,
    direction TEXT NOT NULL,
    size_hint NUMERIC(20,10),
    stop_loss NUMERIC(20,10),
    take_profit NUMERIC(20,10),
    reason TEXT
);

CREATE TABLE IF NOT EXISTS paper_orders (
    id BIGSERIAL PRIMARY KEY,
    client_ref TEXT UNIQUE NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL,
    epic TEXT NOT NULL,
    direction TEXT NOT NULL,
    size NUMERIC(20,10) NOT NULL,
    stop_loss NUMERIC(20,10),
    take_profit NUMERIC(20,10),
    status TEXT NOT NULL,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS paper_fills (
    id BIGSERIAL PRIMARY KEY,
    deal_id TEXT NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL,
    epic TEXT NOT NULL,
    direction TEXT NOT NULL,
    size NUMERIC(20,10) NOT NULL,
    price NUMERIC(20,10) NOT NULL,
    fill_type TEXT NOT NULL,
    realized_pnl NUMERIC(20,10)
);

CREATE TABLE IF NOT EXISTS paper_positions (
    deal_id TEXT PRIMARY KEY,
    epic TEXT NOT NULL,
    direction TEXT NOT NULL,
    size NUMERIC(20,10) NOT NULL,
    open_price NUMERIC(20,10) NOT NULL,
    open_time TIMESTAMPTZ NOT NULL,
    stop_loss NUMERIC(20,10),
    take_profit NUMERIC(20,10),
    close_price NUMERIC(20,10),
    close_time TIMESTAMPTZ,
    realized_pnl NUMERIC(20,10),
    status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_equity_snapshots (
    id BIGSERIAL PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL,
    balance NUMERIC(20,10) NOT NULL,
    equity NUMERIC(20,10) NOT NULL,
    unrealized_pnl NUMERIC(20,10) NOT NULL,
    open_positions_count INT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_paper_fills_deal_id ON paper_fills(deal_id);
CREATE INDEX IF NOT EXISTS idx_paper_positions_epic ON paper_positions(epic);
CREATE INDEX IF NOT EXISTS idx_paper_equity_timestamp ON paper_equity_snapshots(timestamp);
