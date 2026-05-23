# Step 6: Paper Trading Executor (Broker-Agnostic con MockBroker)

## Contesto

Step 5 (Dukascopy forex download + ML walk-forward) sta girando in parallelo.
Vincoli operativi:

- NON toccare il processo download in corso
- NON scrivere sulla tabella `forex_candles` (solo lettura quando serve)
- NON modificare `scripts/download_dukascopy.py` o `scripts/run_forex_ml_walkforward.py`
- NON modificare i moduli in `src/tradingai/data/` o `src/tradingai/ml/`

Capital.com API è bloccata: l'account utente è stato flaggato dall'appropriateness test MiFID II, quindi non possiamo generare API key in tempi brevi. Pivot architetturale: costruiamo l'intera architettura del paper trading executor in modo broker-agnostic, con un MockBroker che simula il broker reale. Quando avremo un broker reale (Capital.com risolto, IG Markets, MetaApi, qualunque), basterà aggiungere una nuova implementazione di IBroker — il resto del codice resterà invariato.

## Obiettivo

Costruire un sistema di paper trading event-driven, async, con:

- Broker abstract interface (Protocol)
- MockBroker che replay dati storici dal DB PostgreSQL (tabelle `ohlcv` per crypto e `forex_candles` per forex) con slippage/latency/rejection model
- Strategy abstract interface + 3 strategie placeholder (buy_and_hold, donchian, random_entry)
- Risk manager con position sizing e limiti
- Order executor con SL/TP atomici e retry
- Event loop asyncio
- Kill switches (manuali + automatici)
- Persistence layer su PostgreSQL
- Test end-to-end deterministici

Ordine implementativo strict: ogni step ha test che devono passare prima del successivo.

## Filesystem layout

Crea i seguenti file:

```
src/tradingai/execution/
  __init__.py
  broker_interface.py
  mock_broker.py
  strategy_interface.py
  risk_manager.py
  order_executor.py
  event_loop.py
  kill_switch.py
  persistence.py

src/tradingai/strategies/
  __init__.py
  buy_and_hold.py
  donchian.py
  random_entry.py

scripts/
  run_paper_trading.py

migrations/
  005_paper_trading_tables.sql

tests/test_execution/
  __init__.py
  test_broker_interface.py
  test_mock_broker.py
  test_risk_manager.py
  test_order_executor.py
  test_event_loop.py
  test_kill_switch.py
  test_persistence.py
  test_strategies.py
  test_e2e_paper_trading.py
```

## Specifiche dettagliate

### 1. broker_interface.py

Definire dataclasses frozen con slots, e Protocol per IBroker. Tutti i valori finanziari (prezzi, size, PnL) usano `decimal.Decimal`, mai `float`.

Dataclasses da definire:

```python
from dataclasses import dataclass
from decimal import Decimal
from datetime import datetime
from typing import Literal, Protocol, Callable, Awaitable

@dataclass(frozen=True, slots=True)
class MarketData:
    epic: str
    bid: Decimal
    ask: Decimal
    timestamp: datetime
    last_close: Decimal | None

@dataclass(frozen=True, slots=True)
class Bar:
    epic: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    open_time: datetime
    close_time: datetime
    resolution: str

@dataclass(frozen=True, slots=True)
class OrderRequest:
    epic: str
    direction: Literal["BUY", "SELL"]
    size: Decimal
    stop_loss: Decimal | None
    take_profit: Decimal | None
    client_ref: str

@dataclass(frozen=True, slots=True)
class OrderResult:
    success: bool
    deal_id: str | None
    deal_ref: str
    fill_price: Decimal | None
    fill_time: datetime | None
    error_code: str | None
    error_message: str | None

@dataclass(frozen=True, slots=True)
class Position:
    deal_id: str
    epic: str
    direction: str
    size: Decimal
    open_price: Decimal
    open_time: datetime
    stop_loss: Decimal | None
    take_profit: Decimal | None
    current_price: Decimal
    unrealized_pnl: Decimal

@dataclass(frozen=True, slots=True)
class Fill:
    deal_id: str
    epic: str
    direction: str
    size: Decimal
    price: Decimal
    time: datetime
    fill_type: Literal["OPEN", "CLOSE", "STOP_LOSS", "TAKE_PROFIT"]
    realized_pnl: Decimal | None

@dataclass(frozen=True, slots=True)
class AccountInfo:
    balance: Decimal
    equity: Decimal
    available: Decimal
    used_margin: Decimal
    currency: str
```

Protocol IBroker:

```python
class IBroker(Protocol):
    async def connect(self) -> None: ...
    async def disconnect(self) -> None: ...
    async def get_account_info(self) -> AccountInfo: ...
    async def get_market_data(self, epic: str) -> MarketData: ...
    async def subscribe_bars(
        self,
        epic: str,
        resolution: str,
        callback: Callable[[Bar], Awaitable[None]],
    ) -> None: ...
    async def create_position(self, request: OrderRequest) -> OrderResult: ...
    async def close_position(self, deal_id: str) -> OrderResult: ...
    async def get_positions(self) -> list[Position]: ...
    async def get_position(self, deal_id: str) -> Position | None: ...
```

### 2. mock_broker.py

Class `MockBroker` che implementa `IBroker`. Parametri di init:

- `initial_balance: Decimal`
- `db_url: str`
- `replay_start: datetime`
- `replay_end: datetime`
- `replay_symbols: list[str]`
- `resolution: str` default `"1h"`
- `slippage_bps: Decimal` default `Decimal('0.5')`
- `spread_bps: Decimal` default `Decimal('1.0')` (half-spread applicato simmetricamente su close per bid/ask)
- `latency_ms_mean: int` default `50`
- `latency_ms_std: int` default `20`
- `rejection_probability: float` default `0.0`
- `replay_speed: int` default `1000` (multiplier vs realtime, 1000 = 1ms per bar)
- `seed: int` default `42`

Stato interno:

- `_balance: Decimal`
- `_positions: dict[str, Position]` indicizzato per deal_id
- `_current_time: datetime`
- `_rng: random.Random(seed)`
- `_next_deal_id_counter: int`

Comportamento `subscribe_bars`:

- Avvia task asyncio che legge bar dal DB (tabella `ohlcv` per simboli crypto, `forex_candles` per forex — distinguere per nome simbolo)
- Per ogni bar in ordine cronologico chiama `callback(bar)`
- Aspetta `1 / replay_speed` secondi tra bar consecutive
- IMPORTANTE anti-look-ahead: la query SQL deve sempre filtrare `WHERE open_time <= _current_time` per evitare di leggere bar future

Comportamento `create_position`:

1. `await asyncio.sleep(random_latency_in_seconds)` dove random_latency è normale con mean/std configurati
2. Se `_rng.random() < rejection_probability`: ritorna `OrderResult(success=False, error_code='MOCK_REJECTED', error_message='Order rejected by mock broker')`
3. Calcola fill price con slippage:
   - bid = close * (1 - spread_bps / Decimal('20000'))
   - ask = close * (1 + spread_bps / Decimal('20000'))
   - Per BUY: fill_price = ask * (1 + slippage_bps / Decimal('10000'))
   - Per SELL: fill_price = bid * (1 - slippage_bps / Decimal('10000'))
4. Verifica margin disponibile. Se insufficiente: `OrderResult(success=False, error_code='INSUFFICIENT_MARGIN')`
5. Crea `Position` con deal_id univoco (es. `f'mock_{counter:08d}'`), la mette in `_positions`
6. Ritorna `OrderResult(success=True, deal_id=..., fill_price=fill_price, fill_time=_current_time)`

Comportamento `close_position`:

- Simmetrico a create: applica slippage in direzione opposta
- Calcola realized PnL con Decimal: `(close_price - open_price) * size` per BUY, oppure `(open_price - close_price) * size` per SELL
- Aggiorna `_balance += realized_pnl`
- Rimuove la posizione da `_positions`
- Ritorna OrderResult con success=True e i dettagli del fill

Comportamento SL/TP automatico durante `subscribe_bars`:

- Ad ogni nuova bar, per ogni posizione aperta:
  - Aggiorna `unrealized_pnl` basato sul close della bar
  - Se BUY: se `bar.low <= stop_loss`, chiude la posizione a `stop_loss` (pessimistic fill at stop level, non a `bar.low`) e crea Fill con `fill_type='STOP_LOSS'`
  - Se BUY: se `bar.high >= take_profit` e SL non triggered, chiude a `take_profit` con `fill_type='TAKE_PROFIT'`
  - Se SL e TP entrambi colpiti nella stessa bar: SL ha priorità (conservative pessimistic)
  - Per SELL: logica simmetrica (SL = `bar.high >= stop_loss`, TP = `bar.low <= take_profit`)

### 3. strategy_interface.py

```python
from typing import NamedTuple, Literal, Protocol
from decimal import Decimal

class Signal(NamedTuple):
    epic: str
    direction: Literal["BUY", "SELL", "CLOSE"]
    size_hint: Decimal | None
    stop_loss: Decimal | None
    take_profit: Decimal | None
    reason: str

class IStrategy(Protocol):
    async def on_bar(self, bar, current_positions) -> list[Signal]: ...
    async def on_fill(self, fill) -> None: ...
    @property
    def name(self) -> str: ...
```

### 4. Strategies (in src/tradingai/strategies/)

`buy_and_hold.py`:

- Class `BuyAndHold` che alla PRIMA bar emette un solo `Signal(direction='BUY', size_hint=Decimal('0.01'), stop_loss=None, take_profit=None, reason='initial_entry')`
- Dopo quella prima bar non emette mai più segnali
- Deterministico

`donchian.py`:

- Class `Donchian` con parametro `period: int = 20`
- Mantiene rolling window degli ultimi `period` high e low
- Quando close > max(high) negli ultimi `period` bar: signal BUY (se non già long)
- Quando close < min(low) negli ultimi `period` bar: signal SELL (se non già short) o CLOSE (se long)
- Riusa logica da Step 3 backtest se esiste già

`random_entry.py`:

- Class `RandomEntry` con parametri `entry_prob: float = 0.05`, `hold_bars: int = 10`, `seed: int = 42`
- Mantiene `_rng = random.Random(seed)` interno
- Ogni bar: se nessuna posizione aperta e `_rng.random() < entry_prob`: emette BUY o SELL con prob 0.5 ciascuno
- Tiene traccia di quante bar la posizione è aperta; quando supera `hold_bars`: emette CLOSE
- Riproducibile (stesso seed → stessi identici trade)

### 5. risk_manager.py

Class `RiskManager` con parametri:

- `position_size_pct: Decimal = Decimal('0.01')` — 1% equity per trade
- `max_positions_per_epic: int = 1`
- `max_total_positions: int = 5`
- `max_drawdown_pct: Decimal = Decimal('0.10')` — 10% from peak
- `daily_loss_limit_pct: Decimal = Decimal('0.05')` — 5% per day

Metodi:

- `compute_size(equity: Decimal, signal: Signal, market_data: MarketData) -> Decimal`: se `signal.size_hint` è presente usa quello; altrimenti `(equity * position_size_pct) / market_data.ask` (per BUY) o `/ market_data.bid` (per SELL)
- `can_open_position(positions: list[Position], signal: Signal) -> tuple[bool, str]`: ritorna `(True, '')` o `(False, motivo)` verificando i limiti

### 6. order_executor.py

Class `OrderExecutor`:

- Dipendenze iniettate: `broker: IBroker`, `risk_manager: RiskManager`, `persistence: PaperTradingPersistence`
- Metodo principale: `async def execute_signal(signal: Signal, current_positions: list[Position], account: AccountInfo) -> OrderResult | None`
  - Se `signal.direction == 'CLOSE'`: trova la posizione opposta corrispondente, chiama `broker.close_position(deal_id)`
  - Se BUY/SELL: chiama `risk_manager.can_open_position`, se OK calcola size, costruisce OrderRequest, chiama `broker.create_position`
  - Retry con exponential backoff (3 tentativi, base 100ms): solo su errori transient (network, timeout). NON retry su rejection logica (INSUFFICIENT_MARGIN, MOCK_REJECTED, ecc)
  - Salva tutto in DB via persistence (paper_signals, paper_orders, paper_fills)
  - Logga ogni step con `structlog`

### 7. event_loop.py

Class `TradingEventLoop`:

- Dipendenze: `broker: IBroker`, `strategy: IStrategy`, `executor: OrderExecutor`, `kill_switch: KillSwitch`, `persistence: PaperTradingPersistence`
- Metodo `async def run()`:
  - `await broker.connect()`
  - Registra callback bar handler
  - `await broker.subscribe_bars(epic, resolution, self._on_bar)`
  - Attende fino a fine replay o kill switch trigger
- Bar handler `async def _on_bar(bar)`:
  1. Check kill_switch → se attivo: close all positions, halt
  2. Get positions e account dal broker
  3. Chiama `await strategy.on_bar(bar, positions)` → signals
  4. Per ogni signal chiama `await executor.execute_signal(signal, positions, account)`
  5. Snapshot equity in DB ogni N bar (configurable, default ogni bar)
- Graceful shutdown su SIGTERM/SIGINT: close all positions, disconnect, flush logs

### 8. kill_switch.py

Class `KillSwitch`:

- Stato: `_peak_equity: Decimal`, `_today_start_equity: Decimal`, `_today_date: date`, `_consecutive_errors: int`
- Config: `max_drawdown_pct`, `daily_loss_limit_pct`, `max_consecutive_errors`, `manual_flag_path: Path = Path('data/kill_trading.flag')`
- Metodo `check(account: AccountInfo, error_count: int, current_date: date) -> tuple[bool, str | None]`:
  - File flag check: se `manual_flag_path` esiste → `(True, 'manual_flag')`
  - Drawdown check: aggiorna peak; se `equity / peak < (1 - max_dd_pct)` → `(True, 'max_drawdown')`
  - Daily loss check: resetta start_equity se cambia data; se `today_pnl_pct < -daily_loss_limit` → `(True, 'daily_loss_limit')`
  - Consecutive errors: se `error_count > max_consecutive_errors` → `(True, 'consecutive_errors')`
  - Altrimenti `(False, None)`

### 9. persistence.py

Class `PaperTradingPersistence`:

- Connection pool asyncpg
- Metodi async: `save_signal`, `save_order`, `update_order_status`, `save_fill`, `save_position`, `update_position_close`, `save_equity_snapshot`, `get_open_positions`, `get_equity_curve`

### 10. migrations/005_paper_trading_tables.sql

```sql
CREATE TABLE paper_signals (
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

CREATE TABLE paper_orders (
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

CREATE TABLE paper_fills (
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

CREATE TABLE paper_positions (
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

CREATE TABLE paper_equity_snapshots (
    id BIGSERIAL PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL,
    balance NUMERIC(20,10) NOT NULL,
    equity NUMERIC(20,10) NOT NULL,
    unrealized_pnl NUMERIC(20,10) NOT NULL,
    open_positions_count INT NOT NULL
);

CREATE INDEX idx_paper_fills_deal_id ON paper_fills(deal_id);
CREATE INDEX idx_paper_positions_epic ON paper_positions(epic);
CREATE INDEX idx_paper_equity_timestamp ON paper_equity_snapshots(timestamp);
```

### 11. scripts/run_paper_trading.py

CLI entry point con argparse. Esempio uso:

```
python -m scripts.run_paper_trading \
    --strategy buy_and_hold \
    --epic BTCUSDT \
    --resolution 1h \
    --start 2024-01-01 \
    --end 2024-04-01 \
    --initial-balance 10000 \
    --replay-speed 1000
```

Logging con structlog su stdout + file `logs/paper_trading_{run_id}.log`.
Stampa equity curve summary alla fine.

## Acceptance Criteria (TUTTI obbligatori)

[C1] Tutti i test passano: `pytest tests/test_execution/ -v` zero failures. Target: 50+ test nuovi.

[C2] Test E2E `test_e2e_buy_and_hold_btc_3_months`:
- Strategia buy_and_hold su BTCUSDT 1h dal 2024-01-01 al 2024-04-01
- Initial balance 10000, size 0.01 BTC
- Slippage 0 bps, latency 0 ms, rejection 0%, spread 0 bps (test deterministico)
- Atteso: 1 buy alla prima bar a close del 2024-01-01, hold fino al 2024-04-01, close al close della ultima bar
- Verifica: realized_pnl = 0.01 * (close_2024-04-01 - open_2024-01-01) entro 0.0001%
- Verifica: nessun trade intermedio
- Verifica: paper_equity_snapshots ha ~2160 snapshot

[C3] Test E2E `test_e2e_random_entry_eth_1_month`:
- Strategia random_entry seed=42 su ETHUSDT 1h
- 1 mese di dati
- Slippage 1 bp
- Verifica: numero trade tra 5 e 50, output riproducibile (stesso seed → equity curve identica byte per byte)

[C4] Test kill switch `test_kill_switch_drawdown`:
- MockBroker con prezzo simulato che cala -15% in 24 ore
- Posizione aperta long
- KillSwitch con max_dd=10%
- Verifica: trigger quando equity sotto 90% del peak, posizione chiusa automaticamente, no nuovi trade dopo

[C5] Test kill switch `test_kill_switch_manual_flag`:
- Crea file `data/kill_trading.flag` durante il run
- Verifica: alla prossima bar il loop si ferma, posizioni chiuse, log appropriato

[C6] Test rejection model `test_mock_broker_rejection`:
- rejection_probability = 1.0
- Tutti gli ordini ritornano success=False con error_code='MOCK_REJECTED'
- Nessuna posizione viene aperta
- Persistence ha paper_orders.status = 'REJECTED' per ognuno

[C7] Test slippage `test_mock_broker_slippage_buy`:
- close bar = 100.00, slippage_bps = 10, spread_bps = 0
- Order BUY size 1
- Atteso fill_price = Decimal('100.00') * (1 + Decimal('10')/Decimal('10000')) = Decimal('100.10')
- Verifica con Decimal exact comparison (no float tolerance)

[C8] Test SL/TP automatico `test_mock_broker_stop_loss_triggers`:
- Posizione BUY a 100, SL = 95
- Bar successiva con low = 94
- Verifica: posizione chiusa automaticamente a 95 (pessimistic fill at SL level, NON a 94)
- Verifica: realized_pnl = (95 - 100) * size
- Verifica: paper_fills ha fill_type='STOP_LOSS'

[C9] Anti-look-ahead audit `test_mock_broker_no_lookahead`:
- Durante il replay di N bar, MockBroker non legge mai bar oltre `_current_time`
- Mock il DB query per verificare che il filtro `WHERE open_time <= _current_time` venga sempre applicato

[C10] Decimal precision audit `test_decimal_throughout`:
- Parser AST del codice in `src/tradingai/execution/` verifica:
  - Zero occorrenze di `float()` su valori finanziari
  - Zero `0.0` o altri float literal in calcoli PnL/prezzo/size
  - Tutti i campi numerici delle dataclass sono Decimal o int

[C11] Integration smoke test `test_end_to_end_smoke`:
- Run completo con strategy=donchian, epic=BTCUSDT 1h, 30 giorni
- Verifica: no exception, equity curve in DB, almeno 1 trade, log file generato

## Ordine di esecuzione strict

Step 6.1: `broker_interface.py` + dataclasses + `test_broker_interface.py` (verifica frozen, slots, type hints) → run tests → green
Step 6.2: migration 005 + applica al DB + `persistence.py` + `test_persistence.py` → run tests → green
Step 6.3: `mock_broker.py` + `test_mock_broker.py` (con tutti i test slippage/SL-TP/rejection/no-lookahead) → run tests → green
Step 6.4: `strategy_interface.py` + 3 strategie + `test_strategies.py` → run tests → green
Step 6.5: `risk_manager.py` + `test_risk_manager.py` → run tests → green
Step 6.6: `order_executor.py` + `test_order_executor.py` (con MockBroker iniettato) → run tests → green
Step 6.7: `kill_switch.py` + `test_kill_switch.py` → run tests → green
Step 6.8: `event_loop.py` + `test_event_loop.py` → run tests → green
Step 6.9: `run_paper_trading.py` + `test_e2e_paper_trading.py` (C2, C3, C11) → run tests → green
Step 6.10: Decimal audit (C10) + anti-look-ahead audit (C9) → green

Non passare a uno step successivo finché tutti i test dello step corrente sono green.

## Vincoli operativi

- NON toccare `data/dukascopy/` (anche se non esiste, conferma)
- NON toccare gli script `scripts/download_dukascopy.py` o `scripts/run_forex_ml_walkforward.py`
- NON modificare i moduli esistenti in `src/tradingai/data/` o `src/tradingai/ml/`
- Installare dipendenze nuove solo se strettamente necessario. Probabilmente bastano: `asyncpg` (forse già presente), `structlog` (forse già presente), `pytest-asyncio`. Conferma con `pip list` prima di installare
- Tutti i test devono essere deterministici (seed fissati, no `datetime.now()` in test logic — usa `freezegun` o inject del clock)
- Ogni test che usa il DB deve creare/cleanup fixture isolate (transazione rollback o schema dedicato per test)

## Deliverable finale

Quando hai finito tutto, dammi report con:

1. Numero totale di test (esistenti + nuovi), tutti green
2. Output del test E2E buy_and_hold con PnL finale e numero snapshot equity
3. Output del test E2E random_entry seed=42 (numero trade, PnL finale, conferma riproducibilità)
4. Conferma che kill switch funziona (output di test_kill_switch_drawdown)
5. Conferma Decimal audit passato
6. Eventuali bug spec che hai trovato durante l'implementazione (li aggiusto)

Iniziamo da Step 6.1. Vai.
