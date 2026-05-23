# Step 7: MT5Broker Adapter (MetaTrader5 → IBroker)

## Contesto

Step 6 ha consegnato l'architettura paper trading broker-agnostic con `IBroker` Protocol. Ora costruiamo l'adapter concreto per **MetaTrader 5** (MT5), che ci permette di usare l'account demo OANDA TMS Poland già attivo (login 62484241, 50k EUR demo) senza dover risolvere il blocco Capital.com.

L'utente ha già:
- MT5 terminal installato su Windows (parte del bundle OANDA TMS)
- Account demo loggato e funzionante (50k EUR balance)
- Connessione verificata da poco

## Obiettivo

Implementare `src/tradingai/execution/mt5_broker.py` con classe `MT5Broker` che:

1. Implementa l'interfaccia `IBroker` (Protocol da `broker_interface.py`)
2. Wrappa la libreria sincrona `MetaTrader5` (pip package ufficiale MetaQuotes) dentro async via `asyncio.to_thread`
3. Mappa simboli del nostro DB (es. EUR_USD) ai simboli del broker (es. EURUSD.r o EURUSDm — discovery a runtime)
4. Mappa retcode MT5 ai nostri error_code IBroker
5. Gestisce connessione, riconnessione, e shutdown graceful

Plus utility script `scripts/discover_mt5_symbols.py` che si connette al terminale e dumppa tutti i simboli disponibili con metadati (digits, contract_size, tick_size, swap_long/short, trade_mode).

## Pre-requisiti

Prima di iniziare il codice:

1. **Installa MetaTrader5 Python package**:
```
pip install MetaTrader5
```
Verifica: `python -c "import MetaTrader5 as mt5; print(mt5.__version__)"`

Limitazione nota: pacchetto Windows-only ufficialmente. Se non importa su WSL/Linux, è normale — il sistema gira nativo Windows.

2. **Verifica connessione MT5 base** con uno smoke test manuale:
```python
import MetaTrader5 as mt5
mt5.initialize()
print(mt5.account_info())
print(mt5.terminal_info())
mt5.shutdown()
```
Se ritorna account_info con balance 50000 e currency EUR → tutto ok. Se ritorna None o errori → fammi sapere prima di procedere.

3. **NON committare credenziali** nel codice. Usa `.env`:
```
MT5_LOGIN=62484241
MT5_PASSWORD=<da_chiedere_all_utente>
MT5_SERVER=<da_chiedere_all_utente>
MT5_TERMINAL_PATH=<path_completo_a_terminal64.exe>
```

## Filesystem layout

```
src/tradingai/execution/
  mt5_broker.py              # nuovo
  mt5_symbol_mapper.py       # nuovo, gestisce mapping DB symbol <-> broker symbol
  mt5_error_codes.py         # nuovo, mapping retcode MT5 -> error_code IBroker

scripts/
  discover_mt5_symbols.py    # nuovo, utility
  smoke_test_mt5_broker.py   # nuovo, test live su account demo

tests/test_execution/
  test_mt5_broker.py         # nuovo, tutti i test mockano MetaTrader5
  test_mt5_symbol_mapper.py  # nuovo
  test_mt5_error_codes.py    # nuovo
```

## Specifiche dettagliate

### 1. mt5_broker.py

Classe `MT5Broker` implementa `IBroker`. Tutti i metodi sono async ma wrappano chiamate sincrone:

```python
import asyncio
import MetaTrader5 as mt5
from decimal import Decimal
from datetime import datetime
from .broker_interface import (IBroker, AccountInfo, MarketData, Bar, 
                                OrderRequest, OrderResult, Position, Fill)

class MT5Broker:
    def __init__(self, login: int, password: str, server: str,
                 terminal_path: str | None = None,
                 symbol_mapper: 'SymbolMapper' | None = None,
                 poll_interval_seconds: float = 1.0):
        self._login = login
        self._password = password
        self._server = server
        self._terminal_path = terminal_path
        self._mapper = symbol_mapper or DefaultSymbolMapper()
        self._poll_interval = poll_interval_seconds
        self._connected = False

    async def connect(self) -> None:
        def _do_connect():
            if self._terminal_path:
                ok = mt5.initialize(path=self._terminal_path,
                                    login=self._login,
                                    password=self._password,
                                    server=self._server)
            else:
                ok = mt5.initialize(login=self._login,
                                    password=self._password,
                                    server=self._server)
            if not ok:
                err = mt5.last_error()
                raise ConnectionError(f"MT5 init failed: {err}")
            return True
        await asyncio.to_thread(_do_connect)
        self._connected = True

    async def disconnect(self) -> None:
        if self._connected:
            await asyncio.to_thread(mt5.shutdown)
            self._connected = False

    async def get_account_info(self) -> AccountInfo:
        def _do():
            info = mt5.account_info()
            if info is None:
                raise RuntimeError(f"account_info failed: {mt5.last_error()}")
            return info
        info = await asyncio.to_thread(_do)
        return AccountInfo(
            balance=Decimal(str(info.balance)),
            equity=Decimal(str(info.equity)),
            available=Decimal(str(info.margin_free)),
            used_margin=Decimal(str(info.margin)),
            currency=info.currency,
        )
```

Continuare con `get_market_data`, `subscribe_bars` (polling loop con `mt5.copy_rates_from_pos` ogni `poll_interval_seconds`), `create_position` (via `mt5.order_send` con TRADE_ACTION_DEAL, type ORDER_TYPE_BUY/SELL, sl, tp), `close_position`, `get_positions`, `get_position`.

### Critical implementation details

**Decimal conversion**: MT5 ritorna `float` per balance/equity/prezzi. Convertili a Decimal SEMPRE via `Decimal(str(value))`, MAI `Decimal(value)` direttamente (che propagherebbe imprecisione binaria del float).

**Symbol mapping**: prima di ogni call che usa un simbolo, traduci via `self._mapper.db_to_broker(symbol)`. Esempio: nostro DB ha "EUR_USD", broker potrebbe avere "EURUSD.r" o "EURUSDm". Caching della mappatura.

**Order send pattern**:
```python
request = {
    "action": mt5.TRADE_ACTION_DEAL,
    "symbol": broker_symbol,
    "volume": float(size),  # MT5 vuole float qui
    "type": mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL,
    "price": current_ask if direction == "BUY" else current_bid,
    "sl": float(stop_loss) if stop_loss else 0.0,
    "tp": float(take_profit) if take_profit else 0.0,
    "deviation": 20,  # slippage in points
    "magic": 234000,  # bot identifier
    "comment": client_ref,
    "type_time": mt5.ORDER_TIME_GTC,
    "type_filling": mt5.ORDER_FILLING_IOC,
}
result = mt5.order_send(request)
if result.retcode != mt5.TRADE_RETCODE_DONE:
    return OrderResult(success=False, error_code=map_retcode(result.retcode), ...)
```

**subscribe_bars polling pattern**: MT5 Python API non ha push nativo per bar (solo per tick, e anche quelli via polling). Implementazione: task asyncio che chiama `mt5.copy_rates_from_pos(symbol, timeframe, 0, 1)` ogni `poll_interval_seconds`, traccia il `time` dell'ultima bar vista, e quando arriva una bar nuova (close_time > last_seen) chiama callback. Per evitare di mancare bar in caso di latenza, leggi sempre le ultime 2-3 bar e dedupe per close_time.

**Timeframe mapping**:
```python
TIMEFRAME_MAP = {
    "1m": mt5.TIMEFRAME_M1,
    "5m": mt5.TIMEFRAME_M5,
    "15m": mt5.TIMEFRAME_M15,
    "30m": mt5.TIMEFRAME_M30,
    "1h": mt5.TIMEFRAME_H1,
    "4h": mt5.TIMEFRAME_H4,
    "1d": mt5.TIMEFRAME_D1,
}
```

### 2. mt5_symbol_mapper.py

```python
class SymbolMapper:
    def db_to_broker(self, db_symbol: str) -> str: ...
    def broker_to_db(self, broker_symbol: str) -> str: ...

class DefaultSymbolMapper(SymbolMapper):
    """Probe-based mapper: tries variants and caches."""
    def __init__(self):
        self._cache: dict[str, str] = {}
    
    def db_to_broker(self, db_symbol: str) -> str:
        if db_symbol in self._cache:
            return self._cache[db_symbol]
        # Try: EUR_USD → EURUSD, EURUSDm, EURUSD.r, EURUSD.raw
        base = db_symbol.replace("_", "")
        candidates = [base, f"{base}m", f"{base}.r", f"{base}.raw", db_symbol]
        for c in candidates:
            info = mt5.symbol_info(c)
            if info is not None:
                self._cache[db_symbol] = c
                return c
        raise ValueError(f"No broker symbol found for {db_symbol}")
```

Plus class `ConfigSymbolMapper` che usa un dict JSON in `config/mt5_symbols.json` per override esplicito.

### 3. mt5_error_codes.py

Mapping da `mt5.TRADE_RETCODE_*` ai nostri error_code IBroker:

```python
MT5_TO_IBROKER_ERROR = {
    mt5.TRADE_RETCODE_REQUOTE: "REQUOTE",
    mt5.TRADE_RETCODE_REJECT: "REJECTED",
    mt5.TRADE_RETCODE_NO_MONEY: "INSUFFICIENT_MARGIN",
    mt5.TRADE_RETCODE_PRICE_OFF: "PRICE_OFF",
    mt5.TRADE_RETCODE_TIMEOUT: "TIMEOUT",
    mt5.TRADE_RETCODE_INVALID_PRICE: "INVALID_PRICE",
    mt5.TRADE_RETCODE_INVALID_STOPS: "INVALID_STOPS",
    mt5.TRADE_RETCODE_TRADE_DISABLED: "TRADE_DISABLED",
    mt5.TRADE_RETCODE_MARKET_CLOSED: "MARKET_CLOSED",
    mt5.TRADE_RETCODE_CONNECTION: "NETWORK_ERROR",
    # ... fill all
}

def map_retcode(retcode: int) -> str:
    return MT5_TO_IBROKER_ERROR.get(retcode, f"MT5_UNKNOWN_{retcode}")
```

Classifica anche `is_transient(retcode) -> bool` per dire al OrderExecutor se ritentare (REQUOTE, TIMEOUT, NETWORK_ERROR = sì; INSUFFICIENT_MARGIN, INVALID_PRICE = no).

### 4. discover_mt5_symbols.py

Utility CLI che si connette, lista tutti i simboli, e dump in JSON:

```
python -m scripts.discover_mt5_symbols --output config/mt5_symbols_discovered.json
```

Per ogni simbolo: name, currency_base, currency_profit, digits, point, trade_contract_size, volume_min, volume_step, volume_max, trade_mode (full/long_only/short_only/close_only/disabled), swap_long, swap_short, spread, time.

Importante per noi: filtra simboli che ci interessano (forex majors, oro, eventualmente crypto se OANDA TMS li ha). Stampa tabella riassuntiva per i top 20.

### 5. smoke_test_mt5_broker.py

Test LIVE su demo (non mockato), eseguito manualmente dall'utente quando vuole verificare:

```
python -m scripts.smoke_test_mt5_broker
```

Sequenza:
1. Connect via MT5Broker
2. Print account_info (verifica balance ~50000 EUR)
3. Discover simboli forex disponibili (EUR_USD mapping)
4. Get market_data per EURUSD broker symbol
5. Place test order: BUY EURUSD volume 0.01 con SL/TP a ±20 pip
6. Verifica position aperta via get_positions
7. Aspetta 5 secondi
8. Close position
9. Verifica balance variato di poco (commissioni/spread)
10. Disconnect

Se ogni step ritorna verde, MT5Broker funziona contro demo reale. Output chiaro pass/fail per ogni step.

## Acceptance criteria

[C1] Tutti i test unit verdi (target ~30+ nuovi test, tutti mockano MetaTrader5):
```
pytest tests/test_execution/test_mt5_broker.py tests/test_execution/test_mt5_symbol_mapper.py tests/test_execution/test_mt5_error_codes.py -v
```

[C2] Smoke test manuale su demo va a buon fine (tutti i 10 step verdi):
```
python -m scripts.smoke_test_mt5_broker
```
NB: questo test richiede MT5 terminale aperto e loggato. Non si lancia in CI.

[C3] Decimal audit confermato:
- Zero `Decimal(float_value)` calls — sempre `Decimal(str(float_value))`
- Tutti i campi numerici delle dataclass IBroker rimangono Decimal

[C4] Symbol discovery script genera `config/mt5_symbols_discovered.json` con almeno: EURUSD (o variante), GBPUSD, USDJPY, USDCHF, e simbolo oro (XAUUSD o variante). Verifica visiva.

[C5] Test riproducibilità: due chiamate identiche a `mt5.order_send` mockato devono produrre risultati identici (no randomness in MT5Broker logic).

[C6] Test gestione errori transient: simula REQUOTE → OrderExecutor deve ritentare (su MT5Broker è solo segnalazione, retry è in OrderExecutor da Step 6). Simula INSUFFICIENT_MARGIN → no retry.

[C7] Integration end-to-end con MockBroker disattivato: il TradingEventLoop di Step 6 deve girare 30 minuti contro MT5Broker reale demo con strategia buy_and_hold su EURUSD, aprire 1 posizione, chiuderla a fine periodo. P&L registrato in DB paper_trading correttamente.

[C8] Sostituibilità verificata: cambiando solo la fabbrica del broker in `scripts/run_paper_trading.py` da MockBroker a MT5Broker, il sistema gira senza altre modifiche. Questo è il vero stress test dell'architettura broker-agnostic di Step 6.

## Ordine di esecuzione

Step 7.1: install MetaTrader5 + smoke test manuale base (verifica account_info ritorna dati) → conferma all'utente prima di procedere
Step 7.2: mt5_error_codes.py + test → green
Step 7.3: mt5_symbol_mapper.py + test → green
Step 7.4: discover_mt5_symbols.py + run script → verifica output JSON ha tutti i simboli forex needed
Step 7.5: mt5_broker.py (connect, disconnect, get_account_info) + test → green
Step 7.6: mt5_broker.py (get_market_data, subscribe_bars) + test → green
Step 7.7: mt5_broker.py (create_position, close_position, get_positions) + test → green
Step 7.8: smoke_test_mt5_broker.py + run manuale → tutti 10 step verdi
Step 7.9: Integration test C7 con MT5Broker reale, 30 min su demo
Step 7.10: Verifica C8 sostituibilità in run_paper_trading.py

## Deliverable finale

Report con:
1. Output di `discover_mt5_symbols`: simboli forex mappati per i 4 pair + oro
2. Risultato smoke test (10/10 verde)
3. Numero test unit nuovi e tutti green
4. Risultato integration test 30min: P&L finale, posizione aperta e chiusa, DB paper_trading consistente
5. Conferma sostituibilità MockBroker ↔ MT5Broker via factory change
6. Eventuali quirk del broker OANDA TMS scoperti durante il lavoro (es. simboli con suffissi strani, retcode non documentati, limiti spread/volume specifici)

## Importante

Se durante l'implementazione scopri che OANDA TMS Poland MT5 ha quirk seri che bloccano (es. non permette ORDER_FILLING_IOC, simboli con naming completamente diverso, account demo limitato), FERMATI e segnala. Non patchare in fretta — meglio capire e decidere se vale la pena o se passiamo a un altro broker MT5 (IC Markets, Pepperstone demo, ecc).

## Vai

Inizia da Step 7.1 (install + smoke base). Aspetta conferma utente prima di procedere a 7.2.
