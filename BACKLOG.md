# TradingAI — Bug & Architecture Backlog

Discovered during Step 5 execution (2026-05-23). Items are documented for future
reference but were NOT fixed during Step 5 per the project constraints.
Project is now archived after Step 5 FAIL.

---

## Section A — Ingestor Bugs

All three bugs are in `src/tradingai/data/dukascopy_ingestor.py`.

---

### BUG-1 — Resume logic blind to intra-range gaps

**File:** `src/tradingai/data/dukascopy_ingestor.py:237-239`  
**Severity:** HIGH

```python
if start >= db_min and end <= db_max:
    log.info("resume: range fully covered", instrument=instrument)
    # exits without checking for holes inside the range
```

**Impact:** If any day was silently skipped during the original download (network
error, rate limit, process kill), subsequent runs with `resume=True` see
`db_min/db_max` covering the full date range and exit without re-fetching the missing
days. Gaps become permanent unless detected and manually re-fetched.
Root cause of the EUR_USD Oct 2024 and all USD_CHF gaps found in Step 5 (5 gap sets,
285 bars missing, all re-fetched manually).

**Fix proposed:** After the `start >= db_min and end <= db_max` branch, run a
gap-detection query and re-fetch days where gaps exceed a threshold (e.g. >2h
intra-week). Add a `gap_fill: bool = True` parameter to
`ingest_historical_dukascopy`.

---

### BUG-2 — Silent day-skip on any exception

**File:** `src/tradingai/data/dukascopy_ingestor.py:138-143`  
**Severity:** HIGH

```python
except Exception as exc:
    log.warning("failed to fetch day, skipping",
                instrument=db_instrument, day=str(cursor_day), error=str(exc))
    cursor_day += timedelta(days=1)
    continue   # day silently dropped — no retry, no record in DB
```

**Impact:** Any exception that slips past tenacity's per-file retry (connection
reset, DNS failure, LZMA decode error on partial response) causes the entire day to
be skipped with only a log warning. The missing day is not recorded anywhere
queryable, and the resume logic (BUG-1) will never attempt to fill it.

**Fix proposed:**
1. Record skipped days in an `ingestion_skipped_days` table `(instrument, day, reason, attempted_at)`.
2. Add a day-level retry (2 attempts with exponential backoff).
3. Alternatively, raise after N consecutive day failures to force operator attention.

---

### BUG-3 — Zombie runs never marked as failed

**File:** `src/tradingai/data/dukascopy_ingestor.py:241-248`  
**Severity:** MEDIUM

**Impact:** `_finish_run` is called only on clean exit. If the process is killed
(SIGKILL, OOM, machine reboot), the `ingestion_runs` row stays at `status='running'`
forever. Found 5 zombie runs in Step 5 pre-flight (ids 16-20 for USD_CHF and USD_JPY).

**Fix proposed:**
1. On startup, mark any `status='running'` rows older than N hours as `'zombie'`.
2. Add a `last_heartbeat` column updated periodically during the fetch loop.
3. Wrap the ingestion body in an `atexit` / `signal.signal` handler so `_finish_run`
   is called even on SIGTERM.

---

## Section B — Architectural Issues in `_select_threshold`

All four issues are in `src/tradingai/ml/pipeline.py:98-130`.
They collectively amplify the cost of having low-signal features and are why the
pipeline produced catastrophically negative OOS results rather than flat results.

---

### ARCH-1 — Val Sharpe optimisation decoupled from test signal

**File:** `src/tradingai/ml/pipeline.py:115-128`  
**Severity:** HIGH

`_select_threshold` maximises `mean(signal * val_targets) / std * sqrt(8760)` on val
predictions. With 30 days = 720 bars and 3 models × 30 Optuna trials, the ensemble
overfits the val window heavily (`corr_val = +0.71` measured). The selected threshold
pair is calibrated to these overfitted predictions, which carry near-zero correlation
with actual test returns (`corr_test = -0.016`). Result: thresholds that generate
signals which are effectively random on the test set, but appear good on val.

**Fix proposed:** Require `corr(val_preds, val_targets) < threshold_guard` (e.g. 0.3)
before trusting the selected threshold. Above this level, val overfitting is too high
to trust the threshold selection.

---

### ARCH-2 — Dangerous default fallback with near-constant predictions

**File:** `src/tradingai/ml/pipeline.py:113`  
**Severity:** HIGH

```python
best_pair = (float(np.median(val_preds)), float(-np.median(np.abs(val_preds))))
```

When no quantile pair qualifies (fewer than 5 active bars), the default threshold is
`(median, -median_abs)`. When predictions are near-constant (as they are when models
learn nothing — USD_JPY/USD_CHF SHAP = 0.000000), this default produces near-zero
thresholds, causing the strategy to take positions on nearly every bar. The result is
maximum trade count and maximum cost drag on noise.

**Fix proposed:** Add a `no_trade` fallback: if `best_sharpe < 0` at the end of the
grid search, return `(+inf, -inf)` (effectively no signals). Only trade when the
threshold selection finds a positive val Sharpe.

---

### ARCH-3 — No OOS correlation gate before applying threshold

**File:** `src/tradingai/ml/pipeline.py` (design-level)  
**Severity:** MEDIUM

The pipeline applies whatever threshold `_select_threshold` returns, unconditionally.
There is no check that the model has any correlation with future returns before
committing to a direction. A simple gate — e.g. require `|corr(val_preds, val_targets)| > 0.05`
— would have stopped all trading in the near-zero-signal splits, converting a -96%
result into near-flat.

**Fix proposed:** Add a per-split "signal quality gate" before running the backtest.
If gate fails, record zero trades for that split rather than noisy directional signals.

---

### ARCH-4 — Annualisation factor sqrt(8760) applied to bar-level Sharpe

**File:** `src/tradingai/ml/pipeline.py:125`  
**Severity:** LOW (cosmetic, does not affect model selection)

```python
sharpe = mean_r / std_r * np.sqrt(8760)
```

`sqrt(8760)` is the annualisation for hourly returns. The val Sharpe is computed on
bar-by-bar simulated returns (one bar = 1h), which is correct. However, when the
active bars are a subset of total bars (signal is FLAT for most bars), the effective
sampling frequency drops. The reported val Sharpe numbers (-88 to -265) are
misleadingly large in magnitude due to this — they reflect the hourly compound of a
very bad signal applied infrequently, not a statistically meaningful annual Sharpe.
This inflated magnitude makes the criterion gap look worse than it is.

**Fix proposed:** Compute Sharpe on the full return series (not just active bars) or
clearly label it as "active-bar Sharpe". For the threshold grid search, this has no
functional impact since all candidates are evaluated consistently.

---

## Section C — Documentation / Process Issues

---

### DOC-1 — CLI discrepancy between STEP5_PROMPT.md and implementation

**Severity:** LOW (documentation only)

The STEP5_PROMPT.md specified a CLI that does not exist in
`scripts/run_forex_ml_walkforward.py`:

| Documented | Actual |
|-----------|--------|
| `--symbol <pair>` | `-i/--instruments` (repeatable) |
| `--output <dir>` | Not implemented (stdout only) |
| `--seed 42` | Not implemented (seed hardcoded inside ModelTrainer) |
| `--optuna-trials` | `--n-trials` |
| `--train-days/--val-days/--test-days/--step-days` | Not implemented (hardcoded defaults matching spec) |
| `--model-path` (SHAP script) | Not implemented (SHAP re-runs walk-forward inline) |
| `--resolution` | Not implemented (H1 hardcoded) |

All hardcoded defaults match the target parameters (180/30/30/30, 30 trials, 4h
horizon) so results are correct. Only the prompt documentation is wrong.

**Fix proposed:** Update STEP5_PROMPT.md to document the actual CLI or add the missing
flags to the script.
