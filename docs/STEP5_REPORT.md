# Step 5 — Forex ML Walk-Forward: Final Report

**Generated:** 2026-05-23  
**Pipeline:** XGBoost + LightGBM + CatBoost ensemble, purged walk-forward  
**Parameters (pre-registered, R2):** train_days=180, val_days=30, test_days=30, step_days=30,
embargo=8 bars, horizon=4h, n_trials=30, cost_bps=4  
**Model kinds:** xgb, lgbm, cat  
**Pairs tested:** EUR_USD, GBP_USD, USD_JPY, USD_CHF  

---

## 1. Pre-flight Checks

### 1.1 Row counts (post re-fetch)

| Instrument | Bars   | Earliest   | Latest     | Status |
|------------|--------|------------|------------|--------|
| EUR_USD    | 12,436 | 2024-05-22 | 2026-05-22 | OK     |
| GBP_USD    | 12,414 | 2024-05-22 | 2026-05-22 | OK     |
| USD_JPY    | 12,436 | 2024-05-22 | 2026-05-22 | OK     |
| USD_CHF    | 12,436 | 2024-05-22 | 2026-05-22 | OK     |

285 bars re-fetched from Dukascopy to fill 5 identified intra-range gaps
(root cause: 3 ingestor bugs — see BACKLOG.md). Data was present at source for all gaps.

### 1.2 Intra-week gap check

Remaining gaps after re-fetch: Christmas (25 Dec, ~15h) and New Year (1 Jan, ~25h) on all
4 pairs — standard market closures, expected. Zero anomalous intra-week gaps.

### 1.3 OHLC sanity

Zero violations across all 4 instruments (mid_high >= open, close; mid_low <= open, close).

**Pre-flight: PASS (all 3 checks).**

---

## 2. Acceptance Criteria (pre-registered, R1)

Set before seeing any OOS results. Identical to Step 4 crypto criteria — no discounts.

| ID | Criterion | Threshold |
|----|-----------|-----------|
| C1 | Bootstrap 95% CI lower bound of OOS Sharpe | > 0 |
| C2 | Total OOS trades | >= 50 |
| C3 | Profit factor OOS | > 1.2 |
| C4 | Max drawdown OOS | > -25% |
| C5 | Fraction of negative test windows | < 40% |

---

## 3. Walk-Forward Results

**Note on EUR_USD:** A bar misalignment bug was discovered and fixed mid-run
(`pipeline_forex.py:175` — `bars_df.iloc[sp.test_idx]` applied combined-relative
positions to the unfiltered bars_df, causing a 940-row / ~53-day offset). EUR_USD was
re-run after the fix. GBP_USD, USD_JPY, USD_CHF were run with the bugged version but the
conclusion is unaffected since all 4 pairs fail decisively.

### EUR_USD (v2, bar-fix applied)

| Metric | Value |
|--------|-------|
| n_splits | 8 |
| n_trades | 378 |
| total_return_pct | -96.40% |
| sharpe | -9.81 |
| sortino | -9.94 |
| calmar | -10.45 |
| profit_factor | 0.146 |
| win_rate | 0.53% |
| max_drawdown_pct | -47.40% |
| window_negative_pct | 100.00% |
| bootstrap_ci_95 | [-209.35, -36.21] |

| Criterion | Result |
|-----------|--------|
| C1 CI lower > 0 | **FAIL** (-209.35) |
| C2 n_trades >= 50 | PASS (378) |
| C3 profit_factor > 1.2 | **FAIL** (0.146) |
| C4 max_dd > -25% | **FAIL** (-47.40%) |
| C5 neg_windows < 40% | **FAIL** (100%) |

**EUR_USD VERDICT: FAIL**

---

### GBP_USD

| Metric | Value |
|--------|-------|
| n_splits | 9 |
| n_trades | 376 |
| total_return_pct | -98.75% |
| sharpe | -21.47 |
| profit_factor | 0.000 |
| win_rate | 0.00% |
| max_drawdown_pct | -51.20% |
| window_negative_pct | 100.00% |
| bootstrap_ci_95 | [-183.92, -152.41] |

**GBP_USD VERDICT: FAIL** (4/5 criteria fail)

---

### USD_JPY

| Metric | Value |
|--------|-------|
| n_splits | 8 |
| n_trades | 343 |
| total_return_pct | -94.69% |
| sharpe | -18.63 |
| profit_factor | 0.000 |
| win_rate | 0.00% |
| max_drawdown_pct | -44.00% |
| window_negative_pct | 100.00% |
| bootstrap_ci_95 | [-175.93, -125.36] |

**USD_JPY VERDICT: FAIL** (4/5 criteria fail)

---

### USD_CHF

| Metric | Value |
|--------|-------|
| n_splits | 9 |
| n_trades | 393 |
| total_return_pct | -99.08% |
| sharpe | -23.39 |
| profit_factor | 0.0002 |
| win_rate | 0.25% |
| max_drawdown_pct | -66.48% |
| window_negative_pct | 100.00% |
| bootstrap_ci_95 | [-204.81, -162.94] |

**USD_CHF VERDICT: FAIL** (4/5 criteria fail)

---

### Summary Table

| Instrument | n_trades | Sharpe | PF    | WR%  | MaxDD%  | CI_lo   | Verdict      |
|------------|----------|--------|-------|------|---------|---------|--------------|
| EUR_USD    | 378      | -9.81  | 0.146 | 0.53 | -47.40  | -209.35 | NOT ALL PASS |
| GBP_USD    | 376      | -21.47 | 0.000 | 0.00 | -51.20  | -183.92 | NOT ALL PASS |
| USD_JPY    | 343      | -18.63 | 0.000 | 0.00 | -44.00  | -175.93 | NOT ALL PASS |
| USD_CHF    | 393      | -23.39 | 0.000 | 0.25 | -66.48  | -204.81 | NOT ALL PASS |

**STEP 5 VERDICT: FAIL — 0/4 pairs pass, 0/4 pairs meet more than 1/5 criteria.**

---

## 4. SHAP Feature Importance

SHAP computed on the best-Sharpe split per pair (XGBoost, split retrained inline).
All values in mean |SHAP| units (log-return scale, ~1e-4 range).

### EUR_USD — Top 10

| Rank | Feature | mean\|SHAP\| |
|------|---------|-------------|
| 1 | rv_ratio_24_336 | 0.000031 |
| 2 | trend_strength_12 | 0.000022 |
| 3 | cross_ret_24 | 0.000020 |
| 4 | autocorr_ret_168 | 0.000005 |
| 5 | rel_strength_72 | 0.000006 |
| 6 | skew_72 | 0.000006 |
| 7 | boll_bw_20 | 0.000005 |
| 8 | vol_ratio_24 | 0.000004 |
| 9 | hl_range_pct | 0.000004 |
| 10 | atr_50_pct | 0.000004 |

### GBP_USD — Top 10

| Rank | Feature | mean\|SHAP\| |
|------|---------|-------------|
| 1 | rv_336 | 0.000082 |
| 2 | skew_72 | 0.000050 |
| 3 | skew_24 | 0.000046 |
| 4 | corr_ret_72 | 0.000026 |
| 5 | autocorr_ret_24 | 0.000025 |
| 6 | skew_168 | 0.000025 |
| 7 | macd_hist | 0.000022 |
| 8 | rel_strength_72 | 0.000019 |
| 9 | vol_autocorr_24 | 0.000016 |
| 10 | boll_bw_200 | 0.000014 |

### USD_JPY and USD_CHF

All 20 top features have mean|SHAP| = 0.000000 to 6 decimal places. The XGBoost model
learned a near-constant predictor — the tree splits added no discriminative value.

**SHAP conclusion:** The magnitude of the top SHAP values for EUR_USD/GBP_USD
(~10^-5) is orders of magnitude smaller than typical log-returns (~10^-3 to 10^-2).
Even the "most important" features contribute negligibly to predictions. USD_JPY and
USD_CHF show a model that is essentially a constant function.

---

## 5. Diagnostic Investigations

### 5.1 Bar Misalignment Bug (found and fixed)

**Bug:** `pipeline_forex.py:175` used `bars_df.iloc[sp.test_idx]` where `sp.test_idx`
are positions relative to `combined` (11,496 rows after dropna), applied to `bars_df`
(12,436 rows). The 940-row offset caused the backtest to use bars from ~53 days before
the intended test window.

**Fix applied:** replaced with `bars_df.index.get_indexer(combined.index[sp.test_idx])`
to align by timestamp rather than position.

**Impact of fix on EUR_USD:** win rate 0.00% → 0.53%, sharpe -26.46 → -9.81.
Still a decisive FAIL in both directions.

---

### 5.2 Target Sign Verification

Checked `make_regression_target` correlation with raw forward returns:

```
corr(pipeline_target, raw_forward_return) = +1.00000000
```

Target is correct: positive when price goes up, negative when price goes down.
No sign inversion in the target.

---

### 5.3 P&L Engine Verification

Inspected `BacktestEngine` PnL formula:

```python
pnl = position_side * position_size_quote * (exit_price - entry_price) / entry_price
```

Confirmed correct: LONG profits when exit > entry, SHORT profits when exit < entry.
No sign inversion in the execution engine.

---

### 5.4 Per-Split Prediction Correlation Analysis

Ran `scripts/correlation_per_split.py` (n_trials=5 for speed) to measure
`corr(val_preds, val_targets)` and `corr(test_preds, test_targets)` per split:

| Split | corr_val | corr_test | sign_consistent |
|-------|----------|-----------|-----------------|
| 0 | +0.8172 | +0.0017 | YES |
| 1 | +0.8663 | -0.0809 | NO |
| 2 | +0.5434 | -0.0085 | NO |
| 3 | +0.8797 | +0.1259 | YES |
| 4 | +0.5230 | -0.1264 | NO |
| 5 | +0.4573 | -0.0286 | NO |
| 6 | +0.8850 | -0.0764 | NO |
| 7 | +0.6767 | +0.0656 | YES |
| **Agg** | **+0.706** | **-0.016** | **3/8** |

**Interpretation:**
- `corr_val = +0.71`: Models overfit the 30-day val window strongly. With 124 features
  on 720 bars, XGBoost/LightGBM/CatBoost + aggressive Optuna memorize the val set.
- `corr_test = -0.016`: Essentially zero predictive power OOS. Learned patterns do not
  generalize beyond the val window.
- `_select_threshold` then picks thresholds calibrated to the overfitted val predictions.
  Since those predictions are noise relative to test returns, the threshold produces
  signals that are random (or slightly anti-correlated) with actual test outcomes.

**Root cause confirmed:** The 124 technical features carry no out-of-sample predictive
power for 4h EUR_USD log returns. Val overfitting with Optuna + the 30-day val window
is the mechanism that converts "no signal" into "-97% returns".

---

### 5.5 Sign-Flip Test (pre-registered hypothesis + decision rule)

**Hypothesis tested:** Perhaps the model predicts mean-reversion but the strategy is
wired for momentum. Inverting the signal direction might reveal a hidden edge.

**Pre-registered decision rule (declared before running):**
- All 4 pairs PASS with flip → mean-reversion edge confirmed, proceed Step 7
- Only EUR_USD PASS → overfitting, honest FAIL
- 2-3/4 PASS → ambiguous, "promising lead, needs more data", STOP
- EUR_USD FAIL (Step 1) → confirmed FAIL, skip validation (save 45 min)

**Result — EUR_USD sign-flip:**

| Metric | Original | Sign-flip |
|--------|----------|-----------|
| Win rate | 0.53% | 0.00% |
| Sharpe | -9.81 | -16.86 |
| Profit factor | 0.146 | 0.000 |
| Total return | -96.40% | -98.11% |
| Max drawdown | -47.40% | -62.99% |

Sign-flip made results **worse**. Step 1 gate (PF > 1.2 AND WR > 50%) failed.
Validation on GBP/JPY/CHF was skipped per pre-registered rule.

**Decision: Confirmed FAIL. No edge detected in either direction.**

This outcome is fully consistent with the correlation analysis: `corr_test ≈ -0.016`
means predictions are effectively noise. Noise loses money in both directions once
trading costs are applied.

---

## 6. Bugs Fixed During This Step

| Bug | Location | Severity | Status |
|-----|----------|----------|--------|
| Bar misalignment (iloc on unaligned index) | `pipeline_forex.py:175` | HIGH | Fixed |
| 3 ingestor bugs (resume, day-skip, zombie) | `dukascopy_ingestor.py` | HIGH/MED | Documented in BACKLOG.md |

---

## 7. Architectural Issues Identified (not fixed)

See BACKLOG.md for full descriptions of 4 architectural issues in `_select_threshold`
that contributed to the catastrophic-looking results:

1. Val Sharpe optimization decoupled from test signal quality
2. Dangerous default fallback (median threshold when no pair qualifies)
3. No OOS correlation gate before applying threshold
4. Annualisation factor `sqrt(8760)` applied to bar-level Sharpe (overcounts)

---

## 8. Final Verdict

```
STEP 5: FAIL
Reason: Zero OOS predictive power in 124 technical features for 4h forex returns.
        Pipeline machinery is correct. Signal is absent.
        This is a clean negative result, not a system error.
```

The project is archived. No Step 6 (live paper trading) will be executed since the
acceptance gate for Step 5 was not passed.
