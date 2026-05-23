# Step 5: Forex ML Walk-Forward Execution + SHAP Analysis

## Contesto

Il download Dukascopy è completo: 4 pair (EUR_USD, GBP_USD, USD_JPY, USD_CHF), 2 anni di H1, in tabella `forex_candles`. La pipeline ML walk-forward è già stata implementata e testata (155 test green da Step 6, walk-forward forex specifico in `src/tradingai/ml/pipeline_forex.py` + script `scripts/run_forex_ml_walkforward.py` + SHAP `scripts/shap_forex.py`).

Questo è uno **step di esecuzione + report**, non di implementazione.

## Vincoli operativi

- NON modificare codice in `src/tradingai/ml/` o `src/tradingai/execution/`
- NON modificare gli script `scripts/run_forex_ml_walkforward.py` o `scripts/shap_forex.py`
- Se trovi bug o assunzioni sbagliate nel codice esistente, FERMATI e segnalalo invece di patch silenziosi
- Risultati salvati in `results/step5_forex_ml/` (crea la cartella)

## Pre-flight checks

Prima di lanciare il walk-forward, verifica integrità dati:

1. **Row count per pair** (atteso ~12.000-12.500 bars per ogni simbolo):
```sql
SELECT instrument, COUNT(*) as bars, MIN(open_time) as earliest, MAX(open_time) as latest
FROM forex_candles
GROUP BY instrument ORDER BY instrument;
```

2. **No gap critici** (forex chiusa weekend è normale, ma no gap intra-week):
```sql
WITH gaps AS (
  SELECT instrument, open_time,
         LAG(open_time) OVER (PARTITION BY instrument ORDER BY open_time) as prev_time,
         EXTRACT(EPOCH FROM open_time - LAG(open_time) OVER (PARTITION BY instrument ORDER BY open_time))/3600 as gap_hours
  FROM forex_candles
)
SELECT instrument, COUNT(*) as gap_count
FROM gaps
WHERE gap_hours > 2 AND EXTRACT(DOW FROM prev_time) BETWEEN 1 AND 4
GROUP BY instrument;
```
Attesa: zero o pochissimi gap intra-week. Gap di 48-72h tra venerdì sera e domenica sera sono normali (weekend).

3. **OHLC sanity** (high >= low, high >= open, high >= close, low <= open, low <= close):
```sql
SELECT instrument, COUNT(*) as violations
FROM forex_candles
WHERE high < low OR high < open OR high < close OR low > open OR low > close
GROUP BY instrument;
```
Attesa: zero violazioni.

Se uno dei tre check fallisce, FERMATI e segnala. Non procedere con dati corrotti.

## Esecuzione walk-forward

Per ognuno dei 4 pair (EUR_USD, GBP_USD, USD_JPY, USD_CHF):

```
python -m scripts.run_forex_ml_walkforward \
  --symbol <pair> \
  --resolution 1h \
  --train-days 180 \
  --val-days 30 \
  --test-days 30 \
  --step-days 30 \
  --optuna-trials 30 \
  --seed 42 \
  --output results/step5_forex_ml/<pair>/
```

Parametri identici a Step 4-ML su crypto (purged walk-forward, ensemble XGBoost+LightGBM+CatBoost, Optuna 30 trial per ottimizzazione hyperparameters, feature engineering 124 features).

Tempo atteso: ~10-20 min per pair su RTX 5090 + Ryzen 9, totale ~40-80 min per tutti e 4.

Lancia i 4 walk-forward in **sequenza** (non parallelo: serve tutta la GPU per ogni run, e Optuna fa già parallel trials internamente).

## SHAP feature importance

Dopo i walk-forward, per ogni pair:
```
python -m scripts.shap_forex \
  --symbol <pair> \
  --model-path results/step5_forex_ml/<pair>/best_model.pkl \
  --output results/step5_forex_ml/<pair>/shap/
```

Genera:
- Top 20 features per importance media
- SHAP summary plot PNG
- Salva CSV con `feature_name, mean_abs_shap, rank`

## Acceptance criteria (PRE-REGISTRATI, identici a Step 4-ML)

Per ogni pair, calcola le 5 metriche e applica il criterio:

[C1] Bootstrap 95% CI lower bound dei returns OOS aggregati > 0
[C2] Numero totale trade OOS aggregati >= 50
[C3] Profit factor OOS aggregato > 1.2
[C4] Max drawdown OOS aggregato > -25% (cioè drawdown peggiore di -25% = FAIL)
[C5] Frazione di window test con return negativo < 40%

**Pair passa** solo se TUTTI 5 criteri sono soddisfatti.
**Step 5 ha edge** se ALMENO UN pair passa tutti 5 criteri.

NON spostare i criteri dopo aver visto i risultati. NON cherry-pickare pair che soddisfano alcuni criteri. NON cambiare horizon/feature/window dopo aver visto risultati di un pair per "rimediare" su un altro. Se i 4 pair falliscono, è un risultato negativo pulito — lo accettiamo come abbiamo fatto per crypto.

## Deliverable finale

Crea file `results/step5_forex_ml/REPORT.md` con:

1. **Pre-flight check results**: row counts, gap counts, OHLC violations per pair
2. **Per pair**, tabella con:
   - n_train_windows, n_test_windows
   - n_trades_oos totale
   - mean_return_oos, std, sharpe
   - profit_factor
   - bootstrap CI 95% [low, high] sui returns
   - max_drawdown_oos
   - window_negative_pct
   - **VERDETTO**: PASS/FAIL per ognuno dei C1-C5, e PASS/FAIL complessivo del pair
3. **Verdetto globale Step 5**: PASS (almeno un pair completo) o FAIL (nessun pair completo)
4. **SHAP top 20 features per ogni pair**: tabella unica con feature name e rank per ognuno dei 4 pair, evidenziando feature che appaiono nei top 20 di MULTIPLI pair (segnale che potrebbe essere un pattern strutturale forex e non rumore symbol-specifico)
5. **Eventuali bug spec o assunzioni del codice che hai trovato durante l'esecuzione**

**Importante:** report onesto, niente sugar coating. Se è FAIL su tutti i pair, scrivilo con la stessa chiarezza con cui scriveresti un PASS. Se è PASS su uno o più pair, non saltare a conclusioni — il PASS su walk-forward storico è una condizione necessaria ma non sufficiente; serve poi paper trading vivo per validare in condizioni reali (= Step 7+8).

## Vai

Inizia dai pre-flight checks. Se sono tutti OK, parti con EUR_USD walk-forward. Aggiornami via log mentre vai avanti se serve. Report finale quando hai tutti e 4 i pair completi.
