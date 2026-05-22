"""Tests for tradingai.ml.models — ModelTrainer with XGBoost and LightGBM."""
import numpy as np
import pandas as pd
import pytest

from tradingai.ml.models import ModelTrainer


def _make_data(n_train: int = 100, n_val: int = 30, n_features: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    cols = [f"f{i}" for i in range(n_features)]
    X_tr = pd.DataFrame(rng.standard_normal((n_train, n_features)), columns=cols)
    y_tr = pd.Series(rng.standard_normal(n_train))
    X_v = pd.DataFrame(rng.standard_normal((n_val, n_features)), columns=cols)
    y_v = pd.Series(rng.standard_normal(n_val))
    return X_tr, y_tr, X_v, y_v


@pytest.fixture(scope="module")
def trainer():
    return ModelTrainer()


# ── XGBoost ────────────────────────────────────────────────────────────────

def test_xgb_train_returns_required_keys(trainer):
    X_tr, y_tr, X_v, y_v = _make_data()
    res = trainer.train(X_tr, y_tr, X_v, y_v, model_kind="xgb", n_trials=1)
    assert "model" in res
    assert "best_params" in res
    assert "val_rmse" in res


def test_xgb_predict_shape(trainer):
    X_tr, y_tr, X_v, y_v = _make_data()
    res = trainer.train(X_tr, y_tr, X_v, y_v, model_kind="xgb", n_trials=1)
    preds = trainer.predict(res["model"], X_v)
    assert preds.shape == (len(X_v),)


def test_xgb_predict_float64(trainer):
    X_tr, y_tr, X_v, y_v = _make_data()
    res = trainer.train(X_tr, y_tr, X_v, y_v, model_kind="xgb", n_trials=1)
    preds = trainer.predict(res["model"], X_v)
    assert preds.dtype == np.float64


def test_xgb_val_rmse_non_negative(trainer):
    X_tr, y_tr, X_v, y_v = _make_data()
    res = trainer.train(X_tr, y_tr, X_v, y_v, model_kind="xgb", n_trials=1)
    assert res["val_rmse"] >= 0.0


def test_xgb_best_params_is_dict(trainer):
    X_tr, y_tr, X_v, y_v = _make_data()
    res = trainer.train(X_tr, y_tr, X_v, y_v, model_kind="xgb", n_trials=1)
    assert isinstance(res["best_params"], dict)
    assert len(res["best_params"]) > 0


def test_xgb_same_optuna_params_with_same_seed(trainer):
    X_tr, y_tr, X_v, y_v = _make_data()
    res1 = trainer.train(X_tr, y_tr, X_v, y_v, model_kind="xgb", n_trials=3, seed=42)
    res2 = trainer.train(X_tr, y_tr, X_v, y_v, model_kind="xgb", n_trials=3, seed=42)
    assert res1["best_params"] == res2["best_params"]


# ── LightGBM ───────────────────────────────────────────────────────────────

def test_lgbm_train_returns_required_keys(trainer):
    X_tr, y_tr, X_v, y_v = _make_data()
    res = trainer.train(X_tr, y_tr, X_v, y_v, model_kind="lgbm", n_trials=1)
    assert "model" in res and "best_params" in res and "val_rmse" in res


def test_lgbm_predict_shape(trainer):
    X_tr, y_tr, X_v, y_v = _make_data()
    res = trainer.train(X_tr, y_tr, X_v, y_v, model_kind="lgbm", n_trials=1)
    preds = trainer.predict(res["model"], X_v)
    assert preds.shape == (len(X_v),)


def test_lgbm_val_rmse_non_negative(trainer):
    X_tr, y_tr, X_v, y_v = _make_data()
    res = trainer.train(X_tr, y_tr, X_v, y_v, model_kind="lgbm", n_trials=1)
    assert res["val_rmse"] >= 0.0


# ── Error handling ─────────────────────────────────────────────────────────

def test_unknown_model_kind_raises(trainer):
    X_tr, y_tr, X_v, y_v = _make_data()
    with pytest.raises(ValueError, match="Unknown model_kind"):
        trainer.train(X_tr, y_tr, X_v, y_v, model_kind="unknown_model", n_trials=1)
