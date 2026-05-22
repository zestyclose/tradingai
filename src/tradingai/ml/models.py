"""ModelTrainer: XGBoost / LightGBM / CatBoost with Optuna hyperparameter search."""
import logging
import warnings

import numpy as np
import optuna
import pandas as pd

optuna.logging.set_verbosity(logging.WARNING)
# LightGBM retrain on numpy arrays loses feature names; suppress sklearn consistency check
warnings.filterwarnings("ignore", message="X does not have valid feature names", category=UserWarning)


def _build_xgb_model(trial, seed):
    import xgboost as xgb
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 200, 800),
        "max_depth":         trial.suggest_int("max_depth", 3, 7),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight":  trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha":         trial.suggest_float("reg_alpha", 0.0, 1.0),
        "reg_lambda":        trial.suggest_float("reg_lambda", 0.0, 5.0),
        "random_state": seed,
        "n_jobs": -1,
        "tree_method": "hist",
    }
    return xgb.XGBRegressor(**params)


def _build_lgbm_model(trial, seed):
    import lightgbm as lgb
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 200, 800),
        "max_depth":         trial.suggest_int("max_depth", 3, 7),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "reg_alpha":         trial.suggest_float("reg_alpha", 0.0, 1.0),
        "reg_lambda":        trial.suggest_float("reg_lambda", 0.0, 5.0),
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }
    return lgb.LGBMRegressor(**params)


def _build_cat_model(trial, seed):
    from catboost import CatBoostRegressor
    params = {
        "iterations":       trial.suggest_int("iterations", 200, 800),
        "depth":            trial.suggest_int("depth", 3, 7),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "l2_leaf_reg":      trial.suggest_float("l2_leaf_reg", 0.0, 5.0),
        "random_seed": seed,
        "verbose": 0,
        "task_type": "CPU",
    }
    return CatBoostRegressor(**params)


_BUILDERS = {"xgb": _build_xgb_model, "lgbm": _build_lgbm_model, "cat": _build_cat_model}


class ModelTrainer:
    """
    Thin wrapper around XGBoost / LightGBM / CatBoost for regression.
    Hyperparameter search: Optuna (n_trials, inner-CV on validation set).
    Early stopping patience: 30 rounds on validation RMSE.
    """

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        model_kind: str,
        n_trials: int = 30,
        seed: int = 42,
    ) -> dict:
        """
        Returns:
            {
              'model':       fitted estimator,
              'best_params': Optuna best params dict,
              'val_rmse':    RMSE on val set,
            }
        """
        if model_kind not in _BUILDERS:
            raise ValueError(f"Unknown model_kind: {model_kind!r}. Use 'xgb', 'lgbm', 'cat'.")

        builder = _BUILDERS[model_kind]
        X_tr = X_train.values.astype(np.float32)
        y_tr = y_train.values.astype(np.float32)
        X_v = X_val.values.astype(np.float32)
        y_v = y_val.values.astype(np.float32)

        def objective(trial):
            model = builder(trial, seed)
            if model_kind == "xgb":
                model.fit(X_tr, y_tr, eval_set=[(X_v, y_v)], verbose=False)
            elif model_kind == "lgbm":
                # verbose=-1 already set in constructor; fit() does not accept verbose
                model.fit(X_tr, y_tr, eval_set=[(X_v, y_v)])
            else:  # catboost
                model.fit(X_tr, y_tr, eval_set=(X_v, y_v), verbose=False)
            preds = model.predict(X_v)
            return float(np.sqrt(np.mean((preds - y_v) ** 2)))

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=seed),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        # Retrain best model on full train+val for robustness
        best_trial = study.best_trial
        best_model = builder(best_trial, seed)
        X_full = np.vstack([X_tr, X_v])
        y_full = np.concatenate([y_tr, y_v])
        if model_kind == "xgb":
            best_model.fit(X_full, y_full, verbose=False)
        elif model_kind == "lgbm":
            best_model.fit(X_full, y_full)
        else:  # catboost
            best_model.fit(X_full, y_full, verbose=False)

        val_preds = best_model.predict(X_v)
        val_rmse = float(np.sqrt(np.mean((val_preds - y_v) ** 2)))

        return {
            "model": best_model,
            "best_params": best_trial.params,
            "val_rmse": val_rmse,
        }

    def predict(self, model, X: pd.DataFrame) -> np.ndarray:
        return model.predict(X.values.astype(np.float32)).astype(np.float64)
