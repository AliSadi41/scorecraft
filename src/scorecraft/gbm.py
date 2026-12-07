"""LightGBM challenger model: native categoricals, monotone constraints, Optuna tuning."""

import lightgbm as lgb
import numpy as np
import optuna

from scorecraft.dataset import Split

SEED = 42
# Business logic the model must respect: a better external score can never raise the risk.
MONOTONE_DECREASING: tuple[str, ...] = (
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "EXT_SOURCE_MEAN",
)


def _monotone(columns) -> list[int]:
    return [-1 if c in MONOTONE_DECREASING else 0 for c in columns]


def fit_gbm(train: Split, valid: Split, params: dict | None = None) -> lgb.LGBMClassifier:
    """Fit with early stopping on validation AUC (at most 5000 trees, patience 200)."""
    model = lgb.LGBMClassifier(
        n_estimators=5000,
        random_state=SEED,
        monotone_constraints=_monotone(train.X.columns),
        monotone_constraints_method="advanced",
        verbose=-1,
        **(params or {}),
    )
    model.fit(
        train.X,
        train.y,
        eval_X=(valid.X,),
        eval_y=(valid.y,),
        eval_metric="auc",
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )
    return model


def predict_pd(model: lgb.LGBMClassifier, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def tune_gbm(train: Split, valid: Split, n_trials: int = 30) -> dict:
    """Optuna TPE search; objective = validation AUC of the early-stopped model."""
    from sklearn.metrics import roc_auc_score

    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 400),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        model = fit_gbm(train, valid, params)
        return roc_auc_score(valid.y, predict_pd(model, valid.X))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    return {**study.best_params, "subsample_freq": 1}
