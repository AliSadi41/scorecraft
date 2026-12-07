"""Train both models, pick the cut-off on validation, evaluate once on test."""

from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd

from scorecraft import explain, gbm
from scorecraft import metrics as mt
from scorecraft import scorecard as sc
from scorecraft.dataset import Split
from scorecraft.paths import DATA_PROCESSED, ROOT

LGD = 0.45
MARGINS = (0.05, 0.10, 0.15, 0.25)
MIN_GROUP = 30  # groups smaller than this are too small for a fairness rate


def _ead(s: Split) -> np.ndarray:
    return s.X["AMT_CREDIT"].to_numpy(dtype=float)


def _evaluate(name, predict, splits, protected, margin) -> dict:
    p = {k: predict(s.X) for k, s in splits.items()}
    va, te = splits["valid"], splits["test"]

    def basic(s, q):
        return {"gini": mt.gini(s.y, q), "ks": mt.ks(s.y, q), "brier": mt.brier(s.y, q)}

    strategy_valid = mt.strategy_table(va.y, p["valid"], _ead(va), lgd=LGD, margin=margin)
    cutoff = mt.choose_cutoff(strategy_valid)
    approved = p["test"] <= cutoff
    at_cut = mt.strategy_table(te.y, p["test"], _ead(te), lgd=LGD, margin=margin, cutoffs=[cutoff])

    groups = protected.set_index("SK_ID_CURR").loc[te.ids, "CODE_GENDER"].to_numpy()
    big = pd.Series(groups).map(pd.Series(groups).value_counts()) >= MIN_GROUP
    fairness = mt.fairness_table(approved[big], te.y[big], groups[big])

    sens = []
    for m in MARGINS:  # cut-off re-chosen on validation for each margin, measured on test
        c = mt.choose_cutoff(mt.strategy_table(va.y, p["valid"], _ead(va), lgd=LGD, margin=m))
        row = mt.strategy_table(te.y, p["test"], _ead(te), lgd=LGD, margin=m, cutoffs=[c]).iloc[0]
        sens.append({"margin": m, **row.to_dict()})

    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(te.y, p["test"])
    return {
        "name": name,
        "valid": basic(va, p["valid"]),
        "test": {**basic(te, p["test"]), "psi": mt.psi(p["train"], p["test"])},
        "cutoff": cutoff,
        "at_cutoff": at_cut.iloc[0].to_dict(),
        "strategy_valid": strategy_valid,
        "calibration_test": mt.calibration_table(te.y, p["test"]),
        "roc_test": (fpr, tpr),
        "fairness": fairness,
        "sensitivity": pd.DataFrame(sens),
        "declined_test": ~approved,
    }


def _top_reasons(reasons: list[list[str]], n: int = 5) -> pd.DataFrame:
    first = pd.Series([r[0] for r in reasons if r])
    share = first.value_counts(normalize=True).head(n)
    return share.rename_axis("reason").reset_index(name="share")


def run(
    splits: dict[str, Split],
    protected: pd.DataFrame,
    n_trials: int = 30,
    margin: float = 0.15,
    out_dir: Path = DATA_PROCESSED / "models",
    mlflow_uri: str | None = None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if mlflow_uri is None:
        (ROOT / "mlruns").mkdir(exist_ok=True)
        mlflow_uri = f"sqlite:///{(ROOT / 'mlruns' / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("scorecraft")

    card = sc.fit_scorecard(splits["train"])
    params = gbm.tune_gbm(splits["train"], splits["valid"], n_trials=n_trials)
    booster = gbm.fit_gbm(splits["train"], splits["valid"], params)

    models = {
        "scorecard": _evaluate(
            "scorecard", lambda X: sc.predict_pd(card, X), splits, protected, margin
        ),
        "lightgbm": _evaluate(
            "lightgbm", lambda X: gbm.predict_pd(booster, X), splits, protected, margin
        ),
    }
    te = splits["test"].X
    models["scorecard"]["top_reasons"] = _top_reasons(
        explain.scorecard_reasons(card, te[models["scorecard"]["declined_test"]])
    )
    models["lightgbm"]["top_reasons"] = _top_reasons(
        explain.shap_reasons(booster, te[models["lightgbm"]["declined_test"]])
    )

    joblib.dump(card, out_dir / "scorecard.joblib")
    joblib.dump(booster, out_dir / "lightgbm.joblib")
    run_params = {
        "scorecard": {"n_features": len(card.features), "margin": margin, "lgd": LGD},
        "lightgbm": {
            **params,
            "n_trees": booster.best_iteration_,
            "margin": margin,
            "lgd": LGD,
        },
    }
    for name, m in models.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params(run_params[name])
            mlflow.log_metrics({f"valid_{k}": v for k, v in m["valid"].items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in m["test"].items()})
            mlflow.log_metrics({"cutoff": m["cutoff"], **m["at_cutoff"]})

    return {
        "models": models,
        "margin": margin,
        "lgd": LGD,
        "scorecard_points": sc.points_table(card),
        "scorecard_features": card.features,
        "gbm_params": run_params["lightgbm"],
        "n": {k: len(s.y) for k, s in splits.items()},
    }
