"""Demo scorecard that can be published: trained on synthetic applicants only.

1. A *teacher* scorecard is fitted on the real training split, restricted to the
   ``DEMO_FEATURES`` the demo form can ask about.
2. Synthetic applicants are drawn from the hand-set distributions below (plausible
   ranges for a consumer-credit book; no real row is copied or resampled).
3. Each synthetic applicant gets a default label drawn from the teacher's PD.
4. The published *student* scorecard is fitted on the synthetic data alone.

The student therefore imitates the real model's behaviour on the demo features, while
the published artefact never saw a row of the competition data.
"""

import numpy as np
import pandas as pd

from scorecraft import metrics as mt
from scorecraft import scorecard as sc
from scorecraft.card_export import export_card
from scorecraft.dataset import Split, apply_categories
from scorecraft.serving.applicant import (
    CONTRACT_TYPES,
    DEMO_FEATURES,
    EDUCATION,
    INCOME_TYPES,
    Applicant,
    to_features,
)

LGD = 0.45  # same as pipeline.LGD (not imported: pipeline pulls in MLflow)

# Hand-set sampling distributions (shares sum to 1).
INCOME_TYPE_P = (0.50, 0.23, 0.18, 0.08, 0.01)
EDUCATION_P = (0.70, 0.24, 0.035, 0.02, 0.005)
CONTRACT_P = (0.90, 0.10)
REGION_P = (0.11, 0.75, 0.14)  # ratings 1, 2, 3
P_NO_EXTERNAL_SCORE = 0.05
P_NO_BUREAU = 0.14
P_NO_PREVIOUS = 0.06
CATEGORY_LEVELS = {
    "NAME_EDUCATION_TYPE": sorted(EDUCATION),
    "NAME_INCOME_TYPE": sorted(INCOME_TYPES),
    "NAME_CONTRACT_TYPE": sorted(CONTRACT_TYPES),
}


def _maybe(rng, value: float, p_none: float) -> float | None:
    return None if rng.random() < p_none else value


def _one(rng: np.random.Generator) -> Applicant:
    income_type = str(rng.choice(INCOME_TYPES, p=INCOME_TYPE_P))
    contract = str(rng.choice(CONTRACT_TYPES, p=CONTRACT_P))
    age = float(rng.uniform(21, 69))
    if income_type in ("Pensioner", "Unemployed"):
        employed = None if rng.random() < 0.9 else float(rng.uniform(0, 3))
    else:
        employed = float(rng.exponential(6.0))  # working types always have an employment record
    if employed is not None:
        employed = min(employed, age - 18)
    income = float(np.clip(rng.lognormal(np.log(150_000), 0.5), 30_000, 1_500_000))
    credit = float(np.clip(rng.lognormal(np.log(500_000), 0.6), 45_000, 4_000_000))
    annuity = credit * float(rng.uniform(0.03, 0.10))
    p_no_goods = 0.5 if contract == "Revolving loans" else 0.02
    # credit / goods ratio: mostly a little above 1 (fees, insurance), long right tail
    goods = _maybe(rng, credit / (1 + 0.8 * float(rng.beta(1.2, 4))), p_no_goods)

    if rng.random() < P_NO_BUREAU:
        active, debt = None, None
    else:
        active = int(min(rng.poisson(1.8), 50))
        debt = _maybe(rng, 0.0 if active == 0 else float(rng.beta(2, 5) * 1.2), 0.15)
    if rng.random() < P_NO_PREVIOUS:
        refused, late = None, None
    else:
        refused = 0.0 if rng.random() < 0.6 else float(rng.beta(1.5, 4))
        late = 0.0 if rng.random() < 0.4 else float(rng.beta(1, 8))

    return Applicant(
        age_years=age,
        employed_years=employed,
        income=income,
        credit_amount=credit,
        annuity=annuity,
        goods_price=goods,
        education=str(rng.choice(EDUCATION, p=EDUCATION_P)),
        income_type=income_type,
        contract_type=contract,
        region_rating=int(rng.choice([1, 2, 3], p=REGION_P)),
        external_score=_maybe(rng, float(rng.beta(5, 5)), P_NO_EXTERNAL_SCORE),
        bureau_active_loans=active,
        bureau_debt_ratio=debt,
        prev_refused_share=refused,
        late_payment_share=late,
    )


def sample_applicants(n: int, seed: int = 42) -> list[Applicant]:
    rng = np.random.default_rng(seed)
    return [_one(rng) for _ in range(n)]


def features_frame(applicants: list[Applicant]) -> pd.DataFrame:
    """Model features of the applicants: columns ``DEMO_FEATURES``, None -> NaN."""
    df = pd.DataFrame([to_features(a) for a in applicants], columns=list(DEMO_FEATURES))
    num = [c for c in DEMO_FEATURES if c not in CATEGORY_LEVELS]
    df[num] = df[num].astype(float)
    return apply_categories(df, CATEGORY_LEVELS)


def _demo_split(s: Split) -> Split:
    return Split(X=s.X[list(DEMO_FEATURES)], y=s.y, ids=s.ids)


def build_demo_card(
    splits: dict[str, Split], n_synthetic: int = 50_000, seed: int = 42, margin: float = 0.15
) -> tuple[dict, dict]:
    """Return ``(card, summary)``; Gini values in the summary are on the real test split."""
    train, valid, test = (_demo_split(splits[k]) for k in ("train", "valid", "test"))
    teacher = sc.fit_scorecard(train)

    p_valid = sc.predict_pd(teacher, valid.X)
    ead = splits["valid"].X["AMT_CREDIT"].to_numpy(dtype=float)
    cutoff = mt.choose_cutoff(mt.strategy_table(valid.y, p_valid, ead, lgd=LGD, margin=margin))

    X = features_frame(sample_applicants(n_synthetic, seed=seed))
    rng = np.random.default_rng(seed + 1)
    y = pd.Series((rng.random(n_synthetic) < sc.predict_pd(teacher, X)).astype(int))
    # The student imitates the teacher: same characteristics, no IV threshold (a weak but real
    # teacher characteristic can fall below it on synthetic data); correlation and coefficient
    # sign rules still apply.
    student = sc.fit_scorecard(
        Split(X=X[teacher.features], y=y, ids=pd.Series(np.arange(n_synthetic))),
        min_iv=0.0,
    )

    test_X = apply_categories(test.X, CATEGORY_LEVELS)
    summary = {
        "teacher_gini_test": mt.gini(test.y, sc.predict_pd(teacher, test.X)),
        "demo_gini_test": mt.gini(test.y, sc.predict_pd(student, test_X)),
        "cutoff_pd": cutoff,
        "n_synthetic": n_synthetic,
        "n_features": len(student.features),
        "features": list(student.features),
        "teacher_features": list(teacher.features),
    }
    meta = {
        "trained_on": "synthetic",
        "n_synthetic": n_synthetic,
        "seed": seed,
        "teacher": "WoE scorecard fitted on the demo features of the real training split",
        "margin": margin,
        "lgd": LGD,
    }
    return export_card(student, cutoff, meta), summary


def write_demo_card(card: dict, summary: dict, models_dir, reports_dir) -> tuple:
    """Write ``demo_scorecard.json`` and ``demo_card.md``; return both paths."""
    import json
    from pathlib import Path

    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / "demo_scorecard.json"
    path.write_text(json.dumps(card, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# Demo scorecard",
        "",
        "_Generated by `python -m scorecraft demo-card`. Aggregate results only._",
        "",
        "The scorecard behind the live demo and the API is **trained on synthetic applicants "
        "only**. A teacher scorecard fitted on the real training split (restricted to the "
        "features the demo form asks about) labels "
        f"{summary['n_synthetic']:,} synthetic applicants drawn from hand-set distributions; "
        "the published student scorecard learns from those labels alone, so no competition "
        "data is contained in or recoverable row by row from the published card.",
        "",
        "| Model | Features | Gini on the real test split |",
        "|---|---|---|",
        f"| Teacher (real data, demo features) | {len(DEMO_FEATURES)} candidates "
        f"| {summary['teacher_gini_test']:.3f} |",
        f"| Published demo card (synthetic data) | {summary['n_features']} "
        f"| {summary['demo_gini_test']:.3f} |",
        "",
        f"Approval cut-off: PD ≤ **{summary['cutoff_pd']:.2f}** (profit-maximising on the "
        "real validation split, 15 % margin, LGD 45 %).",
        "",
        "Features in the demo card: " + ", ".join(f"`{f}`" for f in summary["features"]) + ".",
        "",
    ]
    md = reports_dir / "demo_card.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    return path, md
