"""Scorecraft live demo: a loan application in, score / PD / decision / reasons out.

Scores in-process with the same JSON scorecard and feature code as the API.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # Streamlit Cloud runs the file, it does not install

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from scorecraft.serving.applicant import (  # noqa: E402
    CONTRACT_TYPES,
    EDUCATION,
    FIELD_FEATURES,
    INCOME_TYPES,
    Applicant,
    to_features,
)
from scorecraft.serving.card import load_card  # noqa: E402

CARD_PATH = os.environ.get("SCORECRAFT_CARD") or ROOT / "models" / "demo_scorecard.json"
REPO = "https://github.com/AliSadi41/scorecraft"
DISCLAIMER = "Demo model trained on synthetic applicants — not a lending decision."

# field -> (label, kind, extra); "optional" fields get a "not available" checkbox
FIELDS = {
    "age_years": ("Age (years)", "number", {"min_value": 18.0, "max_value": 75.0, "step": 1.0}),
    "employed_years": (
        "Years in current job",
        "optional",
        {"min_value": 0.0, "max_value": 60.0, "step": 0.5, "none": "Not employed / pensioner"},
    ),
    "income": ("Annual income", "number", {"min_value": 1.0, "step": 10_000.0}),
    "credit_amount": ("Credit amount requested", "number", {"min_value": 1.0, "step": 10_000.0}),
    "annuity": ("Loan annuity (instalment)", "number", {"min_value": 1.0, "step": 1_000.0}),
    "goods_price": (
        "Price of the goods financed",
        "optional",
        {"min_value": 1.0, "step": 10_000.0, "none": "No goods financed"},
    ),
    "education": ("Education", "select", {"options": EDUCATION}),
    "income_type": ("Income type", "select", {"options": INCOME_TYPES}),
    "contract_type": ("Loan type", "select", {"options": CONTRACT_TYPES}),
    "region_rating": ("Region rating (1 = best)", "select", {"options": (1, 2, 3)}),
    "external_score": (
        "External credit-bureau score (0–1, higher = safer)",
        "optional",
        {"min_value": 0.0, "max_value": 1.0, "step": 0.01, "none": "No external score"},
    ),
    "bureau_active_loans": (
        "Active loans at other lenders",
        "optional",
        {"min_value": 0, "max_value": 50, "step": 1, "none": "No credit-bureau record"},
    ),
    "bureau_debt_ratio": (
        "Outstanding debt / credit at other lenders",
        "optional",
        {"min_value": 0.0, "max_value": 10.0, "step": 0.05, "none": "Not available"},
    ),
    "prev_refused_share": (
        "Share of previous applications refused",
        "optional",
        {"min_value": 0.0, "max_value": 1.0, "step": 0.05, "none": "No previous applications"},
    ),
    "late_payment_share": (
        "Share of previous instalments paid late",
        "optional",
        {"min_value": 0.0, "max_value": 1.0, "step": 0.05, "none": "No previous instalments"},
    ),
}

EXAMPLES = {
    "low": {
        "age_years": 45.0,
        "employed_years": 12.0,
        "income": 300_000.0,
        "credit_amount": 400_000.0,
        "annuity": 20_000.0,
        "goods_price": 380_000.0,
        "education": "Higher education",
        "income_type": "State servant",
        "contract_type": "Cash loans",
        "region_rating": 1,
        "external_score": 0.75,
        "bureau_active_loans": 1,
        "bureau_debt_ratio": 0.1,
        "prev_refused_share": 0.0,
        "late_payment_share": 0.0,
    },
    "high": {
        "age_years": 24.0,
        "employed_years": 0.5,
        "income": 90_000.0,
        "credit_amount": 900_000.0,
        "annuity": 60_000.0,
        "goods_price": 700_000.0,
        "education": "Lower secondary",
        "income_type": "Working",
        "contract_type": "Cash loans",
        "region_rating": 3,
        "external_score": 0.12,
        "bureau_active_loans": 6,
        "bureau_debt_ratio": 0.9,
        "prev_refused_share": 0.6,
        "late_payment_share": 0.4,
    },
}


@st.cache_resource
def load(path: str):
    return load_card(path)


def fill(example: dict) -> None:
    for name, value in example.items():
        st.session_state[name] = value
        st.session_state[f"{name}__none"] = value is None
    st.session_state.pop("result", None)


UNUSED = " · not used by this card"


def form_values(used: set[str]) -> dict:
    values = {}
    for name, (label, kind, extra) in FIELDS.items():
        if not set(FIELD_FEATURES[name]) & used:
            label += UNUSED
        opts = {k: v for k, v in extra.items() if k != "none"}
        if kind == "select":
            values[name] = st.selectbox(label, key=name, **opts)
            continue
        if kind == "optional" and st.checkbox(extra["none"], key=f"{name}__none"):
            values[name] = None
            continue
        values[name] = st.number_input(label, key=name, **opts)
    return values


st.set_page_config(page_title="Scorecraft — credit scorecard demo", layout="wide")
if "age_years" not in st.session_state:
    fill(EXAMPLES["low"])

st.title("Scorecraft — credit scorecard demo")
st.caption(DISCLAIMER)

b1, b2, _ = st.columns([1, 1, 2])
b1.button("Low-risk example", on_click=fill, args=(EXAMPLES["low"],), width="stretch")
b2.button("High-risk example", on_click=fill, args=(EXAMPLES["high"],), width="stretch")

try:
    card = load(str(CARD_PATH))
except (OSError, ValueError) as e:
    st.error(f"Could not load the scorecard ({CARD_PATH}): {e}")
    st.stop()
used = {f["name"] for f in card.features}
st.caption(
    f"Fields marked “{UNUSED.strip(' ·')}” do not change the score: the published demo card "
    f"uses {len(used)} of its 18 candidate characteristics."
)

left, right = st.columns([1, 1], gap="large")
with left, st.form("application"):
    values = form_values(used)
    submitted = st.form_submit_button("Score application", type="primary")

if submitted:
    try:
        features = to_features(Applicant(**values))
        st.session_state["result"] = card.score(features)
        st.session_state.pop("error", None)
    except ValidationError as e:
        st.session_state.pop("result", None)
        st.session_state["error"] = "; ".join(
            f"{'.'.join(map(str, err['loc'])) or 'application'}: {err['msg']}" for err in e.errors()
        )

with right:
    if "error" in st.session_state:
        st.error(st.session_state["error"])
    result = st.session_state.get("result")
    if result is None:
        st.info("Fill in the application (or load an example) and press **Score application**.")
    else:
        c = card
        verdict = (
            f"PD {result.pd:.1%} {'≤' if result.approved else '>'} cut-off {c.cutoff_pd:.0%} "
            "(profit-maximising)"
        )
        if result.approved:
            st.success(f"Approve — {verdict}")
        else:
            st.error(f"Decline — {verdict}")
        m1, m2 = st.columns(2)
        m1.metric("Score", f"{round(result.score)}")
        m2.metric("Probability of default", f"{result.pd:.1%}")
        st.subheader("Main reasons")
        if result.reasons:
            st.markdown("\n".join(f"{i}. {r}" for i, r in enumerate(result.reasons, 1)))
        else:
            st.markdown("No factor lowered this score: every characteristic is in its best band.")
        st.subheader("Points lost against the best band")
        lost = pd.DataFrame(
            {
                "characteristic": [f["reason"] for f in c.features],
                "points lost": [
                    max(0.0, max(f["points"]) - result.points[f["name"]]) for f in c.features
                ],
            }
        ).sort_values("points lost", ascending=False)
        st.bar_chart(lost, x="characteristic", y="points lost", horizontal=True, sort=False)
        st.caption(f"Score {round(result.score)} = sum of the points of every characteristic.")
    st.caption(DISCLAIMER)

with st.expander("How it works"):
    st.markdown(
        f"""
- **Scorecard:** each characteristic falls into a band worth a number of points; the score is
  the sum. Scale: **600 points = 50:1 good:bad odds**, every **+20 points doubles the odds**.
- **Probability of default (PD)** follows from the score; the application is approved when the
  PD is at or below the profit-maximising cut-off (15 % margin, 45 % loss given default).
- **Reasons** are the characteristics where the applicant lost the most points against the best
  band.
- **Synthetic training data:** the real model was trained on Home Credit competition data, which
  cannot be redistributed. A teacher scorecard trained on that data labelled synthetic applicants;
  this published card learned from those labels only (Gini 0.480 vs 0.495 for the teacher on the
  real test split).
- Code, evaluation and model card: [{REPO}]({REPO})
"""
    )
