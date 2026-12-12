# Scorecraft — Credit Risk Scorecard

**Live demo:** [scorecraft.streamlit.app](https://scorecraft.streamlit.app) · **Model card:** [`reports/model_card.md`](reports/model_card.md)

![Demo](reports/figures/demo.png)

Scorecraft builds a bank-style credit risk model on the
[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) data:
features engineered in SQL (DuckDB) from seven relational tables, a classic
**WoE + logistic regression scorecard** compared against **LightGBM**, bank-grade
evaluation (Gini, KS, calibration, PSI), a profit-based approval cut-off,
per-decision **reason codes**, a scoring API (FastAPI + Docker) and a live demo (Streamlit).

## Data

Seven relational tables, ~60 M rows in total: 307,511 labelled applications
(**8.07 % default rate**) plus credit-bureau history, previous applications,
instalment payments, POS/cash and credit-card balances.

The data is **not** included in this repository: it is subject to the Kaggle
competition rules (no redistribution). Only code and aggregate statistics are
published here — see [`reports/data_summary.md`](reports/data_summary.md).

![Default rate by external score decile](reports/figures/default_rate_by_ext_source.png)

## Feature pipeline

```
Kaggle CSV ─► Parquet ─► DuckDB SQL (one query per table, aggregated per applicant)
           ─► LEFT JOIN on SK_ID_CURR ─► features.parquet (356,255 × 159)
```

- History tables are aggregated **before** joining, so every application appears exactly once.
- Applicants without bureau / previous history are kept (`HAS_BUREAU`, `HAS_PREV` flags):
  they default more often (10.2 % vs 7.7 %).
- `DAYS_EMPLOYED = 365243` (dataset code for "not employed / pensioner") becomes NULL
  plus a flag; ratios use `NULLIF` so a zero denominator gives NULL, never infinity.
- Partial payments are summed per instalment before measuring lateness / underpayment
  (per payment row, "underpaid" would be inflated from 0.6 % to 9.5 %); closed (`C`) and
  unknown (`X`) bureau months carry no delinquency information and are excluded.
- `CODE_GENDER` is **not** a model input; it is stored separately for the fairness check.
- Fixed, target-stratified 70 / 15 / 15 train / valid / test split (`seed = 42`).

Every edge case above is pinned by a test that runs on a small synthetic dataset
with hand-computed expected values, so CI never needs the real data.

## Results

Both models are trained on the same split. Binning and feature selection use the **train**
set; tuning, early stopping and the approval cut-off use **validation**; the **test** set
(46,127 applications) is scored once, at the end.

| Model | Gini (valid) | Gini (test) | KS (test) | Brier (test) | PSI train→test |
|---|---|---|---|---|---|
| Scorecard (WoE + logistic regression, 17 features) | 0.508 | 0.506 | 0.378 | 0.0682 | 0.0002 |
| LightGBM (Optuna-tuned, monotone constraints) | 0.565 | 0.565 | 0.426 | 0.0660 | 0.0008 |

- **No overfitting or leakage:** validation and test Gini are virtually identical.
- **The explainability trade-off is measurable:** the challenger gains ~0.06 Gini over the
  transparent scorecard, the usual champion / challenger question a credit-risk team decides.
- **Well calibrated:** predicted PDs match observed default rates across deciles
  ([calibration plot](reports/figures/calibration.png)).

### Profit-based cut-off

Approve when PD ≤ cut-off; a repaid loan earns a 15 % margin on the credit amount, a defaulted
loan loses LGD = 45 %. The profit-maximising cut-off found on validation is **0.23–0.25**,
close to the analytical break-even `margin / (margin + LGD) = 0.25` — a further sign that the
predicted PDs are well calibrated.

| Model | Cut-off | Approval rate | Bad rate among approved |
|---|---|---|---|
| Scorecard | 0.23 | 94.3 % | 6.7 % |
| LightGBM | 0.25 | 94.3 % | 6.4 % |

With a 5 % margin the cut-off drops to 0.10 and approval to ~75 %: the
[sensitivity table](reports/model_report.md#sensitivity-to-the-margin-assumption) shows how much
the business assumption drives the decision.

![Strategy curve](reports/figures/strategy.png)

### Fairness

Gender is not a model input. At the chosen cut-off the adverse impact ratio is **0.97**
(women 95.4 % vs men 92.2 % approval for the scorecard; the four-fifths rule flags < 0.80).
Approved men still default more often (8.3 % vs 5.9 %), a reminder that equal approval rates and equal calibration
are different fairness criteria.

### Reason codes

Every decision comes with its top reasons: points lost per feature for the scorecard, positive
SHAP contributions for LightGBM. The most common main reason for a decline is low external
credit-bureau scores. Every scorecard coefficient is checked to have the expected sign, so a
safer bin never earns fewer points (three collinear features that flipped sign were removed). Full details: [`reports/model_report.md`](reports/model_report.md),
scorecard points: [`reports/scorecard_points.md`](reports/scorecard_points.md).

## Live demo and scoring API

The real models are trained on competition data that cannot be redistributed, so the published
scorecard is built by **teacher–student distillation**:

1. a *teacher* scorecard is fitted on the real training split, restricted to 18 characteristics a
   loan form can ask for;
2. 50,000 synthetic applicants are drawn from hand-set distributions (no real row is copied);
3. their default labels are drawn from the teacher's PD;
4. the published *student* scorecard learns from the synthetic data alone.

| Model | Gini on the real test split |
|---|---|
| Teacher (real data, demo features) | 0.495 |
| Published demo card (synthetic data, 11 features) | 0.480 |

The card is a plain JSON points table ([`models/demo_scorecard.json`](models/demo_scorecard.json)):
bin edges and points per characteristic, scored with the Python standard library — no pickle, no
ML libraries at serving time. A parity test checks that it reproduces the fitted scorecard's PD to
1e-9, including missing values, unseen categories and values exactly on a bin edge. The demo, the
API and the synthetic-data generator share one feature function, so features are derived the same
way at training and serving time. Details: [`reports/demo_card.md`](reports/demo_card.md).

**Scoring API** (FastAPI, Docker image built and smoke-tested in CI):

```bash
docker build -t scorecraft-api .
docker run -p 8000:8000 scorecraft-api        # interactive docs at http://localhost:8000/docs
curl -X POST localhost:8000/score -H "Content-Type: application/json" -d '{
  "age_years": 40, "employed_years": 8, "income": 200000, "credit_amount": 500000,
  "annuity": 25000, "goods_price": 450000, "education": "Higher education",
  "income_type": "Working", "contract_type": "Cash loans", "region_rating": 2,
  "external_score": 0.55, "bureau_active_loans": 2, "bureau_debt_ratio": 0.4,
  "prev_refused_share": 0.0, "late_payment_share": 0.05}'
```

```json
{"score": 582, "pd": 0.036, "decision": "approve", "cutoff_pd": 0.26,
 "reasons": ["Low external credit bureau scores", "Loan term profile", "..."],
 "disclaimer": "Demo scorecard trained on synthetic applicants for illustration; not a lending decision."}
```

Invalid input (negative income, unknown income type, extra fields) returns **422** with the
offending field; a missing or incompatible card stops the service at start-up.

### Kaggle late submission

The LightGBM model scored on the unlabelled competition test set (48,744 applications):
**AUC 0.7749 private / 0.7817 public** (Gini 0.550 / 0.563), in line with the held-out test AUC of 0.782 (Gini 0.565) — an independent check of the held-out results above.

## Limitations

- **Selection bias / no reject inference:** the data only contains loans Home Credit approved,
  so the outcome of previously rejected applicants is unknown. The ~95 % approval rate is a
  re-ranking of an already screened population, not of the raw application flow.
- **Profit assumptions** (margin, LGD = 45 %, EAD = credit amount) are illustrative; a bank
  would use its own funding cost, pricing and recovery data.
- **Same-period data:** PSI is near zero because train and test come from the same period; a
  real deployment would be monitored on out-of-time data.
- **Competition data:** usable only under the Kaggle competition rules; no data or
  real-data model is published here.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and a Kaggle API token
(Kaggle → Settings → API Tokens → *Generate New Token*, saved to
`~/.kaggle/access_token`). Accept the competition rules first.

```bash
uv sync
uv run pre-commit install              # ruff check + format on every commit

# one command, end to end (skips the download if data/raw is complete):
uv run python -m scorecraft all

# or step by step:
uv run python -m scorecraft download   # ~690 MB into data/raw
uv run python -m scorecraft parquet
uv run python -m scorecraft features
uv run python -m scorecraft split
uv run python notebooks/01_eda.py      # training split only -> reports/data_summary.md
uv run python -m scorecraft train      # both models -> reports/model_report.md (~45 min)
uv run python -m scorecraft demo-card  # synthetic demo card -> models/demo_scorecard.json
uv run python -m scorecraft submit     # Kaggle submission -> data/processed/submission.csv
uv run streamlit run app/streamlit_app.py
uv run uvicorn scorecraft.serving.api:create_app --factory
uv run pytest
```

---

**Türkçe özet:** Home Credit verisiyle banka tarzı kredi riski modeli —
SQL ile özellik çıkarımı, skorkart (test Gini 0,506) ve LightGBM (test Gini 0,565)
karşılaştırması, kâra dayalı onay eşiği, adillik kontrolü ve red gerekçeleri.
Canlı demo ve FastAPI servisi, gerçek veriyle eğitilmiş bir öğretmen modelin etiketlediği
sentetik başvurulardan öğrenen yayınlanabilir bir skorkart kullanır (Gini 0,480).
