# Scorecraft — Credit Risk Scorecard

> **Status:** data pipeline, models and evaluation done — scoring API and live demo in progress.

Scorecraft builds a bank-style credit risk model on the
[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) data:
features engineered in SQL (DuckDB) from seven relational tables, a classic
**WoE + logistic regression scorecard** compared against **LightGBM**, bank-grade
evaluation (Gini, KS, calibration, PSI), a profit-based approval cut-off,
per-decision **reason codes**, a scoring API and a live demo.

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
uv run python -m scorecraft download   # ~690 MB into data/raw
uv run python -m scorecraft parquet
uv run python -m scorecraft features
uv run python -m scorecraft split
uv run python notebooks/01_eda.py      # training split only -> reports/data_summary.md
uv run python -m scorecraft train      # both models -> reports/model_report.md (~45 min)
uv run pytest
```

---

**Türkçe özet:** Home Credit verisiyle banka tarzı kredi riski modeli —
SQL ile özellik çıkarımı, skorkart (test Gini 0,506) ve LightGBM (test Gini 0,565)
karşılaştırması, kâra dayalı onay eşiği, adillik kontrolü ve red gerekçeleri.
API ve canlı demo geliştiriliyor.
