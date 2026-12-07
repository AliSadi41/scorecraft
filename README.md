# Scorecraft — Credit Risk Scorecard

> **Status:** work in progress.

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
uv run pytest
```

---

**Türkçe özet:** Home Credit verisiyle banka tarzı kredi riski modeli —
SQL ile özellik çıkarımı, skorkart ve LightGBM karşılaştırması, kâra dayalı
onay eşiği, red gerekçeleri, API ve canlı demo. (Geliştirme sürüyor.)
