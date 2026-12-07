# Scorecraft — Credit Risk Scorecard

> **Status:** work in progress.

Scorecraft builds a bank-style credit risk model on the
[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) data:
features engineered in SQL (DuckDB) from seven relational tables, a classic
**WoE + logistic regression scorecard** compared against **LightGBM**, bank-grade
evaluation (Gini, KS, calibration, PSI), a profit-based approval cut-off,
per-decision **reason codes**, a scoring API and a live demo.

## Data

The data is **not** included in this repository. It is subject to the Kaggle
competition rules: accept them on the competition page, then download with the
Kaggle API (see *Reproduce*, coming soon).

---

**Türkçe özet:** Home Credit verisiyle banka tarzı kredi riski modeli —
SQL ile özellik çıkarımı, skorkart ve LightGBM karşılaştırması, kâra dayalı
onay eşiği, red gerekçeleri, API ve canlı demo. (Geliştirme sürüyor.)
