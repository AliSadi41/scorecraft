# Model card — Scorecraft credit scorecard

_Format after Mitchell et al., "Model Cards for Model Reporting" (2019). Aggregate figures only._

## Model details

| | Champion | Challenger | Published demo card |
|---|---|---|---|
| Type | WoE binning + logistic regression scorecard | LightGBM (gradient-boosted trees) | WoE scorecard (JSON points table) |
| Features | 17 (selected from 156 by IV, correlation and coefficient sign) | all 156 | 11 (the teacher's characteristics, from 18 form-friendly candidates) |
| Trained on | Home Credit training split (215,257 applications) | same | **50,000 synthetic applicants** labelled by a real-data teacher |
| Published | no (competition data) | no | yes — `models/demo_scorecard.json`, served by the API and the demo |

- Score scale: **600 points = 50:1 good:bad odds, +20 points doubles the odds** (PDO 20).
- Decision: approve when PD ≤ cut-off. The cut-off maximises profit on the validation split with a
  15 % margin on good loans and LGD 45 % (EAD = credit amount).
- Code: `src/scorecraft/` · reproduce: see the README.

## Intended use

- **Intended:** a portfolio demonstration of how a retail-credit scorecard is built, evaluated,
  explained and served; teaching material for credit-risk modelling.
- **Out of scope:** real lending decisions. The models have not been validated on any lender's
  population, out-of-time data or a regulatory review. The demo card is trained on synthetic data.

## Data

[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)
(Kaggle): 307,511 labelled applications, 8.07 % default rate, plus six history tables. A fixed,
target-stratified 70 / 15 / 15 train / validation / test split (`seed = 42`). The data is subject to
the competition rules and is not redistributed. Gender (`CODE_GENDER`) is excluded from all models
and used only for the fairness check.

## Metrics (held-out test split, 46,127 applications)

| Model | Gini | KS | Brier | PSI train→test | Cut-off | Approval | Bad rate among approved |
|---|---|---|---|---|---|---|---|
| Scorecard | 0.506 | 0.378 | 0.0682 | 0.0002 | 0.23 | 94.3 % | 6.7 % |
| LightGBM | 0.565 | 0.426 | 0.0660 | 0.0008 | 0.25 | 94.3 % | 6.4 % |
| Teacher (real data, 18 demo features) | 0.495 | | | | | | |
| Published demo card (synthetic data) | 0.480 | | | | 0.26 | | |

Kaggle late submission (LightGBM, unlabelled competition test set): **AUC 0.7749 private / 0.7817 public** (Gini 0.550 / 0.563), in line with the held-out test AUC of 0.782 (Gini 0.565).

## Explainability

Every decision has reason codes: for the scorecard the characteristics where the applicant lost the
most points against the best band (a missing-information band is never the target, and a missing
value is reported as "not available" rather than as an adverse fact), for LightGBM
the largest positive SHAP contributions. All scorecard coefficients have the expected sign, so a
safer band never earns fewer points.

## Fairness

At the chosen cut-off the gender adverse impact ratio is **0.97** for both models (women 95.4 %,
men 92.2 % approval; the four-fifths rule flags < 0.80). Approved men default more often
(8.3 % vs 5.9 %), so approval parity and equal calibration across groups do not coincide. The demo
card was not separately audited for fairness: its synthetic training data has no protected
attribute.

## Limitations and risks

- **Selection bias:** only previously approved loans have outcomes; no reject inference.
- **Same-period data:** stability (PSI) was measured within one period, not out of time.
- **Illustrative economics:** margin, LGD and EAD are assumptions; the sensitivity table in
  `model_report.md` shows how strongly the cut-off depends on them.
- **External scores dominate:** the strongest signal is the external bureau scores
  (`EXT_SOURCE_*`), whose construction is unknown; most declines share that main reason.
- **Demo card:** learned from synthetic applicants whose distributions were set by hand; it
  imitates the teacher on the demo features (Gini 0.480 vs 0.495) but is not the production model.
