"""Reason codes: the top factors that pushed an applicant's risk up.

- Scorecard: points lost per feature = best points of that feature - points received.
- LightGBM: SHAP contributions (log-odds) that increase the predicted risk.
"""

import numpy as np
import pandas as pd
import shap

from scorecraft import scorecard as sc

REASON_TEXT: dict[str, str] = {
    "EXT_SOURCE_MEAN": "Low external credit bureau scores",
    "EXT_SOURCE_1": "Low external credit score (source 1)",
    "EXT_SOURCE_2": "Low external credit score (source 2)",
    "EXT_SOURCE_3": "Low external credit score (source 3)",
    "EXT_SOURCE_NNULL": "Few external credit scores available",
    "DAYS_EMPLOYED": "Short time in current employment",
    "EMPLOYED_YEARS": "Short time in current employment",
    "FLAG_EMPLOYED_ANOM": "Employment status",
    "AGE_YEARS": "Applicant age profile",
    "DAYS_BIRTH": "Applicant age profile",
    "DEBT_RATIO": "High debt relative to income",
    "CREDIT_INCOME_RATIO": "Requested credit is high relative to income",
    "ANNUITY_INCOME_RATIO": "Instalment is high relative to income",
    "CREDIT_GOODS_RATIO": "Credit amount exceeds the price of the goods",
    "CREDIT_TERM": "Loan term profile",
    "AMT_CREDIT": "Requested credit amount",
    "AMT_ANNUITY": "Instalment amount",
    "AMT_GOODS_PRICE": "Price of the goods financed",
    "AMT_INCOME_TOTAL": "Income level",
    "BUR_DEBT_CREDIT_RATIO": "High outstanding debt on other credits",
    "BUR_SUM_DEBT": "High total outstanding debt at other lenders",
    "BUR_DAYS_LAST_CREDIT": "Recently opened credit at other lenders",
    "BUR_N_ACTIVE": "Many active credits at other lenders",
    "BUR_N_LOANS": "Credit history length at other lenders",
    "BUR_MAX_OVERDUE_DAYS": "Overdue payments at other lenders",
    "BUR_SHARE_MONTHS_LATE": "Late months in credit bureau history",
    "BUR_MAX_DPD_BUCKET": "Serious delinquency in credit bureau history",
    "HAS_BUREAU": "No credit bureau history",
    "PREV_REFUSED_SHARE": "Previous applications were often refused",
    "PREV_N_REFUSED": "Previous applications were refused",
    "PREV_MEAN_APP_CREDIT_RATIO": "Previous loans differed from the amount applied for",
    "PREV_DAYS_LAST_DECISION": "Very recent previous application",
    "HAS_PREV": "No previous credit relationship",
    "INST_SHARE_LATE": "Late instalment payments on previous loans",
    "INST_MEAN_DAYS_LATE": "Days late on previous instalments",
    "INST_SHARE_UNDERPAID": "Underpaid instalments on previous loans",
    "POS_MAX_DPD": "Days past due on previous POS / cash loans",
    "POS_MEAN_DPD_DEF": "Defaulted days on previous POS / cash loans",
    "CC_MEAN_UTILIZATION": "High credit card utilisation",
    "CC_MAX_DPD": "Days past due on credit cards",
    "OCCUPATION_TYPE": "Occupation risk profile",
    "ORGANIZATION_TYPE": "Employer sector risk profile",
    "NAME_INCOME_TYPE": "Income type",
    "NAME_EDUCATION_TYPE": "Education level",
    "NAME_CONTRACT_TYPE": "Type of loan requested",
    "REGION_RATING_CLIENT": "Region risk rating",
    "REGION_RATING_CLIENT_W_CITY": "Region and city risk rating",
    "DAYS_ID_PUBLISH": "Recently changed identity document",
    "DAYS_LAST_PHONE_CHANGE": "Recently changed phone number",
    "DAYS_REGISTRATION": "Recent change of registration",
    "OWN_CAR_AGE": "Age of owned car",
    "FLAG_OWN_CAR": "No car owned",
    "CONTRACT": "Type of loan requested",
}


def reason_text(feature: str) -> str:
    return REASON_TEXT.get(feature, feature)


def _top_positive(contrib: pd.DataFrame, top: int) -> list[list[str]]:
    out = []
    for _, row in contrib.iterrows():
        texts: list[str] = []
        for f in row[row > 1e-9].sort_values(ascending=False).index:
            t = reason_text(f)
            if t not in texts:  # two features can share one customer-facing reason
                texts.append(t)
        out.append(texts[:top])
    return out


def scorecard_reasons(model: sc.ScorecardModel, X: pd.DataFrame, top: int = 4) -> list[list[str]]:
    best = sc.points_table(model).groupby("feature")["points"].max()
    pts = sc.applicant_points(model, X)
    loss = best[model.features] - pts[model.features]
    return _top_positive(loss, top)


def shap_reasons(model, X: pd.DataFrame, top: int = 4) -> list[list[str]]:
    values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(values, list):  # older SHAP: one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:  # (n, features, classes)
        values = values[:, :, 1]
    return _top_positive(pd.DataFrame(values, columns=X.columns, index=X.index), top)
