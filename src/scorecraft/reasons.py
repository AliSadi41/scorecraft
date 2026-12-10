"""Customer-facing text for each model feature (no heavy imports: used by serving)."""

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


# Reason shown when the applicant's value is missing (or a category the model never saw):
# the adverse text ("High outstanding debt ...") would state a fact the applicant never gave.
MISSING_REASON_TEXT: dict[str, str] = {
    "EXT_SOURCE_MEAN": "No external credit score available",
    "EXT_SOURCE_1": "No external credit score available (source 1)",
    "EXT_SOURCE_2": "No external credit score available (source 2)",
    "EXT_SOURCE_3": "No external credit score available (source 3)",
    "EMPLOYED_YEARS": "Employment details not available",
    "DAYS_EMPLOYED": "Employment details not available",
    "CREDIT_GOODS_RATIO": "No goods price given",
    "AMT_GOODS_PRICE": "No goods price given",
    "BUR_DEBT_CREDIT_RATIO": "No credit bureau debt information",
    "BUR_DAYS_LAST_CREDIT": "No credit bureau history",
    "PREV_REFUSED_SHARE": "No previous applications",
    "PREV_MEAN_APP_CREDIT_RATIO": "No previous applications",
    "INST_SHARE_LATE": "No instalment payment history",
    "CC_MEAN_UTILIZATION": "No credit card history",
    "OCCUPATION_TYPE": "Occupation not stated",
    "ORGANIZATION_TYPE": "Employer sector not stated",
    "NAME_EDUCATION_TYPE": "Education level not stated",
    "NAME_INCOME_TYPE": "Income type not stated",
}


def missing_reason_text(feature: str) -> str:
    return MISSING_REASON_TEXT.get(feature, f"Information not available: {reason_text(feature)}")
