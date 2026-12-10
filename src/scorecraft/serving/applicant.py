"""A loan application as the demo form and the API receive it, and its model features.

The same ``to_features`` is used to build the synthetic training data, by the API and by
the Streamlit demo, so the features are derived identically at training and serving time.
Definitions follow ``sql/*.sql``. Only stdlib + pydantic: no numpy / pandas.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EDUCATION = (
    "Secondary / secondary special",
    "Higher education",
    "Incomplete higher",
    "Lower secondary",
    "Academic degree",
)
INCOME_TYPES = ("Working", "Commercial associate", "Pensioner", "State servant", "Unemployed")
CONTRACT_TYPES = ("Cash loans", "Revolving loans")

DEMO_FEATURES: tuple[str, ...] = (
    "EXT_SOURCE_MEAN",
    "AGE_YEARS",
    "EMPLOYED_YEARS",
    "FLAG_EMPLOYED_ANOM",
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "CREDIT_GOODS_RATIO",
    "CREDIT_TERM",
    "NAME_EDUCATION_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_CONTRACT_TYPE",
    "REGION_RATING_CLIENT_W_CITY",
    "BUR_N_ACTIVE",
    "HAS_BUREAU",
    "BUR_DEBT_CREDIT_RATIO",
    "PREV_REFUSED_SHARE",
    "HAS_PREV",
    "INST_SHARE_LATE",
)

# Which model features each form field feeds (to tell users which fields a card ignores).
FIELD_FEATURES: dict[str, tuple[str, ...]] = {
    "age_years": ("AGE_YEARS",),
    "employed_years": ("EMPLOYED_YEARS", "FLAG_EMPLOYED_ANOM"),
    "income": ("CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO"),
    "credit_amount": ("CREDIT_INCOME_RATIO", "CREDIT_GOODS_RATIO", "CREDIT_TERM"),
    "annuity": ("ANNUITY_INCOME_RATIO", "CREDIT_TERM"),
    "goods_price": ("CREDIT_GOODS_RATIO",),
    "education": ("NAME_EDUCATION_TYPE",),
    "income_type": ("NAME_INCOME_TYPE",),
    "contract_type": ("NAME_CONTRACT_TYPE",),
    "region_rating": ("REGION_RATING_CLIENT_W_CITY",),
    "external_score": ("EXT_SOURCE_MEAN",),
    "bureau_active_loans": ("BUR_N_ACTIVE", "HAS_BUREAU", "BUR_DEBT_CREDIT_RATIO"),
    "bureau_debt_ratio": ("BUR_DEBT_CREDIT_RATIO",),
    "prev_refused_share": ("PREV_REFUSED_SHARE", "HAS_PREV"),
    "late_payment_share": ("INST_SHARE_LATE",),
}


class Applicant(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    age_years: float = Field(ge=18, le=75, description="Age in years")
    employed_years: float | None = Field(
        None, ge=0, le=60, description="Years in current job; null = not employed / pensioner"
    )
    income: float = Field(gt=0, description="Total annual income")
    credit_amount: float = Field(gt=0, description="Requested credit amount")
    annuity: float = Field(gt=0, description="Loan annuity (regular instalment amount)")
    goods_price: float | None = Field(None, gt=0, description="Price of the goods financed")
    education: Literal[EDUCATION]
    income_type: Literal[INCOME_TYPES]
    contract_type: Literal[CONTRACT_TYPES]
    region_rating: int = Field(ge=1, le=3, description="Region and city rating (1 = best)")
    external_score: float | None = Field(
        None, ge=0, le=1, description="External credit-bureau score (0-1, higher = safer)"
    )
    bureau_active_loans: int | None = Field(
        None, ge=0, le=50, description="Active credits at other lenders; null = no bureau record"
    )
    bureau_debt_ratio: float | None = Field(
        None, ge=0, le=10, description="Outstanding debt / total credit amount at other lenders"
    )
    prev_refused_share: float | None = Field(
        None, ge=0, le=1, description="Share of previous applications refused; null = none"
    )
    late_payment_share: float | None = Field(
        None, ge=0, le=1, description="Share of previous instalments paid late"
    )

    @model_validator(mode="after")
    def _consistent(self) -> "Applicant":
        if self.annuity > self.credit_amount:
            raise ValueError("annuity cannot exceed credit_amount")
        if self.employed_years is not None and self.employed_years > self.age_years - 14:
            raise ValueError("employed_years cannot exceed age_years - 14")
        return self


def to_features(a: Applicant) -> dict[str, float | int | str | None]:
    """Model features of one application, keys exactly ``DEMO_FEATURES``."""
    has_bureau = a.bureau_active_loans is not None
    return {
        "EXT_SOURCE_MEAN": a.external_score,
        "AGE_YEARS": a.age_years,
        "EMPLOYED_YEARS": a.employed_years,
        "FLAG_EMPLOYED_ANOM": int(a.employed_years is None),
        "CREDIT_INCOME_RATIO": a.credit_amount / a.income,
        "ANNUITY_INCOME_RATIO": a.annuity / a.income,
        "CREDIT_GOODS_RATIO": a.credit_amount / a.goods_price if a.goods_price else None,
        "CREDIT_TERM": a.annuity / a.credit_amount,
        "NAME_EDUCATION_TYPE": a.education,
        "NAME_INCOME_TYPE": a.income_type,
        "NAME_CONTRACT_TYPE": a.contract_type,
        "REGION_RATING_CLIENT_W_CITY": a.region_rating,
        "BUR_N_ACTIVE": a.bureau_active_loans if has_bureau else 0,  # count: no record -> 0
        "HAS_BUREAU": int(has_bureau),
        "BUR_DEBT_CREDIT_RATIO": a.bureau_debt_ratio if has_bureau else None,
        "PREV_REFUSED_SHARE": a.prev_refused_share,
        "HAS_PREV": int(a.prev_refused_share is not None),
        "INST_SHARE_LATE": a.late_payment_share,
    }
