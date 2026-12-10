import pydantic
import pytest

from scorecraft.serving.applicant import DEMO_FEATURES, Applicant, to_features

BASE = {
    "age_years": 40,
    "employed_years": 8,
    "income": 200_000,
    "credit_amount": 500_000,
    "annuity": 25_000,
    "goods_price": 450_000,
    "education": "Higher education",
    "income_type": "Working",
    "contract_type": "Cash loans",
    "region_rating": 2,
    "external_score": 0.55,
    "bureau_active_loans": 2,
    "bureau_debt_ratio": 0.4,
    "prev_refused_share": 0.0,
    "late_payment_share": 0.05,
}


def test_to_features_keys_and_ratios():
    f = to_features(Applicant(**BASE))
    assert set(f) == set(DEMO_FEATURES)
    assert f["CREDIT_INCOME_RATIO"] == 2.5
    assert f["ANNUITY_INCOME_RATIO"] == 0.125
    assert f["CREDIT_TERM"] == 0.05
    assert f["CREDIT_GOODS_RATIO"] == pytest.approx(1.1111, 1e-4)
    assert f["HAS_BUREAU"] == 1 and f["BUR_N_ACTIVE"] == 2
    assert f["HAS_PREV"] == 1
    assert f["NAME_INCOME_TYPE"] == "Working"
    assert f["FLAG_EMPLOYED_ANOM"] == 0


def test_no_history_defaults():
    a = Applicant(
        **{
            **BASE,
            "bureau_active_loans": None,
            "bureau_debt_ratio": None,
            "prev_refused_share": None,
            "late_payment_share": None,
        }
    )
    f = to_features(a)
    assert f["HAS_BUREAU"] == 0
    assert f["BUR_N_ACTIVE"] == 0
    assert f["BUR_DEBT_CREDIT_RATIO"] is None
    assert f["HAS_PREV"] == 0
    assert f["PREV_REFUSED_SHARE"] is None


def test_not_employed_sets_flag():
    f = to_features(Applicant(**{**BASE, "employed_years": None, "income_type": "Pensioner"}))
    assert f["FLAG_EMPLOYED_ANOM"] == 1
    assert f["EMPLOYED_YEARS"] is None


def test_missing_goods_price_gives_null_ratio():
    f = to_features(Applicant(**{**BASE, "goods_price": None}))
    assert f["CREDIT_GOODS_RATIO"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"income": 0},
        {"age_years": 15},
        {"annuity": 600_000},
        {"income_type": "Businessman"},
        {"employed_years": 40, "age_years": 30},
        {"foo": 1},
    ],
)
def test_invalid_input_rejected(change):
    with pytest.raises(pydantic.ValidationError):
        Applicant(**{**BASE, **change})


def test_field_features_cover_schema():
    from scorecraft.serving.applicant import FIELD_FEATURES

    assert set(FIELD_FEATURES) == set(Applicant.model_fields)
    assert set().union(*FIELD_FEATURES.values()) == set(DEMO_FEATURES)


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"annuity": 600_000}, "annuity"),
        ({"employed_years": 40, "age_years": 30}, "employed_years"),
        ({"employed_years": None, "income_type": "Working"}, "income_type"),
        ({"bureau_active_loans": None, "bureau_debt_ratio": 0.4}, "bureau_debt_ratio"),
        ({"prev_refused_share": None, "late_payment_share": 0.1}, "late_payment_share"),
    ],
)
def test_cross_field_errors_point_at_the_field(change, field):
    with pytest.raises(pydantic.ValidationError) as e:
        Applicant(**{**BASE, **change})
    assert any(err["loc"] == (field,) for err in e.value.errors())


def test_not_employed_allowed_for_pensioners():
    a = Applicant(**{**BASE, "employed_years": None, "income_type": "Pensioner"})
    assert to_features(a)["FLAG_EMPLOYED_ANOM"] == 1


@pytest.mark.parametrize("change", [{"age_years": "40"}, {"region_rating": True}])
def test_no_lax_type_coercion(change):
    with pytest.raises(pydantic.ValidationError):
        Applicant(**{**BASE, **change})


def test_integer_accepted_for_float_fields():
    assert Applicant(**{**BASE, "income": 200000}).income == 200000
