from scorecraft.demo import build_demo_card, features_frame, sample_applicants
from scorecraft.serving.applicant import DEMO_FEATURES, INCOME_TYPES
from scorecraft.serving.card import Card
from tests.fixtures.demo_data import make_demo_splits


def test_sampled_applicants_are_valid_and_varied():
    apps = sample_applicants(2000)
    assert len(apps) == 2000
    assert {a.income_type for a in apps} == set(INCOME_TYPES)
    share_missing = sum(a.external_score is None for a in apps) / len(apps)
    assert 0.0 < share_missing < 0.40
    assert sum(a.bureau_active_loans is None for a in apps) > 0
    assert sum(a.employed_years is None for a in apps) > 0


def test_features_frame_columns_and_dtypes():
    X = features_frame(sample_applicants(200))
    assert list(X.columns) == list(DEMO_FEATURES)
    assert str(X["NAME_INCOME_TYPE"].dtype) == "category"
    assert X["CREDIT_INCOME_RATIO"].dtype == float


def test_sampling_is_reproducible():
    assert sample_applicants(50, seed=3) == sample_applicants(50, seed=3)


def test_build_demo_card_end_to_end():
    card, summary = build_demo_card(make_demo_splits(), n_synthetic=8000)
    assert card["meta"]["trained_on"] == "synthetic"
    assert {f["name"] for f in card["features"]} <= set(DEMO_FEATURES)
    assert summary["demo_gini_test"] > 0.25
    assert abs(summary["teacher_gini_test"] - summary["demo_gini_test"]) < 0.10
    assert 0 < card["cutoff_pd"] < 1
    Card(**{k: card[k] for k in ("version", "scale", "cutoff_pd", "meta", "features")})


def test_student_keeps_the_teacher_characteristics():
    card, summary = build_demo_card(make_demo_splits(), n_synthetic=8000)
    student = {f["name"] for f in card["features"]}
    teacher = set(summary["teacher_features"])
    assert student <= teacher
    assert len(student) >= len(teacher) - 1  # at most one dropped for a wrong sign
