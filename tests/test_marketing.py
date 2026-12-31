import numpy as np
import pandas as pd
import pytest

from src.ab_testing import ABTestAnalyzer, calculate_sample_size
from src.attribution import AttributionModeler, simulate_markov_attribution
from src.segmentation import CustomerSegmentation, create_customer_persona


@pytest.fixture
def ab_samples():
    rng = np.random.default_rng(0)
    return rng.normal(10, 2, 500), rng.normal(11, 2, 500)


def test_ab_analysis_detects_real_difference(ab_samples):
    control, treatment = ab_samples
    result = ABTestAnalyzer().analyze(control, treatment)

    assert result["statistics"]["control"]["n"] == 500
    assert result["t_test"]["significant"]
    assert result["mann_whitney"]["significant"]
    assert result["effect_size"]["interpretation"] in {"small", "medium"}
    low, high = result["confidence_intervals"]["difference_ci"]
    assert low < result["effect_size"]["mean_difference"] < high


def test_ab_analysis_no_difference():
    rng = np.random.default_rng(1)
    sample = rng.normal(5, 1, 300)
    result = ABTestAnalyzer().two_sample_ttest(sample, sample.copy())
    assert not result["significant"]
    assert result["pvalue"] == pytest.approx(1.0)


def test_difference_ci_uses_confidence_level(ab_samples):
    control, treatment = ab_samples
    ci95 = ABTestAnalyzer(0.95).confidence_interval(control, treatment)["difference_ci"]
    ci99 = ABTestAnalyzer(0.99).confidence_interval(control, treatment)["difference_ci"]
    assert ci99[1] - ci99[0] > ci95[1] - ci95[0]


@pytest.mark.parametrize(
    ("d", "label"),
    [(0.1, "negligible"), (0.3, "small"), (-0.6, "medium"), (1.2, "large")],
)
def test_effect_size_interpretation(d, label):
    assert ABTestAnalyzer()._interpret_effect_size(d) == label


def test_sample_size_shrinks_with_bigger_effect():
    small_effect = calculate_sample_size(0.1, 0.05)
    big_effect = calculate_sample_size(0.1, 0.2)
    assert small_effect > big_effect > 0


@pytest.fixture
def journeys():
    return pd.DataFrame(
        {
            "customer_id": [1, 1, 1, 2, 2, 3],
            "channel": ["email", "social", "search", "social", "search", "email"],
            "converted": [1, 1, 1, 1, 1, 0],
        }
    )


def test_first_and_last_touch(journeys):
    modeler = AttributionModeler()
    first = modeler.first_touch_attribution(journeys, "channel", "converted")
    last = modeler.last_touch_attribution(journeys, "channel", "converted")
    assert first.to_dict() == {"email": 1, "social": 1}
    assert last.to_dict() == {"search": 2}


def test_linear_attribution_splits_credit(journeys):
    weights = AttributionModeler().linear_attribution(journeys, "channel", "converted")
    assert weights.sum() == pytest.approx(2.0)
    assert weights["search"] == pytest.approx(1 / 3 + 1 / 2)


def test_position_based_attribution(journeys):
    weights = AttributionModeler().position_based_attribution(
        journeys, "channel", "converted"
    )
    assert weights.sum() == pytest.approx(2.0)
    assert weights["email"] == pytest.approx(0.4)
    assert weights["social"] == pytest.approx(0.2 + 0.5)
    assert weights["search"] == pytest.approx(0.4 + 0.5)


def test_calculate_roi():
    roi = AttributionModeler().calculate_roi(
        {"email": 100.0, "ads": 0.0}, {"email": 5}, 50.0
    )
    email = roi.set_index("channel").loc["email"]
    assert email["revenue"] == 250.0
    assert email["roi"] == pytest.approx(1.5)
    assert roi.set_index("channel").loc["ads", "roi"] == 0


def test_markov_removal_effects(journeys):
    effects = simulate_markov_attribution(journeys, "channel", "converted")
    assert set(effects) == {"email", "social", "search"}
    assert effects["search"] == pytest.approx(0.4)


@pytest.fixture
def transactions():
    rng = np.random.default_rng(0)
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(
        rng.integers(0, 180, 300), unit="D"
    )
    return pd.DataFrame(
        {
            "customer": rng.integers(0, 40, 300),
            "date": dates,
            "amount": rng.uniform(10, 500, 300).round(2),
        }
    )


def test_rfm_and_segmentation(transactions):
    seg = CustomerSegmentation(n_clusters=4)
    rfm = seg.calculate_rfm(transactions, "customer", "date", "amount")

    assert list(rfm.columns) == ["customer", "Recency", "Frequency", "Monetary"]
    assert rfm["Frequency"].sum() == len(transactions)
    assert rfm["Monetary"].sum() == pytest.approx(transactions["amount"].sum())
    assert (rfm["Recency"] >= 0).all()

    segmented = seg.segment_customers(rfm)
    assert segmented["Segment"].nunique() == 4
    assert set(segmented["Segment_Name"]) <= set(seg.segment_labels)

    values = seg.calculate_segment_value(segmented)
    assert sum(values.values()) == pytest.approx(rfm["Monetary"].sum())
    assert len(seg.get_segment_summary(segmented)) == 4


@pytest.mark.parametrize(
    ("data", "strategy"),
    [
        (
            {"Recency": 5, "Frequency": 20, "Monetary": 5000},
            "VIP treatment, exclusive offers",
        ),
        (
            {"Recency": 5, "Frequency": 20, "Monetary": 100},
            "Loyalty rewards, upselling",
        ),
        (
            {"Recency": 90, "Frequency": 1, "Monetary": 100},
            "Win-back campaigns, re-engagement",
        ),
        (
            {"Recency": 5, "Frequency": 1, "Monetary": 100},
            "Nurture with educational content",
        ),
    ],
)
def test_customer_persona(data, strategy):
    assert create_customer_persona(data)["recommended_strategy"] == strategy
