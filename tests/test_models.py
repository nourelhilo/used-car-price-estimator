import numpy as np
import pandas as pd
import pytest

import models
from features import FEATURES, RESULTS_DIR, add_features


@pytest.fixture(scope="module")
def sample():
    df = pd.read_csv(RESULTS_DIR / "clean_listings.csv")
    return df.sample(1500, random_state=0).reset_index(drop=True)


def test_add_features_is_rowwise_and_complete(sample):
    full = add_features(sample)
    part = add_features(sample.iloc[:10])
    assert np.allclose(full["km_per_year"].iloc[:10], part["km_per_year"])
    assert full[["age", "log_km", "km_per_year", "age_x_logkm"]].notna().all().all()
    assert (full["age"] >= 0).all()


@pytest.mark.parametrize("make_model", [models.ridge_v2, models.random_forest, models.blend])
def test_unknown_and_missing_inputs_give_finite_prices(sample, make_model):
    m = make_model().fit(sample[FEATURES], sample["price"])
    odd = sample[FEATURES].iloc[:3].copy()
    odd["make"], odd["model"] = "zzz", "zzz brand-new-model"       # never seen
    odd["city"], odd["color"] = "Atlantis", "Unknown"
    odd["seats"] = np.nan
    p = m.predict(odd)
    assert np.isfinite(p).all() and (p > 0).all()


def test_training_is_reproducible(sample):
    a = models.blend().fit(sample[FEATURES], sample["price"]).predict(sample[FEATURES].iloc[:50])
    b = models.blend().fit(sample[FEATURES], sample["price"]).predict(sample[FEATURES].iloc[:50])
    assert np.allclose(a, b)


def test_blend_is_weighted_geometric_mean(sample):
    m = models.blend().fit(sample[FEATURES], sample["price"])
    x = sample[FEATURES].iloc[:20]
    parts = m.predict_log_parts(x)
    expected = np.exp(0.7 * parts["ridge"] + 0.3 * parts["forest"])
    assert np.allclose(m.predict(x), expected)
