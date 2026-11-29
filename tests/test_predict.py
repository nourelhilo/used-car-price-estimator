import numpy as np
import pandas as pd
import pytest

import predict
from features import FEATURES, RESULTS_DIR
from reliability import Catalogue, conformal_bands


def test_bundle_has_everything(bundle):
    for key in ["model", "bands", "catalogue", "models_by_make", "choices", "test_metrics", "version"]:
        assert key in bundle
    assert set(bundle["bands"]) == {"high", "medium", "low"}
    lo, hi = bundle["bands"]["low"]
    assert lo < 0 < hi


def test_estimate_basic(bundle):
    r = predict.estimate(bundle, "toyota", "toyota prius", 2018, 85000)
    assert 5_000 < r["price"] < 25_000
    assert r["low"] < r["price"] < r["high"]
    assert r["reliability"] == "high"


def test_prediction_matches_model_when_every_detail_is_given(bundle):
    """Train/predict consistency: the estimate path equals calling the saved model directly."""
    ad = pd.read_csv(RESULTS_DIR / "clean_listings.csv").iloc[[0]]
    details = {c: ad[c].iloc[0] for c, _ in predict.OPTIONAL.values()}
    r = predict.estimate(bundle, ad["make"].iloc[0], ad["model"].iloc[0], int(ad["year"].iloc[0]),
                         float(ad["mileage"].iloc[0]), bool(ad["mileage_200k_plus"].iloc[0]),
                         ad["seats"].iloc[0], details)
    direct = bundle["model"].predict(ad[FEATURES].assign(collection_year=float(bundle["collection_year"])))[0]
    assert r["price"] == pytest.approx(direct, rel=1e-9)


def test_rare_or_out_of_range_inputs_are_marked_low(bundle):
    r = predict.estimate(bundle, "toyota", "toyota prius", 1975, 85000)
    assert r["reliability"] == "low"
    rare = min(bundle["model_counts"], key=bundle["model_counts"].get)
    make = rare.split()[0] if rare.split()[0] in bundle["models_by_make"] else next(
        m for m, v in bundle["models_by_make"].items() if rare in v)
    year = bundle["catalogue"].year_min[rare]
    assert predict.estimate(bundle, make, rare, int(year), 100000)["reliability"] == "low"


def test_invalid_inputs_raise(bundle):
    with pytest.raises(ValueError):
        predict.estimate(bundle, "toyota", "toyota prius", 2018, -5)
    with pytest.raises(ValueError):
        predict.price_check({"price": 1, "low": 1, "high": 2}, 0)


def test_explanation_adds_up(bundle):
    ex = predict.explain(bundle, "kia", "kia sportage", 2019, 90000)
    total = ex["reference_price"] * np.prod([1 + c["percent"] / 100 for c in ex["contributions"]])
    assert total == pytest.approx(ex["explained_price"], rel=1e-6)
    assert {c["group"] for c in ex["contributions"]} == set(predict.EXPLAIN_GROUPS)
    year = next(c for c in ex["contributions"] if c["group"] == "Model year")
    old = predict.explain(bundle, "kia", "kia sportage", 2008, 90000)
    old_year = next(c for c in old["contributions"] if c["group"] == "Model year")
    assert old_year["percent"] < year["percent"]                     # older car, lower year effect


def test_price_check_verdicts():
    r = {"price": 10000, "low": 8000, "high": 12000}
    assert predict.price_check(r, 7000)["verdict"].startswith("below")
    assert predict.price_check(r, 10500)["verdict"].startswith("within")
    assert predict.price_check(r, 13000)["verdict"].startswith("above")


def test_comparables_are_real_ads(bundle):
    ads = predict.comparable_ads("toyota prius", 2018, 85000, 5)
    listings = pd.read_csv(RESULTS_DIR / "clean_listings.csv")
    prius = set(listings.loc[listings["model"] == "toyota prius", "price"])
    assert len(ads) == 5 and all(a["advertised_price"] in prius for a in ads)
    assert predict.comparable_ads("no such model", 2018, 1) == []


def test_conformal_bands_reach_target_coverage():
    rng = np.random.default_rng(0)
    res = rng.normal(0, 0.2, 5000)
    lev = np.where(np.arange(5000) % 2, "high", "low")
    bands = conformal_bands(res, lev, 0.8)
    fresh = rng.normal(0, 0.2, 20000)
    lo, hi, _ = bands["high"]
    assert 0.78 < np.mean((fresh >= lo) & (fresh <= hi)) < 0.82


def test_catalogue_levels():
    df = pd.DataFrame({"model": ["a"] * 60 + ["b"] * 12 + ["c"] * 2,
                       "year": [2018.0] * 60 + [2015.0] * 12 + [2010.0] * 2})
    cat = Catalogue(df)
    assert cat.assess("a", 2018)[0] == "high"
    assert cat.assess("b", 2015)[0] == "medium"
    assert cat.assess("c", 2010)[0] == "low"
    assert cat.assess("unseen", 2010)[0] == "low"
    assert cat.assess("a", 2030)[0] != "high"


@pytest.mark.parametrize("make,model,year", [("kia", "kia niro", 2017), ("toyota", "toyota prius", 2018),
                                             ("hyundai", "hyundai elantra", 2023), ("kia", "kia cerato", 2010)])
def test_fewer_km_never_costs_money(bundle, make, model, year):
    """0 km must not be priced below a higher mileage (it once was, by about 15%)."""
    grid = [0, 5000, 20000, 50000, 100000, 150000, 199999]
    web = dict(bundle, model=bundle["web_model"]["model"], bands=bundle["web_model"]["bands"])
    linear = [predict.estimate(web, make, model, year, km)["price"] for km in grid]
    assert all(a >= b - 1e-6 for a, b in zip(linear, linear[1:]))
    blend = [predict.estimate(bundle, make, model, year, km)["price"] for km in grid]
    assert all(a >= b - 1e-6 for a, b in zip(blend, blend[1:]))            # guaranteed by MonotoneInMileage
    assert blend[0] > blend[-1] and linear[0] > linear[-1]


def test_implausible_mileage_is_flagged_in_notes(bundle):
    r = predict.estimate(bundle, "kia", "kia niro", 2017, 0)
    assert any("Very low mileage" in n for n in r["notes"])
