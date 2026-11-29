import numpy as np
import pandas as pd

import cleaning
from features import FEATURES, hard_clean, load_raw, prepare_features, vehicle_key


def raw_rows(**over):
    base = dict(price_value_JOD=12000, make="Toyota", model="Camry", year="2018", mileage_km=104999,
                mileage_text="100,000 - 109,999", body_type="Sedan", condition="Used", transmission="Automatic",
                fuel_type="Hybrid", engine_type="Hybrid", color="White", interior_color="Black", seats="5",
                city="Amman", feat_insurance="Compulsory Insurance", feat_carcustoms="With Customs",
                feat_license="Licensed", feat_paintcondition="Original Paint",
                feat_body_condition="Excellent with no defects", feat_battery_capacity=None,
                feat_battery_range=None, collection_year=2024)
    base.update(over)
    return base


def test_hard_clean_rules():
    raw = pd.DataFrame([
        raw_rows(),
        raw_rows(condition="New"),                       # new car
        raw_rows(year="Older than 1970"),                # unparseable year
        raw_rows(price_value_JOD=None),                  # missing price
        raw_rows(price_value_JOD=300),                   # below the 500 JOD floor
        raw_rows(make=None),                             # empty scraper row
        raw_rows(mileage_km=None, mileage_text="200,000"),
    ])
    clean, log = hard_clean(raw)
    assert len(clean) == 2
    assert log["new cars"] == 1 and log["missing price"] == 1
    plus = clean[clean["mileage_200k_plus"] == 1].iloc[0]
    assert plus["mileage"] == 230_000                    # 200,000+ bucket gets a stand-in value
    assert clean["model"].iloc[0] == "toyota camry"      # names normalised and made unique per make


def test_prepare_features_fills_missing_categories():
    df = prepare_features(pd.DataFrame([{"make": "Kia", "model": "Rio", "year": 2015, "mileage": 90000}]))
    assert set(FEATURES) <= set(df.columns)
    assert df.loc[0, "city"] == "Unknown" and df.loc[0, "collection_year"] == 2024
    assert df.loc[0, "mileage_200k_plus"] == 0


def test_rule_flag_catches_placeholders_only():
    df = pd.DataFrame({"year": [2023, 2023, 2010, 2016], "price": [1000, 15000, 1000, 2999]})
    assert cleaning.rule_flags(df).tolist() == [True, False, False, True]


def test_judge_needs_both_models_and_enough_ads_for_high_side():
    price = np.array([1000, 1000, 100000, 100000, 100000])
    a = np.array([10000, 10000, 10000, 10000, 10000])
    b = np.array([10000, 1500, 10000, 10000, 40000])
    counts = np.array([50, 50, 50, 3, 50])
    low, high = cleaning._judge(price, a, b, counts)
    assert low.tolist() == [True, False, False, False, False]      # 2nd: models disagree
    assert high.tolist() == [False, False, True, False, False]     # 4th: rare model, 5th: disagree


def test_vehicle_key_is_deterministic():
    clean, _ = hard_clean(pd.DataFrame([raw_rows(), raw_rows(city="Irbid", price_value_JOD=12500)]))
    k = vehicle_key(clean)
    assert k.iloc[0] == k.iloc[1]                      # same car reposted in another city
    assert (vehicle_key(clean) == k).all()


def test_real_dataset_loads():
    clean, log = hard_clean(load_raw())
    assert log["raw rows"] == 10_921
    assert clean["price"].between(500, 250_000).all()
    assert clean[FEATURES].notna().all().all() or clean["seats"].isna().any()
