"""Loading, cleaning and feature preparation shared by training and prediction."""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "jucars_2024.csv"
MODEL_PATH = PROJECT_DIR / "models" / "price_model.joblib"
RESULTS_DIR = PROJECT_DIR / "results"

TARGET = "price"
COLLECTION_YEAR = 2024          # JUCars-2024 was scraped during 2024
MIN_YEAR, MAX_YEAR = 1980, 2025
MIN_PRICE, MAX_PRICE = 500, 250_000
MILEAGE_200K_PLUS = 230_000     # stand-in value for the open-ended "200,000+" bucket
UNKNOWN = "Unknown"

# Columns renamed from the raw file to the names used in this project.
RENAME = {
    "price_value_JOD": TARGET,
    "mileage_km": "mileage",
    "feat_insurance": "insurance",
    "feat_carcustoms": "customs",
    "feat_license": "license",
    "feat_paintcondition": "paint",
    "feat_body_condition": "body_condition",
    "feat_battery_capacity": "battery_capacity",
    "feat_battery_range": "battery_range",
}

NUMERIC = ["year", "mileage", "seats"]
CATEGORICAL = [
    "make", "model", "body_type", "transmission", "fuel_type", "city",
    "insurance", "customs", "license", "paint", "body_condition",
    "battery_capacity", "battery_range", "color",
]
HIGH_CARDINALITY = ["make", "model"]     # target-encoded for tree models
# collection_year lets several scrapes (2024, 2026, ...) be combined: age is measured from the
# year the ad was collected, and the models can learn a market-level shift between years.
FEATURES = NUMERIC + ["mileage_200k_plus", "collection_year"] + CATEGORICAL

# Shortened labels for long raw values so the CLI is easier to type.
BODY_CONDITION_SHORT = {
    "Excellent with no defects": "Excellent",
    "Good (body only has minor blemishes)": "Good",
    "Fair (body needs work)": "Fair",
    "Poor (severe body damages)": "Poor",
}


def load_raw(path=DATA_PATH, collection_year=COLLECTION_YEAR):
    raw = pd.read_csv(path, low_memory=False)
    if "collection_year" not in raw:
        raw["collection_year"] = collection_year
    return raw


def hard_clean(raw):
    """Apply rule-based cleaning. Returns the cleaned frame and a log of removals."""
    log = {"raw rows": len(raw)}
    df = raw.rename(columns=RENAME)

    df = df.dropna(subset=["make"])                              # 636 fully empty scraper rows
    log["empty scraper rows"] = log["raw rows"] - len(df)

    n = len(df)
    df = df[df["condition"].eq("Used")]
    log["new cars"] = n - len(df)

    n = len(df)
    df = df.drop_duplicates()
    log["exact duplicates"] = n - len(df)

    df = df.copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")      # drops "Older than 1970"
    df["seats"] = pd.to_numeric(df["seats"], errors="coerce")
    n = len(df)
    df = df[df[TARGET].notna()]
    log["missing price"] = n - len(df)

    n = len(df)
    df = df[df["year"].between(MIN_YEAR, MAX_YEAR)]
    log[f"year outside {MIN_YEAR}-{MAX_YEAR}"] = n - len(df)

    n = len(df)
    df = df[df[TARGET].between(MIN_PRICE, MAX_PRICE)]
    log[f"price outside {MIN_PRICE:,}-{MAX_PRICE:,} JOD"] = n - len(df)

    df = prepare_features(df)
    df[TARGET] = df[TARGET].astype(float)
    # Training data only: default mileages on older cars become typical mileage (see clean_mileage).
    age = (df["collection_year"] - df["year"]).clip(lower=0)
    df["mileage"], df["mileage_200k_plus"] = clean_mileage(df["mileage"], df["mileage_200k_plus"], age,
                                                           fix_implausible=True)
    log["after rule-based cleaning"] = len(df)
    return df.reset_index(drop=True), log


def prepare_features(df):
    """Turn raw-ish columns into model inputs. Used for training rows and CLI input."""
    df = df.copy()
    # The source stores 200,000+ km as text with no number.
    plus = df.get("mileage_text", pd.Series(index=df.index, dtype="object")).eq("200,000")
    if "mileage_200k_plus" in df:
        plus = plus | df["mileage_200k_plus"].astype(bool)
    df["mileage_200k_plus"] = plus.astype(int)
    df["mileage"] = pd.to_numeric(df["mileage"], errors="coerce")
    df.loc[plus & df["mileage"].isna(), "mileage"] = MILEAGE_200K_PLUS
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype(float)
    df["seats"] = pd.to_numeric(df.get("seats"), errors="coerce").astype(float)
    if "collection_year" not in df:
        df["collection_year"] = COLLECTION_YEAR
    df["collection_year"] = pd.to_numeric(df["collection_year"]).astype(float)

    if "body_condition" in df:
        df["body_condition"] = df["body_condition"].replace(BODY_CONDITION_SHORT)
    for col in CATEGORICAL:
        if col not in df:
            df[col] = UNKNOWN
        df[col] = (
            df[col].astype("string").str.strip().replace("", pd.NA)
            .fillna(UNKNOWN).astype(str)
        )
    # Lower-case names so "CLA-CLass" and "CLA-Class" match.
    for col in ["make", "model"]:
        df[col] = df[col].str.replace(r"\s+", " ", regex=True).str.lower()
    # Model names repeat across makes ("Other"), so make the key unique.
    df["model"] = df["make"] + " " + df["model"]
    return df


def log_ratio(price, predicted):
    return np.abs(np.log(price) - np.log(predicted))


# --------------------------------------------------------------------------- engineered features
# Everything below is computed from the raw input columns *inside* the saved model pipeline
# (see models.py), so training and prediction can never disagree about how a feature is made.

AGE_BINS = [-1, 1, 3, 5, 8, 12, 18, 200]


BAND_KM = 10_000            # the data records mileage as 10,000 km bands, stored as the band's top
MIN_KM_PER_YEAR = 2_500     # less than this on a car 4+ years old is almost always a default value
MIN_AGE_CHECKED = 4
TYPICAL_KM_PER_YEAR = 14_000  # median of plausible ads in JUCars-2024


def clean_mileage(mileage, plus, age, fix_implausible=False):
    """Put any mileage on the same footing as the training data. Row-wise, so no leakage.

    1. Snap to the dataset's encoding: a 10,000 km band, stored as its top (0 -> 9,999,
       85,000 -> 89,999). The model never saw an exact 0, so a raw 0 would make it extrapolate.
    2. Training data only (fix_implausible=True, applied in hard_clean): treat an implausibly low
       reading on an older car as unknown and use the typical mileage for its age. In the ads,
       "0-9,999 km" on a 10-year-old car is a seller leaving the field at its first option (median
       ask 3,300 JOD); learning from it made low mileage look cheap. A mileage a user types in is
       taken as true, so a genuinely low-mileage car gets the premium the model learned.
    """
    km = mileage.astype(float).copy()
    plus = plus.astype(int).copy()
    under = (plus == 0) & (km < 200_000)
    km[under] = np.floor(km[under] / BAND_KM) * BAND_KM + (BAND_KM - 1)
    if not fix_implausible:
        return km, plus
    implausible = (age >= MIN_AGE_CHECKED) & (plus == 0) & (km < MIN_KM_PER_YEAR * age)
    typical = TYPICAL_KM_PER_YEAR * (age + 0.5)
    km[implausible] = np.where(typical[implausible] >= 200_000, MILEAGE_200K_PLUS,
                               np.floor(typical[implausible] / BAND_KM) * BAND_KM + (BAND_KM - 1))
    plus[implausible] = (typical[implausible] >= 200_000).astype(int)
    return km, plus


def add_features(df):
    """Derived columns used by the v2 models. Pure function of each row, so no leakage."""
    d = df.copy()
    collected = d["collection_year"].astype(float) if "collection_year" in d else COLLECTION_YEAR
    d["age"] = (collected - d["year"].astype(float)).clip(lower=0)
    km, plus = clean_mileage(d["mileage"], d["mileage_200k_plus"], d["age"])
    d["mileage"], d["mileage_200k_plus"] = km, plus
    d["log_km"] = np.log1p(km)
    d["km_per_year"] = km / (d["age"] + 0.5)
    d["age_x_logkm"] = d["age"] * d["log_km"]
    agebin = pd.cut(d["age"], AGE_BINS, labels=False).astype("Int64").astype(str)
    d["make_fuel"] = d["make"] + "|" + d["fuel_type"]
    d["model_fuel"] = d["model"] + "|" + d["fuel_type"]
    d["fuel_agebin"] = d["fuel_type"] + "|" + agebin
    return d


def vehicle_key(df):
    """Signature of one physical car. Identical signatures are treated as reposts of the same
    ad, and are always kept on the same side of every train/test split."""
    cols = ["make", "model", "year", "mileage_text", "body_type", "transmission", "fuel_type",
            "color", "seats", "paint", "body_condition"]
    return pd.util.hash_pandas_object(df[cols].astype(str), index=False).astype("int64")
