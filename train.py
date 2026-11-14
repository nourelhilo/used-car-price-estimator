"""Train and evaluate a Jordanian used-car asking-price estimator."""

import argparse
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import FEATURES, JUCARS_SOURCE, MARKET_2026_SOURCE, MAX_YEAR, MIN_YEAR, MODEL_PATH, PROJECT_DIR

matplotlib.use("Agg")  # Save plots without opening a window.
import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter

SEED = 42
BASELINE = "Median baseline"
TARGET = "price"
REQUIRED = FEATURES + [TARGET]
RESULTS_DIR = PROJECT_DIR / "results"
MIN_PRICE = 1_000
MAX_PRICE = 200_000
SOURCE_BY_HASH = {
    "d0099b330027bbf1c380307c75c72520ef3c4be8784880d0a9845c79e3d00d0a": JUCARS_SOURCE,
    "0e47205f41ed5d1b46baa5dd74f4645893c53230447633726052486abc43d230": MARKET_2026_SOURCE,
}


def normalize_market_export(raw):
    """Turn the published 2026 export into our standard input columns."""
    raw = raw.copy()
    title = raw["model"].astype("string").str.strip()
    split = title.str.extract(r"(?i)^(land rover|great wall|dong feng|mercedes benz|\S+)\s+(.+)$")
    raw["make"] = split[0].replace({"Mercedes-Benz": "Mercedes Benz", "Nita": "Neta"})
    raw["model"] = split[1]
    raw["city"] = raw["location"].astype("string").str.split(",", n=1).str[0]
    raw["price"] = raw["price"].astype("string").str.replace(r"(?i)\s+jod\s*$", "", regex=True)

    # Ranges use their midpoint. Open-ended ranges use their lower bound.
    mileage = raw["mileage"].astype("string").str.strip().str.replace(r"(?i)\s*km$", "", regex=True)
    raw["mileage_text"] = mileage
    numbers = mileage.str.replace(",", "", regex=False).str.extract(r"^\+?(\d+)(?:\s*[-–]\s*(\d+))?$")
    low = pd.to_numeric(numbers[0], errors="coerce")
    high = pd.to_numeric(numbers[1], errors="coerce").fillna(low)
    raw["mileage"] = ((low + high) / 2).where(high >= low)
    return raw


def clean_listings(raw):
    raw = raw.rename(columns=lambda name: name.strip().casefold())
    if "make" not in raw and {"model", "location", "mileage", "price"}.issubset(raw.columns):
        raw = normalize_market_export(raw)
    raw = raw.rename(columns={"mileage_km": "mileage", "price_value_jod": TARGET})
    missing = sorted(set(REQUIRED) - set(raw.columns))
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(missing)}")
    used = raw
    if "condition" in raw:
        used = raw.loc[raw["condition"].astype("string").str.strip().str.casefold().eq("used")]
    cars = used[REQUIRED].copy()
    cars["city"] = used.get("city", pd.Series(pd.NA, index=used.index, dtype="string"))
    cars["mileage_text"] = used.get("mileage_text", pd.Series(pd.NA, index=used.index, dtype="string"))
    cars["city"] = cars["city"].astype("string").str.strip().replace("", pd.NA)
    cars["mileage_text"] = cars["mileage_text"].astype("string").str.strip()
    if "listing_date" in used:
        cars["listing_date"] = pd.to_datetime(used["listing_date"], format="%Y-%m-%d", errors="coerce")

    for column in ["make", "model"]:
        cars[column] = (
            cars[column].astype("string").str.normalize("NFKC").str.casefold()
            .str.replace(r"\s+", " ", regex=True).str.strip()
            .replace(["", "unknown", "n/a", "none", "nan", "null", "-"], pd.NA)
        )
    for column in ["year", "mileage", TARGET]:
        values = cars[column].astype("string").str.strip()
        if column != "year":
            values = values.str.replace(",", "", regex=False)
        cars[column] = pd.to_numeric(values, errors="coerce").astype(float)

    # The source has a standalone "200,000" category with a blank numeric value.
    exact_mileage = cars["mileage_text"].str.fullmatch(r"\d+|\d{1,3}(,\d{3})+")
    reported = cars["mileage_text"].where(exact_mileage).str.replace(",", "", regex=False)
    cars["mileage"] = cars["mileage"].fillna(pd.to_numeric(reported, errors="coerce"))
    valid = (
        cars[["make", "model"]].notna().all(axis=1)
        & cars["year"].between(MIN_YEAR, MAX_YEAR)
        & (cars["year"] % 1 == 0)
        & cars["mileage"].between(0, float("inf"), inclusive="left")
        & cars[TARGET].between(0, float("inf"), inclusive="neither")
    )
    valid_cars = cars.loc[valid]
    # Repeated JOD 1,000 ads include recent luxury cars. Million-dinar outliers
    # also appear in the source. Use a fixed range to limit placeholder prices.
    priced = valid_cars.loc[valid_cars[TARGET].between(MIN_PRICE, MAX_PRICE, inclusive="right")]
    clean = priced.drop_duplicates(subset=REQUIRED).reset_index(drop=True)
    removed = {
        "condition": len(raw) - len(used),
        "invalid": len(used) - len(valid_cars),
        "price": len(valid_cars) - len(priced),
        "duplicate": len(priced) - len(clean),
    }
    return clean, removed


def candidate_pipelines():
    preprocessing = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), ["make", "model"]),
        ("numbers", StandardScaler(), ["year", "mileage"]),
    ])
    models = {
        BASELINE: DummyRegressor(strategy="median"),
        "Ridge regression": Ridge(alpha=1.0, solver="lsqr"),
        "Random forest": RandomForestRegressor(
            n_estimators=48, max_depth=16, min_samples_leaf=4,
            random_state=SEED, n_jobs=4,
        ),
    }
    return {name: make_pipeline(clone(preprocessing), model) for name, model in models.items()}


def errors_by_mileage(mileage, actual, predicted):
    errors = pd.DataFrame({"mileage": mileage, "error": abs(actual - predicted)})
    errors["band"] = pd.cut(
        errors["mileage"], bins=[0, 50_000, 100_000, 150_000, 200_000, float("inf")],
        labels=["0–49,999", "50,000–99,999", "100,000–149,999", "150,000–199,999", "200,000+"],
        right=False,
    )
    return errors.groupby("band", observed=True)["error"].agg(count="size", mae="mean")


def save_plots(actual, predicted, mileage_errors, model_name):
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())
    ax.scatter(actual, predicted, s=9, alpha=0.22, color="#176b76", edgecolors="none")
    ax.plot([low, high], [low, high], "--", color="#343a40", label="Perfect prediction")
    ax.set(xlabel="Actual asking price (JOD)", ylabel="Predicted asking price (JOD)",
           title=f"Predicted vs. actual · {model_name}", xlim=(low, high), ylim=(low, high))
    ax.xaxis.set_major_formatter(EngFormatter(sep=""))
    ax.yaxis.set_major_formatter(EngFormatter(sep=""))
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    fig.savefig(RESULTS_DIR / "predicted_vs_actual.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    labels = [f"{band}\n(n={row['count']:,.0f})" for band, row in mileage_errors.iterrows()]
    bars = ax.bar(labels, mileage_errors["mae"], color="#176b76")
    ax.bar_label(bars, labels=[f"{mae:,.0f}" for mae in mileage_errors["mae"]], padding=4)
    ax.set(xlabel="Mileage (km)", ylabel="Mean absolute error (JOD)",
           title=f"Held-out error by mileage · {model_name}")
    ax.margins(y=0.18)
    fig.savefig(RESULTS_DIR / "errors_by_mileage.png", dpi=160)
    plt.close(fig)


def train(data_path):
    raw = pd.read_csv(data_path, low_memory=False)
    cars, removed = clean_listings(raw)
    print(f"Kept {len(cars):,} of {len(raw):,} rows after cleaning.", flush=True)
    if len(cars) < 20:
        raise ValueError("At least 20 valid, distinct listings are needed for this project.")

    with data_path.open("rb") as source_file:
        source = SOURCE_BY_HASH.get(file_digest(source_file, "sha256").hexdigest())
    if source is None:
        period = "Listing dates are unavailable."
        if "listing_date" in cars:
            dates = cars["listing_date"].dropna()
            if not dates.empty:
                period = f"Dated ads span {dates.min():%d %b %Y} to {dates.max():%d %b %Y}."
        source = {"name": "Local Jordan listing CSV", "url": None, "period": period}

    X_train, X_test, y_train, y_test = train_test_split(
        cars[FEATURES], cars[TARGET], test_size=0.2, random_state=SEED,
    )
    candidates = candidate_pipelines()
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_mae = {}
    for name, pipeline in candidates.items():
        print(f"Cross-validating {name}...", flush=True)
        scores = -cross_val_score(
            pipeline, X_train, y_train, cv=folds, scoring="neg_mean_absolute_error",
            error_score="raise",
        )
        cv_mae[name] = scores.mean()
    selected = min(cv_mae, key=cv_mae.get)

    # Cross-validation uses temporary fits. Refit only the two test contenders.
    metrics = {}
    for name in dict.fromkeys([BASELINE, selected]):
        fitted = candidates[name].fit(X_train, y_train)
        predicted = fitted.predict(X_test)
        metrics[name] = (
            mean_absolute_error(y_test, predicted),
            root_mean_squared_error(y_test, predicted),
            r2_score(y_test, predicted),
        )

    # The last fit and prediction belong to the selected model.
    mileage_errors = errors_by_mileage(X_test["mileage"], y_test, predicted)
    RESULTS_DIR.mkdir(exist_ok=True)
    save_plots(y_test, predicted, mileage_errors, selected)

    baseline_mae = metrics[BASELINE][0]
    difference = baseline_mae - metrics[selected][0]
    comparison = "The selected model did not improve on the median baseline."
    if difference > 0:
        comparison = f"The selected model reduced test MAE by JOD {difference:,.2f} ({difference / baseline_mae:.1%})."
    elif difference < 0:
        comparison += f" Its MAE was JOD {abs(difference):,.2f} higher."

    lines = [
        "# DriveMyCar Jordan results", "",
        f"{source['name']} · {source['period']}", "",
        f"Loaded **{len(raw):,}** listings and kept **{len(cars):,}** across **{cars['make'].nunique()}** makes.",
        f"Cleaning removed **{removed['condition']:,}** without a used label, **{removed['invalid']:,}**",
        f"for invalid or missing fields, **{removed['price']:,}** outside the price range, and",
        f"**{removed['duplicate']:,}** duplicates. The split used **{len(X_train):,}** training",
        f"and **{len(X_test):,}** held-out listings.", "",
        "## Five-fold cross-validation on the training set", "",
        "| Model | Mean MAE (JOD) |", "|---|---:|",
    ]
    lines += [f"| {name} | {mae:,.2f} |" for name, mae in cv_mae.items()]
    lines += [
        "", f"Selected **{selected}** by lowest mean validation MAE.", "",
        "## Held-out test set", "",
        f"The baseline predicted JOD {y_train.median():,.2f} for every car.", "",
        "| Model | MAE (JOD) | RMSE (JOD) | R² |", "|---|---:|---:|---:|",
    ]
    lines += [
        f"| {name} | {mae:,.2f} | {rmse:,.2f} | {r2:.3f} |"
        for name, (mae, rmse, r2) in metrics.items()
    ]
    lines += [
        "", comparison, "",
        "![Predicted versus actual asking prices](predicted_vs_actual.png)", "",
        "## Held-out errors by mileage", "",
        "| Mileage (km) | Listings | MAE (JOD) |", "|---|---:|---:|",
    ]
    lines += [
        f"| {band} | {int(row['count']):,} | {row['mae']:,.2f} |"
        for band, row in mileage_errors.iterrows()
    ]
    supported = mileage_errors[mileage_errors["count"] >= 30]
    if len(supported) >= 2 and supported["mae"].nunique() > 1:
        highest = supported["mae"].idxmax()
        lowest = supported["mae"].idxmin()
        lines += [
            "", "Among bands with at least 30 test listings, the largest average error",
            f"was at **{highest} km** (JOD {supported.loc[highest, 'mae']:,.2f}).",
            f"The smallest was at **{lowest} km** (JOD {supported.loc[lowest, 'mae']:,.2f}).",
            "The bands may contain different mixes of makes and price levels.", "",
        ]
    lines += ["", "![Test MAE by mileage band](errors_by_mileage.png)", ""]
    (RESULTS_DIR / "results.md").write_text("\n".join(lines), encoding="utf-8")

    # Save the exact fitted pipeline and training-only metadata for the form.
    bundle = {
        "pipeline": fitted,
        "model_name": selected,
        "models_by_make": X_train.groupby("make")["model"].agg(lambda s: sorted(s.unique())).to_dict(),
        "ranges": {col: (X_train[col].min(), X_train[col].max()) for col in ["year", "mileage"]},
        "default_year": int(X_train["year"].median()),
        "listings": cars,
        "source": source,
    }
    with TemporaryDirectory(dir=PROJECT_DIR) as temp_dir:
        temp_model = Path(temp_dir) / MODEL_PATH.name
        joblib.dump(bundle, temp_model, compress=3)
        temp_model.replace(MODEL_PATH)
    print(f"{comparison}\nResults: {RESULTS_DIR}\nSaved pipeline: {MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to a Jordan listings CSV")
    args = parser.parse_args()
    try:
        train(args.data)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Training stopped: {exc}\n")
