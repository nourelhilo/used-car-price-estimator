"""Clean JUCars-2024, compare models, evaluate on a held-out set and save the final model.

    python train.py                 # uses data/jucars_2024.csv
    python train.py --data my.csv   # any CSV with the JUCars-2024 columns
"""

import argparse
import math

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

from features import (
    CATEGORICAL, COLLECTION_YEAR, DATA_PATH, FEATURES, HIGH_CARDINALITY, MODEL_PATH,
    NUMERIC, RESULTS_DIR, TARGET, hard_clean, load_raw, log_ratio,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
OUTLIER_FACTOR = 3.0      # flag asks below 1/3 of what comparable cars list for
INTERVAL = (0.10, 0.90)   # 80% price range
LOW_CARD = [c for c in CATEGORICAL if c not in HIGH_CARDINALITY]
NUM = NUMERIC + ["mileage_200k_plus"]


# --------------------------------------------------------------------------- models

def tree_preprocessor():
    """Target-encode make/model, ordinal-encode the rest. Order matters for HGB below."""
    return ColumnTransformer([
        ("target", TargetEncoder(target_type="continuous",
                                 cv=KFold(5, shuffle=True, random_state=SEED)), HIGH_CARDINALITY),
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                   encoded_missing_value=np.nan), LOW_CARD),
        ("numeric", "passthrough", NUM),
    ])


def hgb(**kwargs):
    categorical = list(range(len(HIGH_CARDINALITY), len(HIGH_CARDINALITY) + len(LOW_CARD)))
    params = dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=15,
                  l2_regularization=1.0, categorical_features=categorical, random_state=SEED)
    params.update(kwargs)
    return make_pipeline(tree_preprocessor(), HistGradientBoostingRegressor(**params))


def log_target(pipeline):
    """Train on log(price): errors become relative and predictions can never go negative."""
    return TransformedTargetRegressor(pipeline, func=np.log, inverse_func=np.exp)


def candidates():
    ridge_pre = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=3), CATEGORICAL),
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
    ])
    forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5,
                                   n_jobs=-1, random_state=SEED)
    forest_pre = tree_preprocessor()
    forest_pre.set_params(numeric=SimpleImputer(strategy="median"))
    return {
        "Median baseline": DummyRegressor(strategy="median"),
        "Ridge regression (log price)": log_target(make_pipeline(ridge_pre, Ridge(alpha=1.0))),
        "Random forest (log price)": log_target(make_pipeline(forest_pre, forest)),
        "Gradient boosting (log price)": log_target(hgb()),
    }


# --------------------------------------------------------------------------- metrics

def metrics(y, pred):
    ape = np.abs(pred - y) / y
    return {
        "MAE (JOD)": mean_absolute_error(y, pred),
        "Median abs. error (JOD)": float(np.median(np.abs(pred - y))),
        "Median % error": float(np.median(ape)) * 100,
        "Within 15%": float(np.mean(ape <= 0.15)) * 100,
        "R² (log price)": r2_score(np.log(y), np.log(np.clip(pred, 1, None))),
    }


def fmt_table(rows, columns):
    head = "| " + " | ".join(["Model"] + columns) + " |"
    sep = "|---|" + "---:|" * len(columns)
    body = []
    for name, m in rows.items():
        cells = []
        for c in columns:
            v = m[c]
            cells.append(f"{v:,.0f}" if "JOD" in c else f"{v:.3f}" if "R²" in c else f"{v:.1f}%")
        body.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *body])


# --------------------------------------------------------------------------- plots

def plot_pred_vs_actual(y, pred, path):
    fig, ax = plt.subplots(figsize=(6.5, 6), layout="constrained")
    ax.scatter(y, pred, s=8, alpha=0.3, color="#1f6f8b", edgecolors="none")
    lo, hi = min(y.min(), pred.min()), max(y.max(), pred.max())
    ax.plot([lo, hi], [lo, hi], "--", color="#333", lw=1, label="Perfect prediction")
    ax.set(xscale="log", yscale="log", xlabel="Actual asking price (JOD)",
           ylabel="Predicted asking price (JOD)", title="Held-out listings: predicted vs actual")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(importance, path):
    imp = importance.sort_values()
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    ax.barh(imp.index, imp.values, color="#1f6f8b")
    ax.set(xlabel="Increase in test MAE when the feature is shuffled (JOD)",
           title="Which features the model relies on")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_error_by_price(y, pred, path):
    bands = pd.cut(y, [0, 3000, 6000, 10000, 15000, 25000, 50000, np.inf],
                   labels=["<3k", "3–6k", "6–10k", "10–15k", "15–25k", "25–50k", "50k+"])
    pct = (np.abs(pred - y) / y * 100).groupby(bands, observed=True).median()
    counts = bands.value_counts().reindex(pct.index)
    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    bars = ax.bar([f"{b}\n(n={c})" for b, c in counts.items()], pct.values, color="#1f6f8b")
    ax.bar_label(bars, labels=[f"{v:.0f}%" for v in pct.values], padding=3)
    ax.set(xlabel="Actual asking price (JOD)", ylabel="Median % error",
           title="Typical error by price range (held-out listings)")
    ax.margins(y=0.15)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main

def flag_outliers(df):
    """Flag asks far below comparable cars: down payments, instalments and placeholders.

    Each row is judged by a model that never saw it (out-of-fold). The model uses absolute
    error on log price, so it follows the median ask and is not dragged down by the junk it
    is hunting. Two passes: the second re-estimates without the first pass's junk. Only the
    cheap side is flagged; unusually expensive asks were checked by hand and are mostly
    genuine luxury or rare cars.
    """
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    robust = log_target(hgb(loss="absolute_error"))
    limit = -math.log(OUTLIER_FACTOR)

    oof = pd.Series(cross_val_predict(robust, df[FEATURES], df[TARGET], cv=folds), index=df.index)
    flagged = np.log(df[TARGET]) - np.log(oof) < limit
    keep = df.loc[~flagged]
    oof2 = pd.Series(cross_val_predict(robust, keep[FEATURES], keep[TARGET], cv=folds), index=keep.index)
    oof.loc[keep.index] = oof2
    flagged.loc[keep.index] = np.log(keep[TARGET]) - np.log(oof2) < limit
    return flagged, oof, df[TARGET] / oof


def train(data_path):
    RESULTS_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    raw = load_raw(data_path)
    clean, log = hard_clean(raw)
    print(f"Rule-based cleaning kept {len(clean):,} of {len(raw):,} rows", flush=True)

    print("Flagging implausible asking prices (down payments, placeholders)...", flush=True)
    flagged, oof, ratio = flag_outliers(clean)
    out = clean.loc[flagged, ["make", "model", "year", "mileage", "fuel_type", TARGET]].copy()
    out["typical_price"] = oof[flagged].round(-1)
    out["ratio"] = ratio[flagged].round(2)
    out.sort_values("ratio").to_csv(RESULTS_DIR / "flagged_listings.csv", index=False)
    log[f"ask under 1/{OUTLIER_FACTOR:g} of comparable cars (down payments, placeholders)"] = int(flagged.sum())
    data = clean.loc[~flagged].reset_index(drop=True)
    log["final rows"] = len(data)
    data.to_csv(RESULTS_DIR / "clean_listings.csv", index=False)
    print(f"Flagged {flagged.sum():,} rows; {len(data):,} remain", flush=True)

    X, y = data[FEATURES], data[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)

    # 1) Model selection with 5-fold CV on the training split only.
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    cv, oof = {}, {}
    for name, model in candidates().items():
        print(f"Cross-validating {name}...", flush=True)
        oof[name] = cross_val_predict(model, X_tr, y_tr, cv=folds)
        cv[name] = metrics(y_tr.to_numpy(), oof[name])
    best = min((n for n in cv if n != "Median baseline"), key=lambda n: cv[n]["MAE (JOD)"])
    print(f"Selected: {best}", flush=True)

    # 2) One look at the held-out test split.
    fitted = {n: clone(candidates()[n]).fit(X_tr, y_tr) for n in ["Median baseline", best]}
    test = {n: metrics(y_te.to_numpy(), m.predict(X_te)) for n, m in fitted.items()}
    pred_te = fitted[best].predict(X_te)

    # 80% price range: spread of out-of-fold log errors on the training split.
    residuals = np.log(y_tr.to_numpy()) - np.log(oof[best])
    band = np.quantile(residuals, INTERVAL)
    lo, hi = pred_te * np.exp(band[0]), pred_te * np.exp(band[1])
    coverage = float(np.mean((y_te >= lo) & (y_te <= hi))) * 100

    # Permutation importance on the test split.
    print("Computing feature importance...", flush=True)
    perm = permutation_importance(fitted[best], X_te, y_te, scoring="neg_mean_absolute_error",
                                  n_repeats=5, random_state=SEED, n_jobs=-1)
    importance = pd.Series(perm.importances_mean, index=FEATURES).sort_values(ascending=False)

    plot_pred_vs_actual(y_te.to_numpy(), pred_te, RESULTS_DIR / "predicted_vs_actual.png")
    plot_importance(importance.head(12), RESULTS_DIR / "feature_importance.png")
    plot_error_by_price(y_te.reset_index(drop=True), pd.Series(pred_te), RESULTS_DIR / "error_by_price.png")

    write_report(data_path, log, data, X_tr, X_te, cv, best, test, coverage, band, importance)

    # 3) Refit the chosen model and the interval models on all clean rows for use.
    print("Refitting on all clean rows...", flush=True)
    bundle = {
        "model": clone(candidates()[best]).fit(X, y),
        "band": tuple(float(v) for v in band),
        "model_name": best,
        "interval": INTERVAL,
        "features": FEATURES,
        "models_by_make": data.groupby("make")["model"].agg(lambda s: sorted(s.unique())).to_dict(),
        "model_counts": data["model"].value_counts().to_dict(),
        "choices": {c: sorted(data[c].unique()) for c in CATEGORICAL if c not in HIGH_CARDINALITY},
        "year_range": (int(data["year"].min()), int(data["year"].max())),
        "test_metrics": test[best],
        "baseline_metrics": test["Median baseline"],
        "cv_metrics": cv,
        "n_test": len(X_te),
        "n_flagged": int(flagged.sum()),
        "n_raw": len(raw),
        "collection_year": COLLECTION_YEAR,
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"Saved {MODEL_PATH.relative_to(MODEL_PATH.parents[1])}")
    print(f"Test MAE {test[best]['MAE (JOD)']:,.0f} JOD vs baseline "
          f"{test['Median baseline']['MAE (JOD)']:,.0f} JOD")


def write_report(data_path, log, data, X_tr, X_te, cv, best, test, coverage, band, importance):
    cols = ["MAE (JOD)", "Median abs. error (JOD)", "Median % error", "Within 15%", "R² (log price)"]
    base_mae, best_mae = test["Median baseline"]["MAE (JOD)"], test[best]["MAE (JOD)"]
    lines = [
        "# Results: used-car asking prices in Jordan", "",
        f"Data: `{data_path.name}` (JUCars-2024, ads scraped during 2024 from OpenSooq, Dubizzle, "
        "Motory, AutoBeeb and Dooz). Prices are **asking** prices, not sale prices.", "",
        "## Cleaning", "",
        "| Step | Rows |", "|---|---:|",
        *[f"| {k} | {v:,} |" for k, v in log.items()],
        "",
        f"The last filter compares each ad with an out-of-fold estimate (a model that never saw "
        f"that ad). Asks below 1/{OUTLIER_FACTOR:g} of the estimate are almost always down "
        "payments, monthly instalments or placeholder prices such as 1,000 JOD for a 2023 Range "
        "Rover. They are listed in [`flagged_listings.csv`](flagged_listings.csv) for review. "
        "Unusually high asks are kept: spot checks showed they are mostly real luxury or rare cars.", "",
        f"Final data: **{len(data):,}** listings, {data['make'].nunique()} makes, "
        f"{data['model'].nunique()} models. Split: {len(X_tr):,} train / {len(X_te):,} test.", "",
        "## Model selection (5-fold CV on the training split)", "",
        fmt_table(cv, cols), "",
        f"Selected **{best}** (lowest CV MAE).", "",
        "## Held-out test set", "",
        fmt_table(test, cols), "",
        f"The model cuts average error by **{base_mae - best_mae:,.0f} JOD "
        f"({(base_mae - best_mae) / base_mae:.0%})** versus always guessing the median. "
        f"Half of test cars are within **{test[best]['Median % error']:.1f}%** of their asking price.", "",
        f"**Price range.** The estimate comes with an 80% range of "
        f"{np.exp(band[0]) - 1:+.0%} / {np.exp(band[1]) - 1:+.0%}, taken from cross-validated errors "
        f"on the training split. On the test set it contained the actual ask for "
        f"**{coverage:.1f}%** of cars.", "",
        "![Predicted vs actual](predicted_vs_actual.png)", "",
        "![Error by price](error_by_price.png)", "",
        "## What drives the estimate", "",
        "Permutation importance: how much test MAE rises when one feature is shuffled.", "",
        "| Feature | MAE increase (JOD) |", "|---|---:|",
        *[f"| {f} | {v:,.0f} |" for f, v in importance.items()],
        "",
        "![Feature importance](feature_importance.png)", "",
        "## Limitations", "",
        "- One year of ads (2024). Prices in 2025–26 will have moved, especially for EVs.",
        "- Asking prices, not transaction prices; sellers often negotiate down.",
        "- Mileage is only known in 10,000 km bands, and everything above 200,000 km is one bucket.",
        "- Accident history, trim level and options are not in the data.",
        "- The down-payment filter uses a model's idea of a fair price, so it can also remove a few "
        "genuine bargains (for example damaged cars sold cheaply). Test scores exclude those ads.",
        "",
    ]
    (RESULTS_DIR / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=lambda p: __import__("pathlib").Path(p), default=DATA_PATH)
    train(parser.parse_args().data)
