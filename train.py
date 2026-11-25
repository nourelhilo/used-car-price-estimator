"""Clean JUCars-2024, compare models, evaluate once on an untouched test set, save the model.

    python train.py                               # data/jucars_2024.csv
    python train.py --data new_scrape.csv:2026    # add more data; ":YEAR" = year it was collected

Order of operations (each step only sees what it is allowed to see):

1. Rule-based cleaning of every file (features.hard_clean).
2. The untouched test set (20%) is split off FIRST: grouped so reposts of one car stay on one
   side, stratified by price decile so it covers cheap and expensive cars alike. Fixed seed 42,
   chosen before any result was seen (experiments.py shows why the ratio and seed don't matter).
3. Junk prices are flagged on the training rows (cleaning.py). The flaggers are then fitted on
   the clean training rows and applied to the test rows, which never influence them.
4. Every candidate model is scored with 5-fold grouped cross-validation on the training rows.
   The model with the lowest CV MAE is selected. The test set plays no part in this.
5. The selected model and the original v1 pipeline are each scored once on the test set.
6. Price ranges are calibrated per reliability level on out-of-fold errors (split-conformal),
   then checked on the test set.
7. The selected model is refitted on all clean rows and saved with everything predict.py needs.
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedGroupKFold

import cleaning
import models
from features import (
    CATEGORICAL, COLLECTION_YEAR, DATA_PATH, FEATURES, MODEL_PATH, RESULTS_DIR, TARGET,
    hard_clean, load_raw, vehicle_key,
)
from reliability import LEVELS, Catalogue, conformal_bands

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
TEST_FOLDS = 5            # 1 of 5 grouped, stratified folds = 20% untouched test set
CV_FOLDS = 5
COVERAGE = 0.80           # price range target: 80% of real asks inside
MODEL_VERSION = "2.0.0"
BLUE, ORANGE, GREY = "#1f6f8b", "#e07b39", "#9aa3a8"


# --------------------------------------------------------------------------- metrics

def metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    ok = y > 0                                     # percentage errors only for valid prices
    ape = np.abs(pred[ok] - y[ok]) / y[ok]
    return {
        "MAE (JOD)": float(np.mean(np.abs(pred - y))),
        "RMSE (JOD)": float(np.sqrt(np.mean((pred - y) ** 2))),
        "Median abs. error (JOD)": float(np.median(np.abs(pred - y))),
        "MAPE": float(np.mean(ape) * 100),
        "Median % error": float(np.median(ape) * 100),
        "R² (price)": float(r2_score(y, pred)),
        "R² (log price)": float(r2_score(np.log(y[ok]), np.log(np.clip(pred[ok], 1, None)))),
        "Within 5%": float(np.mean(ape <= .05) * 100),
        "Within 10%": float(np.mean(ape <= .10) * 100),
        "Within 15%": float(np.mean(ape <= .15) * 100),
        "Within 20%": float(np.mean(ape <= .20) * 100),
    }


METRIC_COLS = list(metrics([1, 2], [1, 2]))


def fmt(v, col):
    if "JOD" in col:
        return f"{v:,.0f}"
    if "R²" in col:
        return f"{v:.3f}"
    return f"{v:.1f}%"


def table(rows, cols=METRIC_COLS, first="Model"):
    out = ["| " + " | ".join([first] + cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, m in rows.items():
        out.append(f"| {name} | " + " | ".join(fmt(m[c], c) for c in cols) + " |")
    return "\n".join(out)


# --------------------------------------------------------------------------- data

def load_all(specs):
    frames, logs = [], {}
    for spec in specs:
        path, _, year = str(spec).partition(":")
        raw = load_raw(Path(path), int(year) if year else COLLECTION_YEAR)
        clean, log = hard_clean(raw)
        frames.append(clean)
        logs[Path(path).name] = log
    data = pd.concat(frames, ignore_index=True)
    data["key"] = vehicle_key(data)
    return data, logs


def price_strata(y):
    return pd.qcut(np.log(y), 10, labels=False, duplicates="drop")


def split_test(df):
    folds = StratifiedGroupKFold(TEST_FOLDS, shuffle=True, random_state=SEED)
    dev_idx, test_idx = next(folds.split(df, price_strata(df[TARGET]), df["key"]))
    return df.iloc[dev_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def cv_folds(df):
    return list(StratifiedGroupKFold(CV_FOLDS, shuffle=True, random_state=SEED)
                .split(df, price_strata(df[TARGET]), df["key"]))


def oof_predict(model, df, folds):
    oof = np.zeros(len(df))
    for tr, va in folds:
        fitted = clone(model).fit(df.iloc[tr][FEATURES], df.iloc[tr][TARGET])
        oof[va] = fitted.predict(df.iloc[va][FEATURES])
    return oof


# --------------------------------------------------------------------------- plots

def save(fig, name):
    fig.savefig(RESULTS_DIR / name, dpi=150)
    plt.close(fig)


def plot_pred_vs_actual(y, pred):
    fig, ax = plt.subplots(figsize=(6.5, 6), layout="constrained")
    ax.scatter(y, pred, s=8, alpha=.3, color=BLUE, edgecolors="none")
    lo, hi = min(y.min(), pred.min()), max(y.max(), pred.max())
    ax.plot([lo, hi], [lo, hi], "--", color="#333", lw=1, label="Perfect prediction")
    ax.set(xscale="log", yscale="log", xlabel="Actual asking price (JOD)", ylabel="Predicted (JOD)",
           title="Untouched test set: predicted vs actual")
    ax.legend()
    save(fig, "predicted_vs_actual.png")


def plot_residuals(y, pred):
    r = np.log(y / pred)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.hist(np.clip(r, -1, 1), bins=80, color=BLUE)
    ax.axvline(0, color="#333", lw=1)
    ax.set(xlabel="log(actual / predicted)   (0.1 ≈ 10% under-predicted; clipped at ±1)",
           ylabel="Test listings", title="Residual distribution (test set)")
    save(fig, "residuals.png")


def plot_bar(series, counts, name, title, xlabel):
    fig, ax = plt.subplots(figsize=(8, max(3.2, .38 * len(series) + 1)), layout="constrained")
    labels = [f"{k} (n={counts[k]})" for k in series.index]
    bars = ax.barh(labels[::-1], series.values[::-1], color=BLUE)
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in series.values[::-1]], padding=3)
    ax.set(xlabel=xlabel, title=title)
    ax.margins(x=.15)
    save(fig, name)


def plot_model_comparison(cv):
    names = [n for n in cv if n != "Median baseline"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, col in zip(axes, ["Median % error", "Within 15%"]):
        vals = [cv[n][col] for n in names]
        bars = ax.barh(names[::-1], vals[::-1], color=[ORANGE if n == names[-1] else BLUE for n in names][::-1])
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in vals[::-1]], padding=3)
        ax.set(title=f"{col} (5-fold grouped CV)")
        ax.margins(x=.18)
    save(fig, "model_comparison.png")


def plot_importance(imp):
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    ax.barh(imp.index, imp.values, color=BLUE)
    ax.set(xlabel="Increase in test MAE when the input is shuffled (JOD)",
           title="Which inputs the model relies on (permutation importance)")
    save(fig, "feature_importance.png")


# --------------------------------------------------------------------------- segments

def segment_table(frame, by, min_n=15):
    g = frame.groupby(by, observed=True)
    out = pd.DataFrame({
        "n": g.size(),
        "Median % error": g["ape"].median() * 100,
        "Within 15%": g["ape"].apply(lambda s: (s <= .15).mean() * 100),
        "MAE (JOD)": g["abs_err"].mean(),
        "Median bias": g["log_res"].median().apply(lambda v: (np.exp(v) - 1) * 100),
    })
    return out[out["n"] >= min_n]


def md_segment(df, first):
    head = f"| {first} | n | Median % error | Within 15% | MAE (JOD) | Median bias |"
    lines = [head, "|---|---:|---:|---:|---:|---:|"]
    for k, r in df.iterrows():
        lines.append(f"| {k} | {int(r['n'])} | {r['Median % error']:.1f}% | {r['Within 15%']:.1f}% | "
                     f"{r['MAE (JOD)']:,.0f} | {r['Median bias']:+.1f}% |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- main

def train(specs):
    t0 = time.time()
    RESULTS_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    data, logs = load_all(specs)
    print(f"Rule-based cleaning kept {len(data):,} rows", flush=True)

    # 2) Untouched test set, before anything is learned from the data.
    dev, test = split_test(data)
    print(f"Split: {len(dev):,} development / {len(test):,} untouched test", flush=True)

    # 3) Junk prices: judged on dev out-of-fold; test judged by dev-only flaggers.
    print("Flagging placeholder and down-payment prices...", flush=True)
    dev_reason, est_a, est_b = cleaning.flag_training_rows(dev)
    dev_clean = dev[dev_reason == ""].reset_index(drop=True)
    flagger = cleaning.Flagger().fit(dev_clean)
    test_reason = flagger.reasons(test)
    test_clean = test[test_reason == ""].reset_index(drop=True)
    print(f"Flagged {(dev_reason != '').sum():,} dev rows and {(test_reason != '').sum():,} test rows", flush=True)

    # 4) Model selection on dev only.
    folds = cv_folds(dev_clean)
    cv, train_fit, oof = {}, {}, {}
    for name, model in models.candidates().items():
        t = time.time()
        oof[name] = oof_predict(model, dev_clean, folds)
        cv[name] = metrics(dev_clean[TARGET], oof[name])
        fitted = clone(model).fit(dev_clean[FEATURES], dev_clean[TARGET])
        train_fit[name] = metrics(dev_clean[TARGET], fitted.predict(dev_clean[FEATURES]))
        print(f"  CV {name}: median error {cv[name]['Median % error']:.2f}%, "
              f"MAE {cv[name]['MAE (JOD)']:,.0f} ({time.time() - t:.0f}s)", flush=True)
    best = min((n for n in cv if n != "Median baseline"), key=lambda n: cv[n]["MAE (JOD)"])
    print(f"Selected: {best}", flush=True)

    # 5) One look at the test set: new model, original model on new cleaning, original pipeline.
    final_dev = clone(models.candidates()[best]).fit(dev_clean[FEATURES], dev_clean[TARGET])
    pred_clean = final_dev.predict(test_clean[FEATURES])
    pred_all = final_dev.predict(test[FEATURES])
    v1_new_clean = models.ridge_v1().fit(dev_clean[FEATURES], dev_clean[TARGET])
    v1_flags = cleaning.original_low_side_filter(dev)
    dev_v1 = dev[~v1_flags]
    v1_pipeline = models.ridge_v1().fit(dev_v1[FEATURES], dev_v1[TARGET])
    median_base = models.candidates()["Median baseline"].fit(dev_clean[FEATURES], dev_clean[TARGET])

    test_rows = {
        "Median baseline": metrics(test_clean[TARGET], median_base.predict(test_clean[FEATURES])),
        "Original pipeline (v1 cleaning + v1 Ridge)": metrics(test_clean[TARGET], v1_pipeline.predict(test_clean[FEATURES])),
        "v1 Ridge on the new cleaning": metrics(test_clean[TARGET], v1_new_clean.predict(test_clean[FEATURES])),
        f"Improved: {best}": metrics(test_clean[TARGET], pred_clean),
    }
    test_all_rows = {
        "Original pipeline (v1 cleaning + v1 Ridge)": metrics(test[TARGET], v1_pipeline.predict(test[FEATURES])),
        f"Improved: {best}": metrics(test[TARGET], pred_all),
    }
    # Original pipeline judged by its own filter on the test rows (its original reporting style).
    v1_test_keep = ~cleaning.original_low_side_filter(pd.concat([dev, test], ignore_index=True)).iloc[len(dev):].to_numpy()
    test_rows_v1view = {
        "Original pipeline (v1 cleaning + v1 Ridge)": metrics(test[TARGET][v1_test_keep], v1_pipeline.predict(test[FEATURES][v1_test_keep])),
        f"Improved: {best}": metrics(test[TARGET][v1_test_keep], final_dev.predict(test[FEATURES][v1_test_keep])),
    }
    print(f"Test: median error {test_rows[f'Improved: {best}']['Median % error']:.2f}% vs original "
          f"{test_rows['Original pipeline (v1 cleaning + v1 Ridge)']['Median % error']:.2f}%", flush=True)

    # 6) Reliability levels and conformal ranges (OOF on dev, verified on test).
    oof_levels = pd.Series("", index=dev_clean.index, dtype=object)
    for tr, va in folds:
        cat = Catalogue(dev_clean.iloc[tr])
        oof_levels.iloc[va] = cat.levels(dev_clean.iloc[va]).to_numpy()
    log_res = np.log(dev_clean[TARGET].to_numpy() / oof[best])
    bands = conformal_bands(log_res, oof_levels.to_numpy(), COVERAGE)
    dev_cat = Catalogue(dev_clean)
    test_levels = dev_cat.levels(test_clean)
    lo = pred_clean * np.exp(test_levels.map(lambda l: bands[l][0]))
    hi = pred_clean * np.exp(test_levels.map(lambda l: bands[l][1]))
    inside = (test_clean[TARGET] >= lo) & (test_clean[TARGET] <= hi)
    interval_rows = []
    for level in LEVELS:
        m = test_levels == level
        interval_rows.append({
            "level": level, "cv_n": bands[level][2], "test_n": int(m.sum()),
            "low": np.exp(bands[level][0]) - 1, "high": np.exp(bands[level][1]) - 1,
            "coverage": float(inside[m].mean() * 100) if m.any() else float("nan"),
            "median_error": float((np.abs(pred_clean[m] - test_clean[TARGET][m]) / test_clean[TARGET][m]).median() * 100) if m.any() else float("nan"),
        })
    coverage_all = float(inside.mean() * 100)

    # Browser model: the static Vercel page can only evaluate a linear formula, so it runs Ridge v2
    # alone. It gets its own test score and its own ranges (from its own out-of-fold errors).
    web_name = "Ridge v2 (depreciation slopes)"
    web_dev = clone(models.candidates()[web_name]).fit(dev_clean[FEATURES], dev_clean[TARGET])
    web_pred = web_dev.predict(test_clean[FEATURES])
    web_test = metrics(test_clean[TARGET], web_pred)
    web_bands = conformal_bands(np.log(dev_clean[TARGET].to_numpy() / oof[web_name]), oof_levels.to_numpy(), COVERAGE)
    web_lo = web_pred * np.exp(test_levels.map(lambda l: web_bands[l][0]))
    web_hi = web_pred * np.exp(test_levels.map(lambda l: web_bands[l][1]))
    web_coverage = float(((test_clean[TARGET] >= web_lo) & (test_clean[TARGET] <= web_hi)).mean() * 100)
    test_rows[f"Browser model (static site): {web_name}"] = web_test

    # Segment analysis on the test set.
    seg = test_clean.copy()
    seg["pred"] = pred_clean
    seg["ape"] = np.abs(seg["pred"] - seg[TARGET]) / seg[TARGET]
    seg["abs_err"] = np.abs(seg["pred"] - seg[TARGET])
    seg["log_res"] = np.log(seg[TARGET] / seg["pred"])
    seg["level"] = test_levels.to_numpy()
    seg["price band"] = pd.cut(seg[TARGET], [0, 3000, 6000, 10000, 15000, 25000, 50000, np.inf],
                               labels=["<3k", "3–6k", "6–10k", "10–15k", "15–25k", "25–50k", "50k+"])
    seg["model year"] = pd.cut(seg["year"], [0, 2004, 2009, 2014, 2018, 2021, 2030],
                               labels=["≤2004", "2005–09", "2010–14", "2015–18", "2019–21", "2022+"])
    seg["ads of this model"] = pd.cut(seg["model"].map(dev_clean["model"].value_counts()).fillna(0),
                                      [-1, 9, 49, 119, 1e9], labels=["<10", "10–49", "50–119", "120+"])
    top_makes = seg["make"].value_counts().head(15).index
    segments = {
        "make": segment_table(seg[seg["make"].isin(top_makes)], "make").sort_values("n", ascending=False),
        "price band": segment_table(seg, "price band", 5),
        "model year": segment_table(seg, "model year", 5),
        "fuel": segment_table(seg[seg["fuel_type"] != "Unknown"], "fuel_type"),
        "ads of this model": segment_table(seg, "ads of this model", 5),
        "body": segment_table(seg[seg["body_type"] != "Unknown"], "body_type"),
    }

    print("Permutation importance on the test set...", flush=True)
    perm = permutation_importance(final_dev, test_clean[FEATURES], test_clean[TARGET],
                                  scoring="neg_mean_absolute_error", n_repeats=3, random_state=SEED, n_jobs=1)
    importance = pd.Series(perm.importances_mean, index=FEATURES).drop("collection_year").sort_values(ascending=False)

    # Plots.
    y_te = test_clean[TARGET].to_numpy()
    plot_pred_vs_actual(y_te, pred_clean)
    plot_residuals(y_te, pred_clean)
    plot_model_comparison(cv)
    plot_importance(importance.head(14))
    plot_bar(segments["make"]["Median % error"], segments["make"]["n"], "error_by_make.png",
             "Median % error by make (test set, 15 most common)", "Median % error")
    plot_bar(segments["price band"]["Median % error"], segments["price band"]["n"], "error_by_price.png",
             "Median % error by actual asking price (test set)", "Median % error")
    plot_bar(segments["model year"]["Median % error"], segments["model year"]["n"], "error_by_year.png",
             "Median % error by model year (test set)", "Median % error")

    # Outputs: cleaned and flagged rows.
    flagged = pd.concat([
        dev[dev_reason != ""].assign(reason=dev_reason[dev_reason != ""], comparable_gbm=est_a[dev_reason != ""].round(-1),
                                     comparable_ridge=est_b[dev_reason != ""].round(-1), split="development"),
        test[test_reason != ""].assign(reason=test_reason[test_reason != ""], split="test"),
    ])
    flagged[["split", "reason", "make", "model", "year", "mileage_text", "fuel_type", TARGET,
             "comparable_gbm", "comparable_ridge"]].sort_values(["reason", TARGET]).to_csv(
        RESULTS_DIR / "flagged_listings.csv", index=False)
    all_clean = pd.concat([dev_clean, test_clean], ignore_index=True)
    all_clean.drop(columns=["key"]).to_csv(RESULTS_DIR / "clean_listings.csv", index=False)

    write_report(specs, logs, data, dev, test, dev_reason, test_reason, dev_clean, test_clean, cv, train_fit,
                 best, test_rows, test_all_rows, test_rows_v1view, interval_rows, coverage_all,
                 segments, importance, web_coverage)

    # 7) Refit on every clean row and save.
    print("Refitting the selected model on all clean rows...", flush=True)
    final = clone(models.candidates()[best]).fit(all_clean[FEATURES], all_clean[TARGET])
    catalogue = Catalogue(all_clean)
    bundle = {
        "version": MODEL_VERSION,
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "model": final,
        "model_name": best,
        "features": FEATURES,
        "bands": {k: (v[0], v[1]) for k, v in bands.items()},
        "band": bands["medium"][:2],                      # kept for older callers
        "interval": ((1 - COVERAGE) / 2, 1 - (1 - COVERAGE) / 2),
        "coverage_target": COVERAGE,
        "interval_check": interval_rows,
        "catalogue": catalogue,
        "models_by_make": all_clean.groupby("make")["model"].agg(lambda s: sorted(s.unique())).to_dict(),
        "model_counts": catalogue.model_counts,
        "choices": {c: sorted(all_clean[c].unique()) for c in CATEGORICAL if c not in ("make", "model")},
        "year_range": (int(all_clean["year"].min()), int(all_clean["year"].max())),
        "collection_year": int(all_clean["collection_year"].max()),
        "test_metrics": test_rows[f"Improved: {best}"],
        "baseline_metrics": test_rows["Median baseline"],
        "original_metrics": test_rows["Original pipeline (v1 cleaning + v1 Ridge)"],
        "cv_metrics": cv,
        "n_train": len(all_clean),
        "n_test": len(test_clean),
        "n_flagged": int((dev_reason != "").sum() + (test_reason != "").sum()),
        "n_raw": int(sum(v["raw rows"] for v in logs.values())),
    }
    web_final = clone(models.candidates()[web_name]).fit(all_clean[FEATURES], all_clean[TARGET])
    bundle["web_model"] = {"model": web_final, "name": web_name, "test_metrics": web_test,
                           "bands": {k: (v[0], v[1]) for k, v in web_bands.items()}, "coverage": web_coverage}
    joblib.dump(bundle, MODEL_PATH, compress=3)
    info = {k: bundle[k] for k in ["version", "trained_at", "model_name", "coverage_target", "year_range",
                                   "collection_year", "test_metrics", "original_metrics", "n_train", "n_test",
                                   "n_flagged", "n_raw"]}
    info["bands"] = {k: [round(np.exp(v[0]) - 1, 4), round(np.exp(v[1]) - 1, 4)] for k, v in bundle["bands"].items()}
    (RESULTS_DIR / "model_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {MODEL_PATH.relative_to(MODEL_PATH.parents[1])} in {time.time() - t0:.0f}s")


def write_report(specs, logs, data, dev, test, dev_reason, test_reason, dev_clean, test_clean, cv, train_fit,
                 best, test_rows, test_all_rows, test_rows_v1view, interval_rows, coverage_all, segments, importance,
                 web_coverage):
    new, old = test_rows[f"Improved: {best}"], test_rows["Original pipeline (v1 cleaning + v1 Ridge)"]
    short = ["MAE (JOD)", "Median % error", "Within 15%", "R² (log price)"]
    reasons = pd.concat([dev_reason, test_reason]).value_counts().drop("", errors="ignore")
    log_lines = []
    for name, log in logs.items():
        log_lines += [f"| {name}: {k} | {v:,} |" for k, v in log.items()]
    gap = {n: {"Train MdAPE": train_fit[n]["Median % error"], "CV MdAPE": cv[n]["Median % error"],
               "Train R² (log)": train_fit[n]["R² (log price)"], "CV R² (log)": cv[n]["R² (log price)"]}
           for n in cv if n != "Median baseline"}
    lines = [
        "# DriveMyCar model report", "",
        "Generated by `python train.py`. Every number below is computed by that script; "
        "nothing is typed in by hand. Prices are **advertised asking prices**, not sale prices.", "",
        "## Before and after (untouched test set)", "",
        f"Both pipelines were trained on the same {len(dev):,} development rows (each with its own "
        f"cleaning) and scored once on the same {len(test_clean):,} clean test rows, which no step of "
        "model selection, cleaning or calibration ever saw.", "",
        "| Metric | Original model | Improved model |", "|---|---:|---:|",
        *[f"| {c} | {fmt(old[c], c)} | {fmt(new[c], c)} |" for c in METRIC_COLS], "",
        f"Improved model: **{best}**. 80% price range coverage on the test set: **{coverage_all:.1f}%**.", "",
        "### Where the gain comes from", "",
        table({k: v for k, v in test_rows.items()}, short, "Pipeline (scored on the clean test set)"), "",
        "Row 3 trains the original Ridge on the new cleaning: the difference between rows 2 and 3 "
        "is the cleaning, between rows 3 and 4 the model. The last row is the model the static website "
        "runs in the browser (a linear formula; the forest cannot run there). It was not used for "
        f"any selection; its own calibrated 80% ranges held {web_coverage:.1f}% of test asks.", "",
        "### Robustness checks", "",
        "Scored on **every** rule-cleaned test row, including the ones the flaggers judged to be "
        "placeholders or deposits (so no cleaning decision can flatter the score):", "",
        table(test_all_rows, short, "Pipeline (all test rows)"), "",
        "Scored on the test rows the *original* filter would have kept (the original project's own "
        "reporting basis):", "",
        table(test_rows_v1view, short, "Pipeline (v1-filtered test rows)"), "",
        "## Data cleaning", "",
        "| Step | Rows |", "|---|---:|", *log_lines, "",
        f"After the rule-based steps: {len(data):,} rows, split into {len(dev):,} development and "
        f"{len(test):,} untouched test rows (grouped by vehicle, stratified by price, seed {SEED}).", "",
        "| Flag reason | Rows |", "|---|---:|", *[f"| {k} | {v:,} |" for k, v in reasons.items()], "",
        f"Final: **{len(dev_clean):,}** development and **{len(test_clean):,}** test rows "
        f"({len(dev_clean) + len(test_clean):,} total). Every flagged row and its reason is in "
        "[`flagged_listings.csv`](flagged_listings.csv). See `cleaning.py` for why each rule exists.", "",
        "## Model selection (5-fold grouped CV on the development rows)", "",
        table(cv), "",
        f"Selected **{best}** (lowest CV MAE). Hyperparameters and blend weights come from "
        "`experiments.py` (see [`EXPERIMENTS.md`](EXPERIMENTS.md)), which also only uses development rows.", "",
        "![Model comparison](model_comparison.png)", "",
        "### Training fit vs cross-validation (overfitting check)", "",
        "| Model | Train median % error | CV median % error | Train R² (log) | CV R² (log) |",
        "|---|---:|---:|---:|---:|",
        *[f"| {n} | {g['Train MdAPE']:.1f}% | {g['CV MdAPE']:.1f}% | {g['Train R² (log)']:.3f} | {g['CV R² (log)']:.3f} |"
          for n, g in gap.items()], "",
        "Forests fit their training rows almost perfectly, which is normal for them; only the CV column "
        "says how they do on unseen cars.", "",
        "## Price ranges and reliability", "",
        f"Each estimate gets a reliability level (see `reliability.py`) and an {COVERAGE:.0%} range "
        "calibrated for that level with split-conformal prediction on out-of-fold errors. The test "
        "column checks whether the range holds what it claims on cars it never saw.", "",
        "| Level | CV rows | Test rows | Range | Test coverage | Test median % error |",
        "|---|---:|---:|---|---:|---:|",
        *[f"| {r['level']} | {r['cv_n']:,} | {r['test_n']:,} | {r['low']:+.0%} / {r['high']:+.0%} | "
          f"{r['coverage']:.1f}% | {r['median_error']:.1f}% |" for r in interval_rows], "",
        "![Predicted vs actual](predicted_vs_actual.png)", "",
        "![Residuals](residuals.png)", "",
        "## Where the model is weaker (test set)", "",
        "Median bias > 0 means real asks are above the estimate (the model under-prices that group).", "",
    ]
    for name, df in segments.items():
        lines += [f"### By {name}", "", md_segment(df, name.capitalize()), ""]
    lines += [
        "![By make](error_by_make.png)", "", "![By price](error_by_price.png)", "",
        "![By year](error_by_year.png)", "",
        "## What drives the estimate", "",
        "Permutation importance on the test set: how much MAE rises when one input is shuffled. "
        "This describes the model, not cause and effect in the market.", "",
        "| Input | MAE increase (JOD) |", "|---|---:|",
        *[f"| {f} | {v:,.0f} |" for f, v in importance.items()], "",
        "![Feature importance](feature_importance.png)", "",
        "## Limitations", "",
        "- One snapshot of ads (2024). Prices have moved since, EVs especially. There are no listing "
        "dates, so a chronological split is impossible and the model cannot track trends.",
        "- Asking prices, not transaction prices; sellers often negotiate down.",
        "- Mileage is only known in 10,000 km bands, and everything above 200,000 km is one bucket.",
        "- Trim, engine size, accident and service history, owners and options are not in the data. "
        "Two cars that look identical here can differ a lot in reality, which caps the accuracy.",
        "- Rare models (fewer than 10 ads) and very expensive cars are much less accurate; the "
        "reliability level and the wider range say so for each estimate.",
        "- The cleaning flags removed asks that two models both found implausible. A few genuine "
        "bargains or collector cars can be among them; all are listed for review.", "",
    ]
    (RESULTS_DIR / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", action="append", help="CSV with JUCars-2024 columns, optionally PATH:YEAR")
    args = parser.parse_args()
    train(args.data or [str(DATA_PATH)])
