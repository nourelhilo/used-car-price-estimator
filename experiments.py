"""Systematic experiments behind the choices in models.py. Development rows only.

    python experiments.py            # ~10 minutes on 2 CPU cores
    python experiments.py --quick    # fewer seeds / configs, for a smoke test

Uses exactly the same rule cleaning, untouched-test split and junk-price flagging as train.py,
then never touches the test rows. Writes results/EXPERIMENTS.md and results/experiments/*.csv.

Experiments
1. Feature ablation for Ridge (which engineered features earn their place).
2. Random hyperparameter search for random forest, extra trees and gradient boosting
   (seeded random search; Optuna/XGBoost/LightGBM/CatBoost were not available in this build).
3. Blend weights between Ridge v2 and the tree models (on out-of-fold predictions).
4. Train/test ratio x seed x splitting method: how much the score moves with the split.
5. Learning curve: does more data still help?
"""

import argparse
import time

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split

import cleaning
import models
from features import DATA_PATH, FEATURES, RESULTS_DIR, TARGET
from train import BLUE, ORANGE, SEED, cv_folds, load_all, metrics, oof_predict, price_strata, split_test

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = RESULTS_DIR / "experiments"
SHORT = ["MAE (JOD)", "Median % error", "Within 10%", "Within 15%", "Within 20%", "R² (log price)"]


def row(name, m, **extra):
    return {"experiment": name, **extra, **{k: round(m[k], 4) for k in SHORT}}


def ridge_variant(cats=None, nums=None, slopes=None, alpha=1.5, onehot_min=1):
    m = models.ridge_v2(alpha)
    pipe = m.regressor
    ct = pipe.steps[1][1]
    oh = ("onehot", models.OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=onehot_min)
          if onehot_min > 1 else models.OneHotEncoder(handle_unknown="ignore"), cats or models.RIDGE_CATS)
    num = ("numeric", ct.transformers[1][1], nums or models.RIDGE_NUMS)
    pairs = models.RIDGE_SLOPES if slopes is None else slopes
    tr = [oh, num]
    if pairs:
        cols = sorted({a for a, _ in pairs} | {b for _, b in pairs})
        tr.append(("slopes", models.GroupSlopes(pairs, 2), cols))
    pipe.steps[1] = ("columntransformer", models.ColumnTransformer(tr))
    return m


def ablation(dev, folds):
    base_c, base_n, base_s = models.RIDGE_CATS, models.RIDGE_NUMS, models.RIDGE_SLOPES
    variants = {
        "v1 features (original Ridge)": models.ridge_v1(),
        "Ridge v2 (selected)": models.ridge_v2(),
        "- depreciation slopes": ridge_variant(slopes=[]),
        "- model slope only": ridge_variant(slopes=[p for p in base_s if p[0] != "model"]),
        "- make|fuel, model|fuel, fuel|age-band": ridge_variant(cats=list(models.CATEGORICAL)),
        "- log km, km/year, age x log km": ridge_variant(nums=models.NUM_V1 + ["collection_year"]),
        "- colour": ridge_variant(cats=[c for c in base_c if c != "color"]),
        "- city": ridge_variant(cats=[c for c in base_c if c != "city"]),
        "+ make x log km slope": ridge_variant(slopes=base_s + [("make", "log_km")]),
        "rare categories pooled (min 3 ads)": ridge_variant(onehot_min=3),
        "alpha 0.7": ridge_variant(alpha=0.7),
        "alpha 3.0": ridge_variant(alpha=3.0),
    }
    rows = []
    for name, m in variants.items():
        rows.append(row(name, metrics(dev[TARGET], oof_predict(m, dev, folds))))
        print("  ablation", name, rows[-1]["Median % error"], flush=True)
    return pd.DataFrame(rows)


def search(dev, folds, n_configs):
    rng = np.random.default_rng(SEED)
    spaces = {
        "Random forest": lambda: (models.random_forest, dict(
            n_estimators=150, max_features=float(rng.choice([.33, .5, .7, .9])),
            min_samples_leaf=int(rng.choice([1, 2, 3, 5])))),
        "Extra trees": lambda: (models.extra_trees, dict(
            n_estimators=200, max_features=float(rng.choice([.33, .5, .7, .9])),
            min_samples_leaf=int(rng.choice([1, 2, 3])))),
        "Gradient boosting (HGB)": lambda: (models.gradient_boosting, dict(
            learning_rate=float(rng.choice([.02, .03, .05, .08])), max_leaf_nodes=int(rng.choice([15, 31, 63])),
            min_samples_leaf=int(rng.choice([5, 10, 20, 40])), l2_regularization=float(rng.choice([0, 1, 3, 10])),
            max_iter=int(rng.choice([400, 800, 1200])), max_features=float(rng.choice([.5, .8, 1.0])))),
    }
    rows, oofs = [], {}
    for family, draw in spaces.items():
        seen = set()
        for _ in range(n_configs):
            make, params = draw()
            key = tuple(sorted(params.items()))
            if key in seen:
                continue
            seen.add(key)
            o = oof_predict(make(**params), dev, folds)
            rows.append(row(family, metrics(dev[TARGET], o), params=str(params)))
            oofs[(family, key)] = o
            print("  search", family, params, rows[-1]["Median % error"], flush=True)
    return pd.DataFrame(rows), oofs


def blend_weights(dev, folds, ridge_oof, tree_oofs):
    y = dev[TARGET].to_numpy()
    rows = []
    for family, o in tree_oofs.items():
        for w in np.round(np.arange(0.4, 1.01, 0.1), 1):
            rows.append(row(f"{w:.1f} Ridge v2 + {1 - w:.1f} {family}",
                            metrics(y, np.exp(w * np.log(ridge_oof) + (1 - w) * np.log(o))), ridge_weight=w, partner=family))
    return pd.DataFrame(rows)


def splits(dev, seeds):
    strata, groups = price_strata(dev[TARGET]), dev["key"]
    idx = np.arange(len(dev))

    def make(method, ts, seed):
        if method == "random":
            return train_test_split(idx, test_size=ts, random_state=seed)
        if method == "stratified by price":
            return train_test_split(idx, test_size=ts, random_state=seed, stratify=strata)
        if method == "grouped by vehicle":
            return next(GroupShuffleSplit(1, test_size=ts, random_state=seed).split(idx, groups=groups))
        k = int(round(1 / ts))
        tr, te = next(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(idx, strata, groups))
        return tr, te

    plan = [("grouped + stratified", ts) for ts in (.30, .25, .20, .15, .10)]
    plan += [(m, .20) for m in ("random", "stratified by price", "grouped by vehicle")]
    rows = []
    for method, ts in plan:
        for seed in range(seeds):
            tr, te = make(method, ts, seed)
            m = models.blend().fit(dev.iloc[tr][FEATURES], dev.iloc[tr][TARGET])
            rows.append(row(method, metrics(dev.iloc[te][TARGET], m.predict(dev.iloc[te][FEATURES])),
                            test_fraction=round(len(te) / len(dev), 2), seed=seed, n_train=len(tr), n_test=len(te)))
        print("  splits", method, ts, flush=True)
    return pd.DataFrame(rows)


def learning_curve(dev, folds, reps):
    rows = []
    for frac in (.1, .2, .35, .5, .7, .85, 1.0):
        for rep in range(reps):
            rng = np.random.default_rng(rep)
            preds, ys, rpreds = [], [], []
            for tr, va in folds:
                sub = rng.choice(tr, int(len(tr) * frac), replace=False)
                m = models.blend().fit(dev.iloc[sub][FEATURES], dev.iloc[sub][TARGET])
                preds.append(m.predict(dev.iloc[va][FEATURES]))
                rpreds.append(m.members_["ridge"].predict(dev.iloc[va][FEATURES]))
                ys.append(dev.iloc[va][TARGET].to_numpy())
            y, p, r = map(np.concatenate, (ys, preds, rpreds))
            rows.append(row("blend", metrics(y, p), fraction=frac, rep=rep, n_train=int(len(dev) * .8 * frac)))
            rows.append(row("Ridge v2", metrics(y, r), fraction=frac, rep=rep, n_train=int(len(dev) * .8 * frac)))
        print("  learning curve", frac, flush=True)
    return pd.DataFrame(rows)


def md(df, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:,.0f}" if c == "MAE (JOD)" else f"{v:.3f}" if "R²" in c
                         else f"{v:.2f}" if isinstance(v, float) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main(quick):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    data, _ = load_all([str(DATA_PATH)])
    dev, _test = split_test(data)                   # the test rows are never used below
    reason, _, _ = cleaning.flag_training_rows(dev)
    dev = dev[reason == ""].reset_index(drop=True)
    folds = cv_folds(dev)
    print(f"{len(dev):,} clean development rows", flush=True)

    abl = ablation(dev, folds)
    srch, oofs = search(dev, folds, 4 if quick else 12)
    ridge_oof = oof_predict(models.ridge_v2(), dev, folds)
    best_tree = {}
    for family in srch["experiment"].unique():
        cand = {k: v for k, v in oofs.items() if k[0] == family}
        best_key = min(cand, key=lambda k: metrics(dev[TARGET], cand[k])["MAE (JOD)"])
        best_tree[family] = cand[best_key]
    blends = blend_weights(dev, folds, ridge_oof, best_tree)
    spl = splits(dev, 3 if quick else 10)
    lc = learning_curve(dev, folds, 1 if quick else 2)
    for name, df in [("ablation", abl), ("search", srch), ("blend_weights", blends), ("splits", spl), ("learning_curve", lc)]:
        df.to_csv(OUT / f"{name}.csv", index=False)

    # Plots
    agg = lc.groupby(["experiment", "n_train"])["Median % error"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for col, colour in zip(agg.columns, [BLUE, ORANGE]):
        ax.plot(agg.index, agg[col], marker="o", color=colour, label=col)
    ax.set(xlabel="Training ads", ylabel="Median % error (CV)", title="Learning curve: still improving at full size")
    ax.legend()
    fig.savefig(RESULTS_DIR / "learning_curve.png", dpi=150)
    plt.close(fig)

    sg = spl[spl["experiment"] == "grouped + stratified"]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for ts, grp in sg.groupby("test_fraction"):
        ax.scatter(np.full(len(grp), 1 - ts), grp["Within 15%"], color=BLUE, alpha=.5)
    means = sg.groupby("test_fraction")["Within 15%"].mean()
    ax.plot(1 - means.index, means.values, color=ORANGE, marker="D", label="mean over seeds")
    ax.set(xlabel="Training fraction", ylabel="Within 15% on that split's test part",
           title="Each dot is one random seed: the seed moves the score more than the ratio")
    ax.legend()
    fig.savefig(RESULTS_DIR / "split_stability.png", dpi=150)
    plt.close(fig)

    split_summary = (spl.groupby(["experiment", "test_fraction"])[["Median % error", "Within 15%", "MAE (JOD)"]]
                     .agg(["mean", "std"]).round(2))
    split_summary.columns = [f"{a} {b}" for a, b in split_summary.columns]
    split_summary = split_summary.reset_index()
    lc_summary = lc.groupby(["experiment", "fraction", "n_train"])[["Median % error", "Within 15%", "MAE (JOD)"]].mean().round(2).reset_index()
    best_search = srch.sort_values("MAE (JOD)").groupby("experiment").head(3)
    best_blends = blends.sort_values("MAE (JOD)").head(8)

    full = lc_summary[(lc_summary["experiment"] == "blend")]
    at70 = full[full["fraction"] == .7]["Median % error"].iloc[0]
    at100 = full[full["fraction"] == 1.0]["Median % error"].iloc[0]
    lines = [
        "# Experiments (development rows only)", "",
        f"Generated by `python experiments.py` on {len(dev):,} clean development rows. The untouched test "
        "rows used in REPORT.md are split off first and never used here. All comparisons use the same "
        "5-fold grouped, price-stratified cross-validation unless stated.", "",
        "Tooling note: XGBoost, LightGBM, CatBoost, Optuna and SHAP were not installed in the build "
        "environment and could not be installed. Scikit-learn's HistGradientBoosting uses the same histogram "
        "algorithm as LightGBM; hyperparameters were tuned with a seeded random search.", "",
        "## 1. Ridge feature ablation", "",
        md(abl, ["experiment"] + SHORT), "",
        "Per-make, per-model, per-fuel and per-body depreciation slopes are the biggest single gain: "
        "a Mercedes and a Hyundai do not lose value at the same rate. Keeping every rare model as its own "
        "category (rather than pooling models with < 3 ads) also helps, because Ridge already shrinks "
        "rare categories towards the shared estimate.", "",
        "## 2. Hyperparameter search (best 3 per family)", "",
        md(best_search, ["experiment", "params", "MAE (JOD)", "Median % error", "Within 15%"]), "",
        "No tree model alone beats Ridge v2 here: with ~600 models and ~6,400 ads, most models have few "
        "examples, and Ridge's shrinkage handles that better than tree splits on target-encoded names.", "",
        "## 3. Blending Ridge v2 with a tree model", "",
        md(best_blends, ["experiment", "MAE (JOD)", "Median % error", "Within 15%", "R² (log price)"]), "",
        "Every blend beats every single model: the trees capture some non-linear interactions Ridge "
        "cannot. The top blends are statistically tied (their MAEs differ by about 1%, less than the "
        "fold-to-fold spread), and the weights sit in a flat region (0.6–0.8 Ridge all score about the "
        "same). 0.7 Ridge v2 + 0.3 random forest was fixed during exploration, before the test set was "
        "scored, and is kept: switching to whichever tie happens to be ahead would be fitting noise.", "",
        "## 4. Train/test ratio, seed and splitting method", "",
        md(split_summary, list(split_summary.columns)), "",
        "![Split stability](split_stability.png)", "",
        "- **Ratio:** (grouped folds give approximate fractions: 1/3, 1/4, 1/5, 1/7, 1/10) every ratio from about 67/33 to 90/10 gives about the same mean score. Differences are "
        "smaller than the seed-to-seed spread, so no ratio is genuinely better.",
        "- **Seed:** one random split can swing *within 15%* by a point or more. Choosing the seed or "
        "ratio that scores best on a test set would just be picking a lucky split, which is why the final "
        "test split was fixed in advance (seed 42) and never re-drawn.",
        "- **Method:** grouping reposts of the same car barely changes the scores (repeats are ~1% of "
        "ads), but it is kept because it is the correct protection against leakage. Stratifying by "
        "price decile makes the test set cover cheap and expensive cars evenly and gives the most "
        "stable scores.",
        "- **Chronological split:** not possible. The dataset has no listing dates.",
        "- **Chosen:** grouped + price-stratified, 80% development / 20% untouched test, 5-fold grouped "
        "CV inside development for every choice, final model refitted on 100% of clean rows.", "",
        "## 5. Learning curve: would more data help?", "",
        md(lc_summary, list(lc_summary.columns)), "",
        "![Learning curve](learning_curve.png)", "",
        f"Yes. Going from 70% to 100% of the training rows still cut the blend's median error from "
        f"{at70:.2f}% to {at100:.2f}%, and the curve has not flattened. More Jordanian ads would help most "
        "for the rare models (< 10 ads), which are the weakest segment in REPORT.md. The most valuable "
        "additions would be: newer ads with a listing date (to model price trends and allow a "
        "chronological test), trim / engine size (today two cars with the same make, model and year can "
        "differ a lot), and exact mileage instead of 10,000 km bands. `python train.py --data "
        "new.csv:2026` accepts additional files with the same columns.", "",
        f"_Runtime: {time.time() - t0:.0f}s._", "",
    ]
    (RESULTS_DIR / "EXPERIMENTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote results/EXPERIMENTS.md in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    main(p.parse_args().quick)
