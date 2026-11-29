"""Exploratory analysis of the cleaned JUCars-2024 listings.

Run after train.py (it reads the cleaned listings train.py saves):
    python explore.py
Writes results/EDA.md and the charts it links to.
"""

import matplotlib
import numpy as np
import pandas as pd

from features import COLLECTION_YEAR, RESULTS_DIR, TARGET

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLOR = "#1f6f8b"
ACRONYMS = {"bmw", "byd", "gmc", "mg", "baic", "jac", "gac"}


def nice(name):
    return " ".join(w.upper() if w in ACRONYMS else w.title() for w in name.split())


PALETTE = ["#1f6f8b", "#e07b39", "#4c9f70", "#b5446e", "#7a6fb0", "#c9a227"]


def load_clean():
    path = RESULTS_DIR / "clean_listings.csv"
    if not path.is_file():
        raise SystemExit("Run python train.py first; it writes results/clean_listings.csv.")
    return pd.read_csv(path)


def save(fig, name):
    fig.savefig(RESULTS_DIR / name, dpi=150)
    plt.close(fig)


def main():
    df = load_clean()
    df["age"] = COLLECTION_YEAR - df["year"]
    lines = ["# Exploratory analysis", "",
             f"{len(df):,} cleaned used-car listings from 2024 (after removing placeholder and down-payment prices).", ""]

    # 1. Price distribution
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.hist(df[TARGET], bins=np.logspace(np.log10(500), np.log10(250_000), 50), color=COLOR)
    ax.set(xscale="log", xlabel="Asking price (JOD, log scale)", ylabel="Listings",
           title="Asking prices are heavily right-skewed")
    save(fig, "eda_price_distribution.png")
    q = df[TARGET].quantile([0.1, 0.5, 0.9])
    lines += ["## Prices", "",
              f"Median ask **{q[0.5]:,.0f} JOD**; 80% of cars list between {q[0.1]:,.0f} and "
              f"{q[0.9]:,.0f} JOD. The long right tail is why the models predict log price.", "",
              "![Price distribution](eda_price_distribution.png)", ""]

    # 2. Depreciation curves for the most common models
    top = df["model"].value_counts().head(6).index
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    for colour, model in zip(PALETTE, top):
        sub = df[(df["model"] == model) & df["age"].between(0, 25)]
        curve = sub.groupby("age")[TARGET].median()
        curve = curve[sub.groupby("age").size() >= 5]
        ax.plot(curve.index, curve.values, marker="o", ms=3, color=colour, label=nice(model))
    ax.set(yscale="log", xlabel="Age in 2024 (years)", ylabel="Median ask (JOD, log scale)",
           title="Depreciation of the six most-listed models")
    ax.legend(fontsize=8)
    save(fig, "eda_depreciation.png")
    yearly = np.exp(np.polyfit(df.loc[df["age"].between(1, 20), "age"],
                               np.log(df.loc[df["age"].between(1, 20), TARGET]), 1)[0]) - 1
    lines += ["## Depreciation", "",
              f"Across all cars aged 1–20 years, each extra year of age goes with roughly "
              f"**{-yearly:.0%} lower** asking prices (simple log-linear fit, before accounting for "
              "make and model).", "", "![Depreciation](eda_depreciation.png)", ""]

    # 3. Fuel type
    fuel = df[df["fuel_type"] != "Unknown"].groupby("fuel_type").agg(
        listings=(TARGET, "size"), median_price=(TARGET, "median"), median_year=("year", "median"))
    fuel = fuel.sort_values("median_price")
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    bars = ax.barh(fuel.index, fuel["median_price"], color=COLOR)
    ax.bar_label(bars, labels=[f"{v:,.0f}" for v in fuel["median_price"]], padding=3)
    ax.set(xlabel="Median ask (JOD)", title="Median ask by fuel type")
    ax.margins(x=0.15)
    save(fig, "eda_fuel.png")
    lines += ["## Fuel type", "",
              "| Fuel | Listings | Median ask (JOD) | Median model year |", "|---|---:|---:|---:|",
              *[f"| {f} | {int(r.listings):,} | {r.median_price:,.0f} | {r.median_year:.0f} |"
                for f, r in fuel.iterrows()], "",
              "Electric and plug-in cars are much newer on average, so part of their higher price "
              "is just age. The model separates the two effects.", "",
              "![Fuel](eda_fuel.png)", ""]

    # 4. Condition signals
    order = ["Excellent", "Good", "Fair", "Poor"]
    cond = df[df["body_condition"].isin(order)].groupby("body_condition").agg(
        listings=(TARGET, "size"), median_price=(TARGET, "median"), median_year=("year", "median")
    ).reindex(order)
    customs = df[df["customs"] != "Unknown"].groupby("customs").agg(
        listings=(TARGET, "size"), median_price=(TARGET, "median"), median_year=("year", "median"))
    table = "| {} | Listings | Median ask (JOD) | Median model year |"
    lines += ["## Condition and paperwork", "",
              table.format("Body condition"), "|---|---:|---:|---:|",
              *[f"| {c} | {int(r.listings):,} | {r.median_price:,.0f} | {r.median_year:.0f} |"
                for c, r in cond.iterrows()], "",
              table.format("Customs"), "|---|---:|---:|---:|",
              *[f"| {c} | {int(r.listings):,} | {r.median_price:,.0f} | {r.median_year:.0f} |"
                for c, r in customs.iterrows()], "",
              "Raw medians mislead here: condition and customs status go together with age and car "
              "type, so these tables do not show the effect of the field on its own. The model's "
              "feature importance (see REPORT.md) does, and finds these fields matter far less than "
              "make, model and year.", ""]

    # 5. Market composition
    makes = df["make"].value_counts().head(10)
    lines += ["## Most-listed makes", "", "| Make | Listings |", "|---|---:|",
              *[f"| {nice(m)} | {n:,} |" for m, n in makes.items()], ""]

    (RESULTS_DIR / "EDA.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote results/EDA.md")


if __name__ == "__main__":
    main()
