"""Estimate the asking price of a used car in Jordan.

Examples:
    python predict.py --make toyota --model prius --year 2018 --mileage 85000
    python predict.py --make "mercedes benz" --model e-class --year 2016 --mileage 200k+ \\
                      --fuel Gasoline --body-condition Good --paint "Partially repainted"
    python predict.py --make kia --model sportage --year 2019 --mileage 90k --ask 15500
    python predict.py --list-makes
    python predict.py --list-models kia
"""

import argparse
import difflib
import itertools
import math
import sys
from datetime import date

import joblib
import numpy as np
import pandas as pd

from features import FEATURES, MILEAGE_200K_PLUS, MIN_AGE_CHECKED, MIN_KM_PER_YEAR, MODEL_PATH, RESULTS_DIR, TARGET

# CLI flag -> (feature column, help text)
OPTIONAL = {
    "fuel": ("fuel_type", "Gasoline, Hybrid, Electric, Plug-in - Hybrid, Mild Hybrid, Diesel"),
    "body": ("body_type", "Sedan, SUV, HatchBack, PickUp, Coupe, ..."),
    "transmission": ("transmission", "Automatic or Manual"),
    "city": ("city", "Amman, Zarqa, Irbid, ..."),
    "body_condition": ("body_condition", "Excellent, Good, Fair, Poor"),
    "paint": ("paint", "Original Paint, Partially repainted, Total repaint"),
    "customs": ("customs", "With Customs or Without Customs"),
    "license": ("license", "Licensed or Not Licensed"),
    "insurance": ("insurance", "Compulsory Insurance, Comprehensive Insurance, Not Insured"),
    "battery_capacity": ("battery_capacity", "EVs only, e.g. '50 - 69 kWh'"),
    "battery_range": ("battery_range", "EVs only, e.g. '400 - 499 km'"),
    "color": ("color", "White, Black, Grey, ..."),
}

# Inputs explained together (they only make sense as a unit, e.g. make and model).
EXPLAIN_GROUPS = {
    "Make and model": ["make", "model"],
    "Model year": ["year"],
    "Mileage": ["mileage", "mileage_200k_plus"],
    "Fuel and battery": ["fuel_type", "battery_capacity", "battery_range"],
    "Body, seats and gearbox": ["body_type", "seats", "transmission"],
    "Body and paint condition": ["paint", "body_condition"],
    "Paperwork, city and colour": ["customs", "license", "insurance", "city", "color"],
}

ACRONYMS = {"bmw", "byd", "gmc", "mg", "baic", "jac", "gac", "gt", "gr", "bz"}
POOL_MIN = 10
_LISTINGS = None


def nice(name):
    """'bmw x5 series' -> 'BMW X5 Series' for display."""
    return " ".join(w.upper() if w in ACRONYMS else "-".join(part.capitalize() for part in w.split("-"))
                    for w in name.split())


def load_bundle():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("No trained model found. Run: python train.py")
    bundle = joblib.load(MODEL_PATH)
    if "catalogue" not in bundle:
        raise RuntimeError("models/price_model.joblib is from an older version. Run: python train.py")
    return bundle


def listings():
    global _LISTINGS
    if _LISTINGS is None:
        _LISTINGS = pd.read_csv(RESULTS_DIR / "clean_listings.csv")
    return _LISTINGS


def reference_pool(make, model):
    """Real ads used to fill in details the user did not give.

    The model's own ads; topped up with the same make, then everything, when there are
    fewer than POOL_MIN of them.
    """
    df = listings()
    pool = df[df["model"] == model]
    if len(pool) < POOL_MIN:
        pool = pd.concat([pool, df[(df["make"] == make) & (df["model"] != model)]])
    if len(pool) < POOL_MIN:
        pool = df
    return pool


def car_rows(bundle, make, model, year, mileage, plus=False, seats=None, details=None):
    """The car as model input rows: one per reference ad, with the user's values written over it.

    Details the user leaves out (fuel, condition, city, ...) are not set to "Unknown", which the
    model barely saw in training. They take the mix that is typical for this model instead.
    """
    plus = bool(plus or (mileage is not None and mileage >= 200_000))
    cars = reference_pool(make, model)[FEATURES].copy()
    cars["make"], cars["model"] = make, model
    cars["year"] = float(year)
    cars["mileage"] = float(MILEAGE_200K_PLUS if mileage is None else mileage)
    cars["mileage_200k_plus"] = int(plus)
    cars["collection_year"] = float(bundle["collection_year"])
    if seats is not None:
        cars["seats"] = float(seats)
    for column, value in (details or {}).items():
        if value:
            cars[column] = value
    return cars.reset_index(drop=True)


def _log_predict(bundle, rows, raw=False):
    model = bundle["model"]
    if raw and hasattr(model, "inner_"):
        model = model.inner_          # explanations use the model before the mileage guarantee (faster)
    return np.log(model.predict(rows[FEATURES]))


def estimate(bundle, make, model, year, mileage, plus=False, seats=None, details=None):
    """Price one car. make/model are keys from the bundle, e.g. 'toyota' and 'toyota prius'.

    mileage may be None when only "200,000+ km" is known (plus=True). Returns the estimate,
    the calibrated range for its reliability level, the level with its reasons, and notes.
    """
    if not math.isfinite(float(year)):
        raise ValueError("year must be a number")
    if mileage is not None and (not math.isfinite(float(mileage)) or mileage < 0):
        raise ValueError("mileage must be a non-negative number")
    cars = car_rows(bundle, make, model, year, mileage, plus, seats, details)
    price = float(np.exp(np.mean(_log_predict(bundle, cars))))

    level, reasons = bundle["catalogue"].assess(model, float(year))
    lo_f, hi_f = bundle["bands"][level]
    notes = []
    lo_year, hi_year = bundle["year_range"]
    if not lo_year <= year <= hi_year:
        level = "low"
        lo_f, hi_f = bundle["bands"]["low"]
        notes.append(f"Year is outside all training data ({lo_year}–{hi_year}); treat this as a rough guess.")
    age = bundle["collection_year"] - year
    if mileage is not None and age >= MIN_AGE_CHECKED and mileage < MIN_KM_PER_YEAR * age:
        notes.append(f"Very low mileage for a {int(age)}-year-old car. Few real ads like this exist, so the "
                     "low-mileage premium is extrapolated; check the mileage is genuine.")
    missing = [c for c in ("fuel_type", "body_condition", "paint") if not (details or {}).get(c)]
    if missing:
        notes.append("Not given: " + ", ".join(c.replace("_", " ") for c in missing)
                     + ". The typical mix for this model was assumed.")
    notes.append(f"Advertised-price estimate based on {bundle['collection_year']} listings; "
                 "today's asks and final sale prices may differ.")
    return {
        "price": price, "low": price * math.exp(lo_f), "high": price * math.exp(hi_f),
        "coverage": bundle.get("coverage_target", 0.8),
        "reliability": level, "reliability_reasons": reasons, "notes": notes,
        "model_version": bundle.get("version"), "estimated_on": date.today().isoformat(),
    }


def explain(bundle, make, model, year, mileage, plus=False, seats=None, details=None,
            n_background=30, n_pool=12, seed=0):
    """Exact Shapley values over input groups, computed from the trained model itself.

    The reference point is an average listed car (a fixed random sample of real ads). For each
    of the 2^7 combinations of "this car's value" vs "a reference car's value" per group, the
    model is evaluated; Shapley weights then split the log-price difference between this car
    and the average car fairly across the groups. Contributions add up exactly to the
    estimate. They describe how the model reached its number, not what causes market prices.
    """
    rng = np.random.default_rng(seed)
    car = car_rows(bundle, make, model, year, mileage, plus, seats, details)
    car = car.iloc[rng.choice(len(car), min(n_pool, len(car)), replace=False)].reset_index(drop=True)
    ref = listings()[FEATURES]
    ref = ref.iloc[rng.choice(len(ref), n_background, replace=False)].reset_index(drop=True)
    ref = ref.assign(collection_year=float(bundle["collection_year"]))

    groups = list(EXPLAIN_GROUPS)
    m = len(groups)
    masks = list(itertools.product([0, 1], repeat=m))
    # Pair every car row with every reference row, then build one block per coalition.
    ci = np.repeat(np.arange(len(car)), len(ref))
    ri = np.tile(np.arange(len(ref)), len(car))
    blocks = []
    for mask in masks:
        block = ref.iloc[ri].reset_index(drop=True).copy()
        for on, g in zip(mask, groups):
            if on:
                for col in EXPLAIN_GROUPS[g]:
                    block[col] = car[col].iloc[ci].to_numpy()
        blocks.append(block)
    logp = _log_predict(bundle, pd.concat(blocks, ignore_index=True), raw=True)
    value = dict(zip(masks, logp.reshape(len(masks), -1).mean(axis=1)))

    phi = np.zeros(m)
    for mask, v in value.items():
        s = sum(mask)
        for i in range(m):
            if mask[i]:
                continue
            with_i = mask[:i] + (1,) + mask[i + 1:]
            w = math.factorial(s) * math.factorial(m - s - 1) / math.factorial(m)
            phi[i] += w * (value[with_i] - v)
    base = float(np.exp(value[(0,) * m]))
    parts = sorted(({"group": g, "inputs": EXPLAIN_GROUPS[g], "log_effect": float(p),
                     "percent": float(np.exp(p) - 1) * 100} for g, p in zip(groups, phi)),
                   key=lambda d: -abs(d["log_effect"]))
    return {"reference_price": base, "explained_price": float(np.exp(value[(1,) * m])), "contributions": parts,
            "note": "Shows how the model arrived at its estimate compared with an average listed car. "
                    "It is not a claim about what causes prices in the market."}


def comparable_ads(model, year, mileage, n=8):
    """Real 2024 ads for the same model, closest in year and then mileage. Asking prices."""
    ads = listings()[listings()["model"] == model].copy()
    if ads.empty:
        return []
    ads["year_gap"] = (ads["year"] - year).abs()
    ads["km_gap"] = (ads["mileage"] - (MILEAGE_200K_PLUS if mileage is None else mileage)).abs()
    ads = ads.sort_values(["year_gap", "km_gap"]).head(n)
    return [{"year": int(r.year), "km": "200,000+" if r.mileage_200k_plus else r.mileage_text,
             "fuel": r.fuel_type, "condition": r.body_condition,
             "city": "" if r.city == "Unknown" else r.city, "advertised_price": float(r.price)}
            for r in ads.itertuples()]


def price_check(result, ask):
    """Compare an asking price with the calibrated range."""
    if ask <= 0:
        raise ValueError("asking price must be positive")
    if ask < result["low"]:
        verdict = "below the estimated market range"
    elif ask > result["high"]:
        verdict = "above the estimated market range"
    else:
        verdict = "within the estimated market range"
    return {"ask": ask, "verdict": verdict, "vs_estimate_percent": (ask / result["price"] - 1) * 100}


def match(value, options, what):
    """Case-insensitive exact match, then a close-match suggestion."""
    lookup = {o.lower(): o for o in options}
    if value.lower() in lookup:
        return lookup[value.lower()]
    close = difflib.get_close_matches(value.lower(), list(lookup), n=3, cutoff=0.6)
    hint = f" Did you mean: {', '.join(lookup[c] for c in close)}?" if close else ""
    sys.exit(f"Unknown {what} '{value}'.{hint}")


def parse_mileage(text):
    text = text.lower().replace(",", "").replace("km", "").strip()
    if text in {"200k+", "200000+", "+200000"}:
        return None, True
    try:
        value = float(text[:-1]) * 1000 if text.endswith("k") else float(text)
    except ValueError:
        sys.exit(f"Could not read mileage '{text}'. Use e.g. 85000, 85k or 200k+.")
    if value < 0:
        sys.exit("Mileage cannot be negative.")
    return value, value >= 200_000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--make")
    parser.add_argument("--model", help="model name without the make, e.g. 'camry'")
    parser.add_argument("--year", type=int)
    parser.add_argument("--mileage", help="kilometres, e.g. 85000, 85k or 200k+")
    parser.add_argument("--seats", type=int)
    for flag, (_, helptext) in OPTIONAL.items():
        parser.add_argument(f"--{flag.replace('_', '-')}", dest=flag, help=helptext)
    parser.add_argument("--ask", type=float, help="an asking price (JOD) to compare with the estimate")
    parser.add_argument("--no-explain", action="store_true", help="skip the explanation (faster)")
    parser.add_argument("--list-makes", action="store_true")
    parser.add_argument("--list-models", metavar="MAKE")
    args = parser.parse_args()

    try:
        bundle = load_bundle()
    except (FileNotFoundError, RuntimeError) as exc:
        sys.exit(str(exc))
    by_make = bundle["models_by_make"]

    if args.list_makes:
        print("\n".join(sorted(by_make)))
        return
    if args.list_models:
        make = match(args.list_models, by_make, "make")
        for m in by_make[make]:
            print(f"{m[len(make) + 1:]:<30} {bundle['model_counts'][m]:>4} ads")
        return
    if not all([args.make, args.model, args.year, args.mileage]):
        parser.error("--make, --model, --year and --mileage are required")

    make = match(args.make, by_make, "make")
    short = {m[len(make) + 1:]: m for m in by_make[make]}
    model = short[match(args.model, short, f"{make} model")]
    mileage, plus = parse_mileage(args.mileage)

    details = {}
    for flag, (column, _) in OPTIONAL.items():
        value = getattr(args, flag)
        if value:
            details[column] = match(value, bundle["choices"][column], column.replace("_", " "))
    result = estimate(bundle, make, model, args.year, mileage, plus, args.seats, details)

    def jod(x):
        return f"{round(x, -2):,.0f} JOD"

    km = "200,000+" if mileage is None else f"{mileage:,.0f}"
    print(f"\n{args.year} {nice(model)} · {km} km")
    print(f"  Estimated asking price: {jod(result['price'])}")
    print(f"  Likely range ({result['coverage']:.0%}):     {jod(result['low'])} – {jod(result['high'])}")
    print(f"  Reliability:            {result['reliability']}  ({' '.join(result['reliability_reasons'])})")
    if args.ask:
        check = price_check(result, args.ask)
        print(f"  Your ask {jod(args.ask)} is {check['verdict']} ({check['vs_estimate_percent']:+.0f}% vs estimate).")
    if not args.no_explain:
        ex = explain(bundle, make, model, args.year, mileage, plus, args.seats, details)
        print(f"\n  Why (vs an average listed car at {jod(ex['reference_price'])}):")
        for c in ex["contributions"]:
            print(f"    {c['group']:<28} {c['percent']:+6.0f}%")
        print(f"  {ex['note']}")
    ads = comparable_ads(model, args.year, mileage, 5)
    if ads:
        print("\n  Comparable 2024 ads (advertised prices, not sale prices):")
        for a in ads:
            print(f"    {a['year']}  {a['km']:>18} km  {a['city'] or '-':<8} {jod(a['advertised_price']):>12}")
    for note in result["notes"]:
        print(f"  Note: {note}")


if __name__ == "__main__":
    main()
