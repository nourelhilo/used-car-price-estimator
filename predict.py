"""Estimate the asking price of a used car in Jordan.

Examples:
    python predict.py --make toyota --model prius --year 2018 --mileage 85000
    python predict.py --make "mercedes benz" --model e-class --year 2016 --mileage 200k+ \\
                      --fuel Gasoline --body-condition Good --paint "Partially repainted"
    python predict.py --list-makes
    python predict.py --list-models kia
"""

import argparse
import difflib
import math
import sys

import joblib
import numpy as np
import pandas as pd

from features import FEATURES, MILEAGE_200K_PLUS, MODEL_PATH, RESULTS_DIR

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

ACRONYMS = {"bmw", "byd", "gmc", "mg", "baic", "jac", "gac", "gt", "gr", "bz"}


def nice(name):
    """'bmw x5 series' -> 'BMW X5 Series' for display."""
    return " ".join(w.upper() if w in ACRONYMS else "-".join(part.capitalize() for part in w.split("-"))
                    for w in name.split())


def load_bundle():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("No trained model found. Run: python train.py")
    return joblib.load(MODEL_PATH)


POOL_MIN = 10
_LISTINGS = None


def reference_pool(make, model):
    """Real ads used to fill in details the user did not give.

    The model's own ads; topped up with the same make, then everything, when there are
    fewer than POOL_MIN of them.
    """
    global _LISTINGS
    if _LISTINGS is None:
        _LISTINGS = pd.read_csv(RESULTS_DIR / "clean_listings.csv")
    df = _LISTINGS
    pool = df[df["model"] == model]
    if len(pool) < POOL_MIN:
        pool = pd.concat([pool, df[(df["make"] == make) & (df["model"] != model)]])
    if len(pool) < POOL_MIN:
        pool = df
    return pool


def estimate(bundle, make, model, year, mileage, plus=False, seats=None, details=None):
    """Price one car. make/model are keys from the bundle, e.g. 'toyota' and 'toyota prius'.

    mileage may be None when only "200,000+ km" is known (plus=True). Details the user
    leaves out (fuel, condition, city, ...) are not set to "Unknown", which the model barely
    saw in training. Instead the estimate is averaged (in log price) over the real ads for
    this model, so a missing detail takes the mix that is typical for the model.
    Returns the estimate, the 80% range and caveats.
    """
    plus = bool(plus or (mileage is not None and mileage >= 200_000))
    cars = reference_pool(make, model)[FEATURES].copy()
    cars["make"], cars["model"] = make, model
    cars["year"] = float(year)
    cars["mileage"] = float(MILEAGE_200K_PLUS if mileage is None else mileage)
    cars["mileage_200k_plus"] = int(plus)
    if seats is not None:
        cars["seats"] = float(seats)
    for column, value in (details or {}).items():
        if value:
            cars[column] = value
    price = float(np.exp(np.mean(np.log(bundle["model"].predict(cars)))))
    lo_f, hi_f = bundle["band"]

    notes = []
    lo_year, hi_year = bundle["year_range"]
    if not lo_year <= year <= hi_year:
        notes.append(f"Year is outside the training data ({lo_year}–{hi_year}), so treat this as a rough guess.")
    n = bundle["model_counts"][model]
    if n < 10:
        notes.append(f"Only {n} ads for this model in the data, so the estimate leans on the make and year.")
    notes.append(f"Based on {bundle['collection_year']} listings. Today's asking prices may differ.")
    return {"price": price, "low": price * math.exp(lo_f), "high": price * math.exp(hi_f), "notes": notes}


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
    value = float(text[:-1]) * 1000 if text.endswith("k") else float(text)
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
    parser.add_argument("--list-makes", action="store_true")
    parser.add_argument("--list-models", metavar="MAKE")
    args = parser.parse_args()

    try:
        bundle = load_bundle()
    except FileNotFoundError as exc:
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
    print(f"  Likely range (80%):     {jod(result['low'])} – {jod(result['high'])}")
    for note in result["notes"]:
        print(f"  Note: {note}")


if __name__ == "__main__":
    main()
