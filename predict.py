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
import pandas as pd

from features import FEATURES, MODEL_PATH, UNKNOWN, prepare_features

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

    if not MODEL_PATH.is_file():
        sys.exit("No trained model found. Run: python train.py")
    bundle = joblib.load(MODEL_PATH)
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

    row = {"make": make, "model": model[len(make) + 1:], "year": args.year,
           "mileage": mileage, "mileage_200k_plus": plus, "seats": args.seats}
    for flag, (column, _) in OPTIONAL.items():
        value = getattr(args, flag)
        options = bundle["choices"][column]
        row[column] = match(value, options, column.replace("_", " ")) if value else UNKNOWN
    car = prepare_features(pd.DataFrame([row]))[FEATURES]

    price = float(bundle["model"].predict(car)[0])
    lo_f, hi_f = bundle["band"]
    low, high = price * math.exp(lo_f), price * math.exp(hi_f)

    def jod(x):
        return f"{round(x, -2):,.0f} JOD"

    print(f"\n{args.year} {model.title()} · {'200,000+' if plus and mileage is None else f'{mileage:,.0f}'} km")
    print(f"  Estimated asking price: {jod(price)}")
    print(f"  Likely range (80%):     {jod(low)} – {jod(high)}")

    notes = []
    lo_year, hi_year = bundle["year_range"]
    if not lo_year <= args.year <= hi_year:
        notes.append(f"Year is outside the training data ({lo_year}–{hi_year}); treat this as a rough guess.")
    n = bundle["model_counts"][model]
    if n < 10:
        notes.append(f"Only {n} ads for this model in the data, so the estimate leans on the make and year.")
    notes.append(f"Based on {bundle['collection_year']} listings; today's asks may differ.")
    for note in notes:
        print(f"  Note: {note}")


if __name__ == "__main__":
    main()
