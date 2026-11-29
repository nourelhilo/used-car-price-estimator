"""Build the static copy of the web app (web/) that Vercel serves. No Python server needed.

The page computes the estimate in the browser, so it can only run a linear formula. It runs
the bundle's browser model, Ridge v2 (per-make/model/fuel/body depreciation slopes), trained by
train.py on the same cleaned data as the full model and scored on the same untouched test set.
The Ridge + forest blend (slightly more accurate) needs Python and is served by app.py's API.

    python export_web.py      # after python train.py

The export is checked before it is written: the formula in data.json, evaluated in Python
exactly as the page's JavaScript evaluates it, must match the scikit-learn pipeline on a few
hundred random cars (tests/test_web_export.py also runs the real page script in Node).
"""

import json
import math

import numpy as np
import pandas as pd

from app import ABOUT, BODY_TILES, BUNDLE, CATALOGUE, CITIES, CONDITIONS, FUELS, LISTINGS, MAKES, MARKET, app
from features import AGE_BINS, BAND_KM, MILEAGE_200K_PLUS, MIN_AGE_CHECKED, MIN_KM_PER_YEAR, PROJECT_DIR
from flask import render_template
from models import RIDGE_CATS, RIDGE_NUMS, RIDGE_SLOPES
from predict import estimate, reference_pool

OUT = PROJECT_DIR / "web"
FIXED = ["body_type", "transmission", "insurance", "customs", "license", "paint",
         "battery_capacity", "battery_range", "color"]        # never asked on the page: model's typical mix
R = 7                                                         # decimals kept in data.json


def unpack(web_model):
    """Fitted Ridge v2 pipeline -> plain coefficients."""
    pipe = getattr(web_model, "inner_", web_model).regressor_
    ct, ridge = pipe.steps[1][1], pipe.steps[-1][1]
    coef = ridge.coef_
    pos = 0
    cats = {}
    onehot = ct.named_transformers_["onehot"]
    for col, values in zip(RIDGE_CATS, onehot.categories_):
        cats[col] = {str(v): round(float(coef[pos + i]), R) for i, v in enumerate(values)}
        pos += len(values)
    numeric = ct.named_transformers_["numeric"]
    imputer, scaler = numeric.steps[0][1], numeric.steps[1][1]
    nums = {}
    for i, col in enumerate(RIDGE_NUMS):
        nums[col] = {"fill": float(imputer.statistics_[i]), "mean": float(scaler.mean_[i]),
                     "scale": float(scaler.scale_[i]), "coef": round(float(coef[pos + i]), R)}
    pos += len(RIDGE_NUMS)
    slopes = {}
    gs = ct.named_transformers_["slopes"]
    for cat, num in RIDGE_SLOPES:
        names = gs.encoders_[(cat, num)].get_feature_names_out([cat])
        mu, sd = gs.stats_[(cat, num)]
        known, other = {}, 0.0
        for i, name in enumerate(names):
            value = name[len(cat) + 1:]
            if value == "infrequent_sklearn":
                other = round(float(coef[pos + i]), R)
            else:
                known[value] = round(float(coef[pos + i]), R)
        slopes[cat] = {"num": num, "mu": mu, "sd": sd, "known": known, "other": other}
        pos += len(names)
    assert pos == len(coef), "unexpected Ridge v2 layout"
    return {"intercept": float(ridge.intercept_), "cat": cats, "num": nums, "slope": slopes}


def slope_coef(lin, cat, value):
    s = lin["slope"][cat]
    return s["known"].get(value, s["other"])


def fills(lin):
    """Per model: averages over its reference pool for every detail the page may leave blank."""
    seats = lin["num"]["seats"]
    out = {}
    for model, info in CATALOGUE.items():
        pool = reference_pool(info["make"], model)
        fixed = sum(pool[c].astype(str).map(lambda v, c=c: lin["cat"][c].get(v, 0.0)).mean() for c in FIXED)
        x = pool["seats"].fillna(seats["fill"])
        fixed += float((seats["coef"] * (x - seats["mean"]) / seats["scale"]).mean())
        out[model] = {
            "fixed": round(float(fixed), R),
            "body_slope": round(float(pool["body_type"].astype(str).map(lambda v: slope_coef(lin, "body_type", v)).mean()), R),
            "condition": round(float(pool["body_condition"].astype(str).map(lambda v: lin["cat"]["body_condition"].get(v, 0.0)).mean()), R),
            "city": round(float(pool["city"].astype(str).map(lambda v: lin["cat"]["city"].get(v, 0.0)).mean()), R),
            "fuel": {f: round(float(w), 6) for f, w in pool["fuel_type"].astype(str).value_counts(normalize=True).items()},
        }
    return out


def agebin(age):
    for i in range(len(AGE_BINS) - 1):
        if AGE_BINS[i] < age <= AGE_BINS[i + 1]:
            return str(i)
    return "<NA>"


def formula(data, make, model, year, km, plus, fuel=None, condition=None, city=None):
    """The page's estimate, written exactly as the JavaScript computes it (for checking)."""
    lin, f = data["model"], data["fill"][model]
    cy = lin["collection_year"]
    cat = lambda col, v: lin["cat"][col].get(v, 0.0)  # noqa: E731
    age = max(0.0, cy - year)
    plus = plus or km >= 200_000
    km = MILEAGE_200K_PLUS if km is None else km
    if km < 200_000:                                   # features.clean_mileage: snap to the data's bands
        km = math.floor(km / BAND_KM) * BAND_KM + (BAND_KM - 1)
    z = lin["intercept"] + cat("make", make) + cat("model", model) + f["fixed"]
    z += cat("body_condition", condition) if condition else f["condition"]
    z += cat("city", city) if city else f["city"]
    za = {c: (age - s["mu"]) / s["sd"] for c, s in lin["slope"].items()}
    z += slope_coef(lin, "make", make) * za["make"] + slope_coef(lin, "model", model) * za["model"]
    z += f["body_slope"] * za["body_type"]
    for fu, w in ({fuel: 1.0} if fuel else f["fuel"]).items():
        z += w * (cat("fuel_type", fu) + cat("make_fuel", f"{make}|{fu}") + cat("model_fuel", f"{model}|{fu}")
                  + cat("fuel_agebin", f"{fu}|{agebin(age)}") + slope_coef(lin, "fuel_type", fu) * za["fuel_type"])
    def mile_term(k, p):
        logkm = math.log1p(k)
        values = {"year": year, "mileage": k, "mileage_200k_plus": p,
                  "log_km": logkm, "km_per_year": k / (age + 0.5), "age_x_logkm": age * logkm, "collection_year": cy}
        return sum(lin["num"][c]["coef"] * (x - lin["num"][c]["mean"]) / lin["num"][c]["scale"] for c, x in values.items())

    best = mile_term(km, 1 if plus else 0)
    if not plus:                                       # models.MonotoneInMileage
        band = km
        while band < 200_000:
            best = max(best, mile_term(band, 0))
            band += BAND_KM
        best = max(best, mile_term(MILEAGE_200K_PLUS, 1))
    z += best
    return math.exp(z)


def ads_by_model():
    """Compact rows for the similar-ads lookup: year, km, 200k+, km text, city, price."""
    out = {}
    for model, rows in LISTINGS.groupby("model"):
        out[model] = [[int(r.year), int(r.mileage), int(r.mileage_200k_plus),
                       "200,000+" if r.mileage_200k_plus else r.mileage_text,
                       "" if r.city == "Unknown" else r.city, int(r.price)]
                      for r in rows.itertuples()]
    return out


def check(data, web_bundle, n=300, seed=0):
    """The browser formula must equal the scikit-learn pipeline (via predict.estimate)."""
    rng = np.random.default_rng(seed)
    models = list(CATALOGUE)
    worst = 0.0
    for _ in range(n):
        model = models[rng.integers(len(models))]
        make = CATALOGUE[model]["make"]
        year = int(rng.integers(1985, 2026))
        plus = bool(rng.random() < .15)
        km = None if plus else float(rng.integers(0, 40) * 5000)
        fuel = rng.choice(FUELS) if rng.random() < .5 else None
        cond = rng.choice(CONDITIONS) if rng.random() < .5 else None
        city = rng.choice(CITIES) if rng.random() < .5 else None
        details = {k: v for k, v in (("fuel_type", fuel), ("body_condition", cond), ("city", city)) if v}
        py = estimate(web_bundle, make, model, year, km, plus, None, details)["price"]
        js = formula(data, make, model, year, km, plus, fuel, cond, city)
        worst = max(worst, abs(js / py - 1))
    if worst > 1e-4:
        raise SystemExit(f"Browser formula does not match the model (worst relative gap {worst:.2e}).")
    return worst


def main():
    if "web_model" not in BUNDLE:
        raise SystemExit("The saved bundle has no browser model. Run: python train.py")
    web = BUNDLE["web_model"]
    lin = unpack(web["model"])
    lin.update(plus_km=MILEAGE_200K_PLUS, band_km=BAND_KM, min_km_per_year=MIN_KM_PER_YEAR, min_age_checked=MIN_AGE_CHECKED, year_range=BUNDLE["year_range"], collection_year=BUNDLE["collection_year"],
               bands={k: list(v) for k, v in web["bands"].items()}, band=list(web["bands"]["medium"]),
               near_years=2, name=web["name"], version=BUNDLE.get("version"))
    data = {"model": lin, "fill": fills(lin), "ads": ads_by_model()}
    web_bundle = dict(BUNDLE, model=web["model"], bands=web["bands"])
    worst = check(data, web_bundle)

    about = dict(ABOUT, model_name=web["name"], median_pct=web["test_metrics"]["Median % error"],
                 mae=web["test_metrics"]["MAE (JOD)"], within15=web["test_metrics"]["Within 15%"],
                 r2=web["test_metrics"]["R² (log price)"],
                 data_version=str(BUNDLE.get("trained_at", "")).replace(":", "").replace("+", ""),
                 band=[float(np.exp(v) - 1) for v in web["bands"]["medium"]])
    OUT.mkdir(exist_ok=True)
    (OUT / "data.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    with app.test_request_context("/"):
        html = render_template(
            "index.html", static=True, catalogue=CATALOGUE, makes=MAKES, bodies=BODY_TILES,
            fuels=FUELS, conditions=CONDITIONS, cities=CITIES, year_range=BUNDLE["year_range"],
            metrics=web["test_metrics"], market=MARKET, about=about,
        )
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(f"Wrote web/index.html and web/data.json ({(OUT / 'data.json').stat().st_size / 1e3:.0f} KB); "
          f"browser formula matches the model to {worst:.1e}")


if __name__ == "__main__":
    main()
