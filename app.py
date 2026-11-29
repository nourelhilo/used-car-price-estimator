"""A one-page web UI for the price model.

    python app.py      then open http://127.0.0.1:8502
"""

import logging
import time
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from features import RESULTS_DIR
from predict import OPTIONAL, comparable_ads, estimate, explain, load_bundle, nice, price_check

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024          # requests are tiny; refuse anything big
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("drivemycar")
BUNDLE = load_bundle()
LISTINGS = pd.read_csv(RESULTS_DIR / "clean_listings.csv")

BODY_TILES = ["Sedan", "SUV", "HatchBack", "PickUp"]   # anything else shows under "All"
FUELS = ["Gasoline", "Hybrid", "Electric", "Plug-in - Hybrid", "Diesel"]
CONDITIONS = ["Excellent", "Good", "Fair", "Poor"]
CITIES = [c for c in BUNDLE["choices"]["city"] if c != "Unknown"]


def catalogue():
    """Per model: display name, make, usual body type, and which years have ads."""
    out = {}
    for model, rows in LISTINGS.groupby("model"):
        make = rows["make"].iloc[0]
        out[model] = {
            "name": nice(model[len(make) + 1:]),
            "make": make,
            "body": rows["body_type"].mode().iloc[0],
            "years": sorted(int(y) for y in rows["year"].unique()),
            "ads": len(rows),
        }
    return out


def market_stats():
    """Numbers and series for the Market page, from the cleaned 2024 listings."""
    df = LISTINGS.copy()
    df["age"] = BUNDLE["collection_year"] - df["year"]
    fit = df[df["age"].between(1, 20)]
    yearly = 1 - float(np.exp(np.polyfit(fit["age"], np.log(fit["price"]), 1)[0]))

    curves = []
    for model in df["model"].value_counts().head(6).index:
        sub = df[(df["model"] == model) & df["age"].between(0, 25)]
        grouped = sub.groupby("age")["price"].agg(["median", "size"])
        grouped = grouped[grouped["size"] >= 5]
        make = sub["make"].iloc[0]
        curves.append({"name": f"{nice(make)} {nice(model[len(make) + 1:])}",
                       "points": [[int(a), float(m)] for a, m in grouped["median"].items()]})

    fuel = (df[df["fuel_type"] != "Unknown"].groupby("fuel_type")
            .agg(n=("price", "size"), med=("price", "median"), yr=("year", "median"))
            .sort_values("med"))
    makes = df["make"].value_counts().head(10)
    cities = df[df["city"] != "Unknown"]["city"].value_counts().head(6)
    return {
        "listings": len(df), "makes": int(df["make"].nunique()), "models": int(df["model"].nunique()),
        "median": float(df["price"].median()), "p10": float(df["price"].quantile(.1)),
        "p90": float(df["price"].quantile(.9)), "yearly_drop": yearly,
        "curves": curves,
        "fuel": [{"name": f, "n": int(r.n), "median": float(r.med), "year": int(r.yr)}
                 for f, r in fuel.iterrows()],
        "makes_top": [{"name": nice(m), "n": int(n)} for m, n in makes.items()],
        "cities": [{"name": c, "n": int(n)} for c, n in cities.items()],
    }


def about_stats():
    t, b = BUNDLE["test_metrics"], BUNDLE["baseline_metrics"]
    return {
        "model_name": BUNDLE["model_name"], "median_pct": t["Median % error"], "mae": t["MAE (JOD)"],
        "within15": t["Within 15%"], "r2": t["R² (log price)"], "base_pct": b["Median % error"],
        "base_mae": b["MAE (JOD)"], "n_test": BUNDLE["n_test"], "n_raw": BUNDLE["n_raw"],
        "n_flagged": BUNDLE["n_flagged"], "listings": len(LISTINGS),
        "band": [float(np.exp(v) - 1) for v in BUNDLE["band"]],
        "cv": [{"name": n, "mae": m["MAE (JOD)"], "pct": m["Median % error"]}
               for n, m in BUNDLE["cv_metrics"].items()],
    }


CATALOGUE = catalogue()
MARKET = market_stats()
ABOUT = about_stats()
MAKES = {m: nice(m) for m in sorted({v["make"] for v in CATALOGUE.values()})}


def similar_ads(model, year, mileage, n=8):
    """Real 2024 ads for the same model, closest in year and then mileage."""
    ads = LISTINGS[LISTINGS["model"] == model].copy()
    ads["year_gap"] = (ads["year"] - year).abs()
    ads["km_gap"] = (ads["mileage"] - (230_000 if mileage is None else mileage)).abs()
    ads = ads.sort_values(["year_gap", "km_gap"]).head(n)
    return [{"year": int(r.year), "km": "200,000+" if r.mileage_200k_plus else r.mileage_text,
             "city": "" if r.city == "Unknown" else r.city, "price": float(r.price)}
            for r in ads.itertuples()]


@app.get("/")
def index():
    return render_template(
        "index.html", catalogue=CATALOGUE, makes=MAKES, bodies=BODY_TILES, fuels=FUELS,
        conditions=CONDITIONS, cities=CITIES, year_range=BUNDLE["year_range"],
        metrics=BUNDLE["test_metrics"], market=MARKET, about=ABOUT,
    )


@app.post("/api/estimate")
def api_estimate():
    data = request.get_json(silent=True) or {}
    model = data.get("model")
    if model not in CATALOGUE:
        return jsonify(error="Choose a model."), 400
    try:
        year = int(data.get("year"))
        plus = bool(data.get("plus"))
        mileage = None if plus else float(data.get("mileage"))
    except (TypeError, ValueError):
        return jsonify(error="Choose a year and mileage."), 400
    if not 1950 <= year <= 2030 or (mileage is not None and mileage < 0):
        return jsonify(error="Year or mileage is out of range."), 400

    info = CATALOGUE[model]
    details = {}
    if data.get("fuel") in FUELS:
        details["fuel_type"] = data["fuel"]
    if data.get("condition") in CONDITIONS:
        details["body_condition"] = data["condition"]
    if data.get("city") in CITIES:
        details["city"] = data["city"]

    result = estimate(BUNDLE, info["make"], model, year, mileage, plus, None, details)
    result.update(title=f"{nice(info['make'])} {info['name']}", year=year,
                  similar=similar_ads(model, year, mileage), ads=info["ads"])
    return jsonify(result)


# --------------------------------------------------------------------------- JSON API

RATE_LIMIT, RATE_WINDOW = 60, 60.0       # requests per client per minute on POST endpoints
_hits = defaultdict(deque)


def rate_limited():
    now = time.monotonic()
    q = _hits[request.remote_addr or "?"]
    while q and now - q[0] > RATE_WINDOW:
        q.popleft()
    q.append(now)
    return len(q) > RATE_LIMIT


def error(message, status=400):
    return jsonify(error=message), status


def parse_car(data):
    """Validate a JSON car description. Returns (args, details) or raises ValueError."""
    make = str(data.get("make", "")).strip().lower()
    model = str(data.get("model", "")).strip().lower()
    if make not in BUNDLE["models_by_make"]:
        raise ValueError("Unknown make. See GET /api/brands.")
    if model and not model.startswith(make + " "):
        model = f"{make} {model}"
    if model not in BUNDLE["models_by_make"][make]:
        raise ValueError(f"Unknown model for {make}. See GET /api/models/{make}.")
    try:
        year = int(data["year"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("year is required and must be an integer.") from None
    if not 1950 <= year <= 2030:
        raise ValueError("year must be between 1950 and 2030.")
    plus = bool(data.get("mileage_200k_plus", False))
    mileage = data.get("mileage_km")
    if mileage is None and not plus:
        raise ValueError("mileage_km is required (or set mileage_200k_plus: true).")
    if mileage is not None:
        try:
            mileage = float(mileage)
        except (TypeError, ValueError):
            raise ValueError("mileage_km must be a number.") from None
        if not 0 <= mileage <= 1_500_000:
            raise ValueError("mileage_km must be between 0 and 1,500,000.")
    seats = data.get("seats")
    if seats is not None:
        try:
            seats = int(seats)
        except (TypeError, ValueError):
            raise ValueError("seats must be an integer.") from None
        if not 1 <= seats <= 60:
            raise ValueError("seats must be between 1 and 60.")
    details = {}
    for _, (column, _) in OPTIONAL.items():
        value = data.get(column)
        if value in (None, ""):
            continue
        allowed = BUNDLE["choices"][column]
        if value not in allowed:
            raise ValueError(f"{column} must be one of: {', '.join(v for v in allowed if v != 'Unknown')}.")
        details[column] = value
    return dict(make=make, model=model, year=year, mileage=mileage, plus=plus, seats=seats), details


@app.get("/api/health")
def api_health():
    return jsonify(status="ok", model_version=BUNDLE.get("version"), model=BUNDLE["model_name"])


@app.get("/api/model-info")
def api_model_info():
    return jsonify(
        version=BUNDLE.get("version"), trained_at=BUNDLE.get("trained_at"), model=BUNDLE["model_name"],
        training_rows=BUNDLE.get("n_train"), test_rows=BUNDLE["n_test"],
        test_metrics=BUNDLE["test_metrics"], original_model_test_metrics=BUNDLE.get("original_metrics"),
        price_range_coverage_target=BUNDLE.get("coverage_target"),
        price_ranges={k: {"low_pct": round(np.exp(v[0]) - 1, 4), "high_pct": round(np.exp(v[1]) - 1, 4)}
                      for k, v in BUNDLE["bands"].items()},
        interval_check_on_test=BUNDLE.get("interval_check"),
        data=f"JUCars-2024 advertised asking prices collected in {BUNDLE['collection_year']}",
    )


@app.get("/api/brands")
def api_brands():
    return jsonify(brands=[{"key": m, "name": nice(m), "models": len(v)}
                           for m, v in sorted(BUNDLE["models_by_make"].items())])


@app.get("/api/models/<path:make>")
def api_models(make):
    make = make.strip().lower()
    if make not in BUNDLE["models_by_make"]:
        return error("Unknown make.", 404)
    cat = BUNDLE["catalogue"]
    return jsonify(make=make, models=[
        {"key": m, "name": nice(m[len(make) + 1:]), "ads": cat.model_counts.get(m, 0),
         "years": [int(cat.year_min[m]), int(cat.year_max[m])]}
        for m in BUNDLE["models_by_make"][make]])


@app.post("/api/predict")
def api_predict():
    if rate_limited():
        return error("Too many requests; try again in a minute.", 429)
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return error("Send a JSON object.")
    try:
        car, details = parse_car(data)
        ask = data.get("asking_price")
        ask = None if ask in (None, "") else float(ask)
        if ask is not None and not 0 < ask < 10_000_000:
            raise ValueError("asking_price must be a positive number of JOD.")
    except (TypeError, ValueError) as exc:
        return error(str(exc))
    t = time.perf_counter()
    args = (BUNDLE, car["make"], car["model"], car["year"], car["mileage"], car["plus"], car["seats"], details)
    try:
        result = estimate(*args)
        out = {
            "estimate_jod": round(result["price"], -1),
            "range_jod": {"low": round(result["low"], -1), "high": round(result["high"], -1),
                          "coverage": result["coverage"]},
            "reliability": {"level": result["reliability"], "reasons": result["reliability_reasons"]},
            "notes": result["notes"],
            "comparable_ads": comparable_ads(car["model"], car["year"], car["mileage"]),
            "model_version": result["model_version"], "estimated_on": result["estimated_on"],
            "price_type": "advertised asking price",
        }
        if data.get("explain", True):
            out["explanation"] = explain(*args)
        if ask is not None:
            out["price_check"] = price_check(result, ask)
    except Exception:                       # never leak internals to the client
        log.exception("prediction failed for %s", car)
        return error("Prediction failed.", 500)
    log.info("predict %s %s -> %.0f JOD (%s) in %.0f ms", car["model"], car["year"], result["price"],
             result["reliability"], (time.perf_counter() - t) * 1000)
    return jsonify(out)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8502)
