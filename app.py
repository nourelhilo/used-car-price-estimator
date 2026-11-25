"""A one-page web UI for the price model.

    python app.py      then open http://127.0.0.1:8502
"""

import pandas as pd
from flask import Flask, jsonify, render_template, request

from features import RESULTS_DIR
from predict import estimate, load_bundle, nice

app = Flask(__name__)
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


CATALOGUE = catalogue()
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
        metrics=BUNDLE["test_metrics"],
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
    details = {"body_type": info["body"]}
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


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8502)
