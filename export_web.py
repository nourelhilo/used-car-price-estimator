"""Build a static copy of the web app that needs no Python server.

The chosen model is Ridge regression on log price, i.e. a linear formula, so its
coefficients are exported to JSON and the page computes the same estimate in the
browser. The output in web/ can be opened locally or hosted on GitHub Pages.

    python export_web.py
"""

import json

from app import ABOUT, MARKET, BUNDLE, CATALOGUE, CITIES, CONDITIONS, FUELS, LISTINGS, MAKES, BODY_TILES, app
from features import CATEGORICAL, MILEAGE_200K_PLUS, PROJECT_DIR
from flask import render_template

OUT = PROJECT_DIR / "web"


def linear_model():
    """Unpack the fitted Ridge pipeline into plain numbers."""
    regressor = BUNDLE["model"].regressor_
    columns, ridge = regressor.steps[0][1], regressor.steps[-1][1]
    if type(ridge).__name__ != "Ridge":
        raise SystemExit("export_web.py only supports the Ridge model; train.py picked "
                         f"{BUNDLE['model_name']}. Use app.py instead.")
    coef = dict(zip(columns.get_feature_names_out(), ridge.coef_))
    onehot = columns.named_transformers_["onehot"]
    numeric = columns.named_transformers_["numeric"]
    imputer, scaler = numeric.named_steps["simpleimputer"], numeric.named_steps["standardscaler"]
    num_cols = list(numeric.feature_names_in_)

    cats = {}
    for col, categories in zip(onehot.feature_names_in_, onehot.categories_):
        known = {str(c): round(coef[f"onehot__{col}_{c}"], 6)
                 for c in categories if f"onehot__{col}_{c}" in coef}
        cats[col] = {"known": known,
                     "other": round(coef.get(f"onehot__{col}_infrequent_sklearn", 0.0), 6)}
    nums = {c: {"fill": float(imputer.statistics_[i]), "mean": float(scaler.mean_[i]),
                "scale": float(scaler.scale_[i]), "coef": float(coef[f"numeric__{c}"])}
            for i, c in enumerate(num_cols)}
    assert set(cats) == set(CATEGORICAL)
    return {"intercept": float(ridge.intercept_), "cat": cats, "num": nums,
            "band": BUNDLE["band"], "plus_km": MILEAGE_200K_PLUS,
            "year_range": BUNDLE["year_range"], "collection_year": BUNDLE["collection_year"]}


def ads_by_model():
    """Compact rows for the similar-ads lookup: year, km, 200k+, km text, city, price."""
    out = {}
    for model, rows in LISTINGS.groupby("model"):
        out[model] = [[int(r.year), int(r.mileage), int(r.mileage_200k_plus),
                       "200,000+" if r.mileage_200k_plus else r.mileage_text,
                       "" if r.city == "Unknown" else r.city, int(r.price)]
                      for r in rows.itertuples()]
    return out


def main():
    OUT.mkdir(exist_ok=True)
    data = {"model": linear_model(), "ads": ads_by_model()}
    (OUT / "data.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    with app.test_request_context("/"):
        html = render_template(
            "index.html", static=True, catalogue=CATALOGUE, makes=MAKES, bodies=BODY_TILES,
            fuels=FUELS, conditions=CONDITIONS, cities=CITIES, year_range=BUNDLE["year_range"],
            metrics=BUNDLE["test_metrics"], market=MARKET, about=ABOUT,
        )
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(f"Wrote web/index.html and web/data.json ({(OUT / 'data.json').stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
