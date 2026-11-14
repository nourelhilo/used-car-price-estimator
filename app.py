"""DriveMyCar's Flask frontend for the Jordanian used-car market."""

from datetime import date
from functools import lru_cache
import json
import math
import os
import re
import secrets
from urllib.request import urlopen

from flask import Flask, redirect, render_template, request, session, url_for
import joblib
import pandas as pd

from config import FEATURES, JUCARS_SOURCE, MARKET_2026_SOURCE, MAX_YEAR, MIN_YEAR, MODEL_PATH
from game import LISTINGS, average_miss

app = Flask(__name__)
app.secret_key = os.environ.get("DRIVEMYCAR_SECRET_KEY") or secrets.token_hex(32)
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


@app.context_processor
def source_context():
    bundle = get_bundle()
    return {"dataset": bundle.get("source", JUCARS_SOURCE) if bundle is not None else MARKET_2026_SOURCE}


@app.template_filter("price")
def format_price(amount, currency="JOD"):
    return f"{currency} {amount:,.2f}"


@lru_cache(maxsize=1)
def load_model(modified_ns):
    return joblib.load(MODEL_PATH)


def get_bundle():
    return load_model(MODEL_PATH.stat().st_mtime_ns) if MODEL_PATH.is_file() else None


@lru_cache(maxsize=64)
def exchange_rate(currency, requested_on):
    url = f"https://api.frankfurter.dev/v2/rate/jod/{currency.lower()}"
    with urlopen(url, timeout=5) as response:
        data = json.load(response)
    rate = float(data["rate"])
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid exchange rate")
    return rate, data["date"]


def predict(bundle, make, model, year, mileage):
    car = pd.DataFrame([[make, model, year, mileage]], columns=FEATURES)
    return float(bundle["pipeline"].predict(car)[0])


@app.route("/", methods=["GET", "POST"])
def estimator():
    bundle = get_bundle()
    if bundle is None:
        return render_template("estimate.html", ready=False)

    choices = bundle["models_by_make"]
    makes = sorted(choices)
    default_make = "toyota" if "toyota" in choices else makes[0]
    submitted_make = request.form.get("make", default_make)
    make = submitted_make if submitted_make in choices else default_make
    models = choices[make]
    default_model = next((name for name in models if name.split()[0] == "prius"), models[0])
    submitted_model = request.form.get("model", default_model)
    model = submitted_model if submitted_model in models else default_model
    year = request.form.get("year", bundle["default_year"])
    mileage = request.form.get("mileage", 100_000)
    currency = request.form.get("currency", "JOD").strip().upper()
    manual_rate = request.form.get("manual_rate", "").strip()
    error = None
    warnings = []
    quote = None
    price_jod = None
    conversion = None
    quote_currency = "JOD"

    if request.form.get("action") == "estimate":
        try:
            if submitted_make not in choices:
                raise ValueError("Choose a make from the available options.")
            if submitted_model not in models:
                raise ValueError("Load the models for your selected make, then pick a model.")
            year, mileage = int(year), int(mileage)
            if not MIN_YEAR <= year <= MAX_YEAR or mileage < 0:
                raise ValueError(f"Enter a year from {MIN_YEAR} to {MAX_YEAR} and mileage of zero or more.")
            if not re.fullmatch(r"[A-Z]{3}", currency):
                raise ValueError("Enter a three-letter display currency such as JOD or USD.")
            rate = float(manual_rate) if manual_rate and currency != "JOD" else None
            if rate is not None and (not math.isfinite(rate) or rate <= 0):
                raise ValueError("The manual exchange rate must be greater than zero.")
            for field, value, label in [("year", year, "Model year"), ("mileage", mileage, "Mileage")]:
                low, high = bundle["ranges"][field]
                if not low <= value <= high:
                    bounds = f"{low:.0f}–{high:.0f}" if field == "year" else f"{low:,.0f}–{high:,.0f} km"
                    warnings.append(f"{label} is outside the training range ({bounds}).")
            price_jod = predict(bundle, make, model, year, mileage)
            if not math.isfinite(price_jod) or price_jod <= 0:
                raise ValueError("The model did not produce a valid asking price for those inputs.")
            quote = price_jod
            if currency != "JOD":
                try:
                    if rate is None:
                        rate, rate_date = exchange_rate(currency, date.today())
                        conversion = f"Frankfurter reference rate · {rate_date}"
                    else:
                        conversion = "Manual exchange rate"
                    converted = price_jod * rate
                    if not math.isfinite(converted):
                        raise ValueError("Exchange rate is too large")
                    quote, quote_currency = converted, currency
                except (OSError, ValueError, KeyError, TypeError):
                    warnings.append("Conversion is unavailable. Enter a valid manual rate to convert the JOD estimate.")
                    conversion = None
        except (ValueError, OverflowError) as exc:
            error = str(exc)

    return render_template(
        "estimate.html", ready=True, makes=makes, make=make, models=models, model=model,
        year=year, mileage=mileage, min_year=MIN_YEAR, max_year=MAX_YEAR,
        currency=currency, manual_rate=manual_rate, error=error, warnings=warnings,
        quote=quote, quote_currency=quote_currency, price_jod=price_jod, conversion=conversion,
    )


@app.get("/listings")
def browse():
    bundle = get_bundle()
    if bundle is None:
        return render_template("listings.html", ready=False)
    rows = bundle["listings"]
    cities = sorted(rows["city"].dropna().unique())
    city = request.args.get("city", "")
    if city:
        rows = rows.loc[rows["city"].eq(city)]
    makes = sorted(rows["make"].unique())
    make = request.args.get("make", "")
    if make:
        rows = rows.loc[rows["make"].eq(make)]
    models = sorted(rows["model"].unique())
    model = request.args.get("model", "")
    if model:
        rows = rows.loc[rows["model"].eq(model)]
    total = len(rows)
    page_size = 20
    pages = max(1, math.ceil(total / page_size))
    page = min(pages, max(1, request.args.get("page", 1, type=int)))
    start = (page - 1) * page_size
    cards = rows.iloc[start:start + page_size].copy()
    cards["city"] = cards["city"].fillna("Unspecified")
    cards["mileage_text"] = cards["mileage_text"].fillna(cards["mileage"].map("{:,.0f}".format))
    has_dates = "listing_date" in cards
    if has_dates:
        cards["listing_date"] = cards["listing_date"].dt.strftime("%d %b %Y").fillna("—")
    return render_template(
        "listings.html", ready=True, rows=cards.to_dict("records"), total=total, page=page,
        pages=pages, cities=cities, city=city, makes=makes, make=make, models=models, model=model,
        has_dates=has_dates,
    )


@app.route("/challenge", methods=["GET", "POST"])
def challenge():
    guesses = session.get("guesses", [])
    index = session.get("challenge_index", 0)
    rounds = len(LISTINGS)
    error = None
    if request.method == "POST":
        action = request.form.get("action")
        submitted_round = request.form.get("round", type=int)
        if action == "restart":
            session.pop("guesses", None)
            session.pop("challenge_index", None)
            return redirect(url_for("challenge", _anchor="game"))
        if submitted_round == index and index < rounds:
            if action == "guess" and len(guesses) == index:
                guess = request.form.get("guess", type=int)
                if guess is None or not 0 < guess <= 10_000_000:
                    error = "Enter a whole-dinar guess from 1 to 10,000,000."
                else:
                    session["guesses"] = [*guesses, guess]
                    return redirect(url_for("challenge", _anchor="game"))
            elif action == "next" and len(guesses) > index:
                session["challenge_index"] = index + 1
                return redirect(url_for("challenge", _anchor="game"))

    bundle = get_bundle()
    if index == rounds:
        model_score = None
        if bundle is not None:
            estimates = [predict(bundle, *car[:4]) for car in LISTINGS]
            model_score = average_miss(estimates)
        return render_template(
            "challenge.html", finished=True, rounds=rounds,
            player_score=average_miss(guesses), model_score=model_score,
        )

    car = LISTINGS[index]
    guess = guesses[index] if index < len(guesses) else None
    model_guess = predict(bundle, *car[:4]) if guess is not None and bundle is not None else None
    return render_template(
        "challenge.html", finished=False, index=index, rounds=rounds, car=car, guess=guess,
        model_guess=model_guess, error=error,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8502)
