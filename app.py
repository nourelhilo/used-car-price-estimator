"""The DriveMyCar price estimator and price challenge."""

import json
import math
import re
from urllib.request import urlopen

import joblib
import pandas as pd
import streamlit as st

from config import MAX_YEAR, MIN_YEAR, MODEL_PATH
from game import show_challenge


@st.cache_resource
def load_model(path, modified_ns):
    # The modification time makes Streamlit reload the model after training.
    return joblib.load(path)


@st.cache_data(ttl=3600, show_spinner=False)
def exchange_rate(currency):
    url = f"https://api.frankfurter.dev/v2/rate/gbp/{currency.lower()}"
    with urlopen(url, timeout=5) as response:
        data = json.load(response)
    rate = float(data["rate"])
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid exchange rate")
    return rate, data["date"]


def show_estimator(bundle):
    if bundle is None:
        st.error("The saved model is missing. Extract the dataset into data/uk-used-cars, then run the training command.")
        st.code("python train.py --data data/uk-used-cars", language="bash")
        return

    models_by_make = bundle["models_by_make"]
    ranges = bundle["ranges"]
    make = st.selectbox("Make", sorted(models_by_make), format_func=str.upper)
    model = st.selectbox("Model", models_by_make[make], format_func=str.upper, key=f"model-{make}")

    with st.form("estimate"):
        year = st.number_input(
            "Model year", min_value=MIN_YEAR, max_value=MAX_YEAR,
            value=bundle["default_year"], step=1,
        )
        mileage = st.number_input("Mileage (miles)", min_value=0, value=40_000, step=1_000)
        currency = st.text_input("Display currency (e.g. GBP, USD, EUR, JOD)", value="GBP")
        manual_rate = st.number_input(
            "Manual exchange rate (optional)", min_value=0.0, value=None, format="%.6f",
            help="Enter how many units of your chosen currency equal £1. Leave blank for an automatic rate.",
        )
        submitted = st.form_submit_button("Estimate price")

    if submitted:
        currency = currency.strip().upper()
        if not re.fullmatch(r"[A-Z]{3}", currency):
            st.error("Enter a three-letter currency code, such as GBP or USD.")
            st.stop()
        if currency != "GBP" and manual_rate is not None and (not math.isfinite(manual_rate) or manual_rate <= 0):
            st.error("The manual exchange rate must be greater than zero.")
            st.stop()

        for label, value, field in [("Year", year, "year"), ("Mileage", mileage, "mileage")]:
            low, high = ranges[field]
            if not low <= value <= high:
                bounds = f"{low:.0f} to {high:.0f}" if field == "year" else f"{low:,.0f} to {high:,.0f} miles"
                st.warning(f"{label} is outside the training range ({bounds}).")

        car = pd.DataFrame([{"make": make, "model": model, "year": year, "mileage": mileage}])
        price_gbp = float(bundle["pipeline"].predict(car)[0])
        if not math.isfinite(price_gbp) or price_gbp <= 0:
            st.warning("The model did not produce a valid asking price for these inputs.")
            st.stop()

        price_label = "Estimated asking price"
        if currency == "GBP":
            st.metric(price_label, f"£{price_gbp:,.2f}")
        else:
            if manual_rate is None:
                try:
                    rate, rate_date = exchange_rate(currency)
                except (OSError, ValueError, KeyError, TypeError):
                    st.warning("The automatic rate is unavailable. Enter a manual exchange rate to convert this estimate.")
                    st.metric(price_label, f"£{price_gbp:,.2f}")
                    st.stop()
                rate_source = f"Frankfurter reference rate dated {rate_date}"
            else:
                rate = manual_rate
                rate_source = "Manual exchange rate"
            converted_price = price_gbp * rate
            if not math.isfinite(converted_price):
                st.error("The exchange rate is too large.")
                st.stop()
            st.metric(price_label, f"{currency} {converted_price:,.2f}")
            st.caption(f"UK estimate £{price_gbp:,.2f} · {rate_source} · £1 = {rate:g} {currency}")


st.set_page_config(page_title="DriveMyCar")
st.title("DriveMyCar")
st.write("Estimate a UK used-car asking price using a model trained on historical listings.")
mode = st.radio("Mode", ["Price estimator", "Price challenge"], horizontal=True)

bundle = None
if MODEL_PATH.is_file():
    bundle = load_model(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)

if mode == "Price challenge":
    show_challenge(bundle["pipeline"] if bundle is not None else None)
else:
    show_estimator(bundle)
