"""A five-round guessing game using listings from the original held-out set."""

import math

import pandas as pd
import streamlit as st

from config import FEATURES

LISTINGS = [
    ("ford", "fiesta", 2017, 37_069, 9_489),
    ("toyota", "yaris", 2017, 51_032, 8_995),
    ("bmw", "3 series", 2016, 42_229, 14_795),
    ("volkswagen", "golf", 2019, 22_301, 17_876),
    ("audi", "q5", 2016, 58_767, 19_440),
]


def show_score(answers):
    actual_prices = [listing[-1] for listing in LISTINGS]
    player_error = sum(abs(guess - actual) for (guess, _), actual in zip(answers, actual_prices))
    st.subheader("Final score")
    st.metric("Your average miss", f"£{player_error / len(LISTINGS):,.2f}")

    if all(estimate is not None for _, estimate in answers):
        model_error = sum(abs(estimate - actual) for (_, estimate), actual in zip(answers, actual_prices))
        st.metric("Model's average miss", f"£{model_error / len(LISTINGS):,.2f}")
        if player_error < model_error:
            st.success("You beat the model on these five cars.")
        elif player_error > model_error:
            st.info("The model was closer on average across these five cars.")
        else:
            st.info("You tied the model.")

    if st.button("Play again"):
        st.session_state.challenge_answers = []
        st.session_state.challenge_round = 0
        st.rerun()


def show_challenge(pipeline):
    st.header("Price Challenge")
    st.write("Guess the original asking price of five UK listings. A smaller average miss is better.")
    index = st.session_state.setdefault("challenge_round", 0)
    answers = st.session_state.setdefault("challenge_answers", [])
    if index == len(LISTINGS):
        show_score(answers)
        return

    make, model, year, mileage, actual = LISTINGS[index]
    st.progress(index / len(LISTINGS), text=f"Round {index + 1} of {len(LISTINGS)}")
    st.subheader(f"{year} {make.upper()} {model.upper()}")
    st.write(f"Mileage: {mileage:,} miles")

    if len(answers) == index:
        with st.form("price_guess"):
            guess = st.number_input("Your guess (GBP)", min_value=1, value=None, step=100)
            submitted = st.form_submit_button("Lock in guess")
        if submitted and guess is None:
            st.warning("Enter a price in pounds to continue.")
        elif submitted:
            estimate = None
            if pipeline is not None:
                car = pd.DataFrame([[make, model, year, mileage]], columns=FEATURES)
                prediction = float(pipeline.predict(car)[0])
                if math.isfinite(prediction) and prediction > 0:
                    estimate = prediction
            st.session_state.challenge_answers = [*answers, (guess, estimate)]
            st.rerun()
        return

    guess, estimate = answers[index]
    actual_column, player_column = st.columns(2)
    actual_column.metric("Actual asking price", f"£{actual:,}")
    player_column.metric("Your guess", f"£{guess:,}")
    st.write(f"You were £{abs(guess - actual):,} away.")
    if estimate is not None:
        st.write(f"The model guessed £{estimate:,.2f} and was £{abs(estimate - actual):,.2f} away.")

    button_label = "See final score" if index + 1 == len(LISTINGS) else "Next car"
    if st.button(button_label):
        st.session_state.challenge_round = index + 1
        st.rerun()
