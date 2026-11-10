"""Five real listings from the Jordan model's original held-out split."""

LISTINGS = [
    ("hyundai", "avante", 2017, 14_999, 11_000),
    ("toyota", "prius", 2014, 114_999, 7_500),
    ("kia", "niro", 2020, 74_999, 16_500),
    ("bmw", "3 series", 2016, 94_999, 10_500),
    ("tesla", "model 3", 2021, 54_999, 17_990),
]


def average_miss(guesses):
    return sum(abs(guess - car[-1]) for guess, car in zip(guesses, LISTINGS)) / len(LISTINGS)
