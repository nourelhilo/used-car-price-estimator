"""Five real listings from the Jordan model's original held-out split."""

LISTINGS = [
    ("hyundai", "avante limited", 2019, 134_999.5, 12_300),
    ("toyota", "prius limited", 2018, 84_999.5, 12_800),
    ("kia", "niro sx touring", 2020, 5_499.5, 15_900),
    ("bmw", "7 series 730", 2016, 134_999.5, 8_900),
    ("tesla", "model 3 standard", 2022, 54_999.5, 18_800),
]


def average_miss(guesses):
    return sum(abs(guess - car[-1]) for guess, car in zip(guesses, LISTINGS)) / len(LISTINGS)
