# Results: used-car asking prices in Jordan

Data: `jucars_2024.csv` (JUCars-2024, ads scraped during 2024 from OpenSooq, Dubizzle, Motory, AutoBeeb and Dooz). Prices are **asking** prices, not sale prices.

## Cleaning

| Step | Rows |
|---|---:|
| raw rows | 10,921 |
| empty scraper rows | 636 |
| new cars | 1,228 |
| exact duplicates | 17 |
| missing price | 231 |
| year outside 1980-2025 | 23 |
| price outside 500-250,000 JOD | 13 |
| after rule-based cleaning | 8,773 |
| ask under 1/3 of comparable cars (down payments, placeholders) | 706 |
| final rows | 8,067 |

The last filter compares each ad with an out-of-fold estimate (a model that never saw that ad). Asks below 1/3 of the estimate are almost always down payments, monthly instalments or placeholder prices such as 1,000 JOD for a 2023 Range Rover. They are listed in [`flagged_listings.csv`](flagged_listings.csv) for review. Unusually high asks are kept: spot checks showed they are mostly real luxury or rare cars.

Final data: **8,067** listings, 82 makes, 613 models. Split: 6,453 train / 1,614 test.

## Model selection (5-fold CV on the training split)

| Model | MAE (JOD) | Median abs. error (JOD) | Median % error | Within 15% | R² (log price) |
|---|---:|---:|---:|---:|---:|
| Median baseline | 8,270 | 5,500 | 50.0% | 14.5% | -0.014 |
| Ridge regression (log price) | 2,716 | 1,129 | 12.8% | 56.2% | 0.875 |
| Random forest (log price) | 2,780 | 1,085 | 12.4% | 56.7% | 0.867 |
| Gradient boosting (log price) | 2,886 | 1,168 | 13.3% | 54.7% | 0.867 |

Selected **Ridge regression (log price)** (lowest CV MAE).

## Held-out test set

| Model | MAE (JOD) | Median abs. error (JOD) | Median % error | Within 15% | R² (log price) |
|---|---:|---:|---:|---:|---:|
| Median baseline | 7,861 | 5,400 | 47.2% | 14.7% | -0.009 |
| Ridge regression (log price) | 2,369 | 1,152 | 12.1% | 58.1% | 0.888 |

The model cuts average error by **5,493 JOD (70%)** versus always guessing the median. Half of test cars are within **12.1%** of their asking price.

**Price range.** The estimate comes with an 80% range of -27% / +32%, taken from cross-validated errors on the training split. On the test set it contained the actual ask for **82.2%** of cars.

![Predicted vs actual](predicted_vs_actual.png)

![Error by price](error_by_price.png)

## What drives the estimate

Permutation importance: how much test MAE rises when one feature is shuffled.

| Feature | MAE increase (JOD) |
|---|---:|
| year | 4,930 |
| make | 3,200 |
| model | 1,868 |
| body_type | 261 |
| fuel_type | 158 |
| battery_range | 124 |
| color | 101 |
| battery_capacity | 77 |
| body_condition | 40 |
| license | 34 |
| mileage | 34 |
| seats | 28 |
| city | 21 |
| transmission | 19 |
| insurance | 9 |
| paint | 8 |
| customs | 1 |
| mileage_200k_plus | -0 |

![Feature importance](feature_importance.png)

## Limitations

- One year of ads (2024). Prices in 2025–26 will have moved, especially for EVs.
- Asking prices, not transaction prices; sellers often negotiate down.
- Mileage is only known in 10,000 km bands, and everything above 200,000 km is one bucket.
- Accident history, trim level and options are not in the data.
- The down-payment filter uses a model's idea of a fair price, so it can also remove a few genuine bargains (for example damaged cars sold cheaply). Test scores exclude those ads.
