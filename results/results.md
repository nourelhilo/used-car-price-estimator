# DriveMyCar results

Loaded **99,187** listings and kept **97,323** across **9** makes.
Cleaning removed **1** for invalid or missing values and
**1,863** as duplicates. The split used **77,858** training
and **19,465** held-out listings.

## Five-fold cross-validation on the training set

| Model | Mean MAE (GBP) |
|---|---:|
| Median baseline | £6,829.98 |
| Ridge regression | £2,684.31 |
| Random forest | £2,431.91 |

Selected **Random forest** by lowest mean validation MAE.

## Held-out test set

The baseline predicted £14,400.00 for every car.

| Model | MAE (GBP) | RMSE (GBP) | R² |
|---|---:|---:|---:|
| Median baseline | £6,785.23 | £10,056.76 | -0.054 |
| Random forest | £2,409.76 | £4,196.01 | 0.817 |

The selected model reduced test MAE by £4,375.47 (64.5%).

![Predicted versus actual asking prices](predicted_vs_actual.png)

## Held-out errors by mileage

| Mileage (miles) | Listings | MAE (GBP) |
|---|---:|---:|
| 0–24,999 | 12,278 | £2,762.93 |
| 25,000–49,999 | 5,172 | £1,914.59 |
| 50,000–74,999 | 1,412 | £1,605.91 |
| 75,000–99,999 | 439 | £1,350.83 |
| 100,000+ | 164 | £1,341.19 |

Among bands with at least 30 test listings, the largest average error
was at **0–24,999 miles** (£2,762.93).
The smallest was at **100,000+ miles** (£1,341.19).
The bands may contain different mixes of makes and price levels.


![Test MAE by mileage band](errors_by_mileage.png)
