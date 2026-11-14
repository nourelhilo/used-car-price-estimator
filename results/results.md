# DriveMyCar Jordan results

Jordan Cars Market 2026 · Dataset published February 2026. Listing dates are unavailable.

Loaded **2,095** listings and kept **1,153** across **53** makes.
Cleaning removed **483** without a used label, **28**
for invalid or missing fields, **31** outside the price range, and
**400** duplicates. The split used **922** training
and **231** held-out listings.

## Five-fold cross-validation on the training set

| Model | Mean MAE (JOD) |
|---|---:|
| Median baseline | 8,965.97 |
| Ridge regression | 5,411.07 |
| Random forest | 5,814.66 |

Selected **Ridge regression** by lowest mean validation MAE.

## Held-out test set

The baseline predicted JOD 10,999.50 for every car.

| Model | MAE (JOD) | RMSE (JOD) | R² |
|---|---:|---:|---:|
| Median baseline | 8,872.66 | 14,175.20 | -0.090 |
| Ridge regression | 5,083.61 | 8,143.12 | 0.640 |

The selected model reduced test MAE by JOD 3,789.06 (42.7%).

![Predicted versus actual asking prices](predicted_vs_actual.png)

## Held-out errors by mileage

| Mileage (km) | Listings | MAE (JOD) |
|---|---:|---:|
| 0–49,999 | 42 | 5,539.73 |
| 50,000–99,999 | 56 | 5,386.25 |
| 100,000–149,999 | 50 | 5,327.98 |
| 150,000–199,999 | 33 | 5,126.04 |
| 200,000+ | 50 | 4,089.13 |

Among bands with at least 30 test listings, the largest average error
was at **0–49,999 km** (JOD 5,539.73).
The smallest was at **200,000+ km** (JOD 4,089.13).
The bands may contain different mixes of makes and price levels.


![Test MAE by mileage band](errors_by_mileage.png)
