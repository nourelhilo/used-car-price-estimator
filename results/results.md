# DriveMyCar Jordan results

Loaded **10,921** listings and kept **8,144** across **83** makes.
Cleaning removed **1,864** without a used label, **302**
for invalid or missing fields, **399** outside the price range, and
**212** duplicates. The split used **6,515** training
and **1,629** held-out listings.

## Five-fold cross-validation on the training set

| Model | Mean MAE (JOD) |
|---|---:|
| Median baseline | 8,215.56 |
| Ridge regression | 4,402.09 |
| Random forest | 4,130.54 |

Selected **Random forest** by lowest mean validation MAE.

## Held-out test set

The baseline predicted JOD 10,100.00 for every car.

| Model | MAE (JOD) | RMSE (JOD) | R² |
|---|---:|---:|---:|
| Median baseline | 7,953.84 | 13,500.33 | -0.051 |
| Random forest | 4,098.80 | 8,620.93 | 0.571 |

The selected model reduced test MAE by JOD 3,855.04 (48.5%).

![Predicted versus actual asking prices](predicted_vs_actual.png)

## Held-out errors by mileage

| Mileage (km) | Listings | MAE (JOD) |
|---|---:|---:|
| 0–49,999 | 382 | 6,578.09 |
| 50,000–99,999 | 340 | 4,995.38 |
| 100,000–149,999 | 320 | 3,704.72 |
| 150,000–199,999 | 269 | 2,361.58 |
| 200,000+ | 318 | 2,028.02 |

Among bands with at least 30 test listings, the largest average error
was at **0–49,999 km** (JOD 6,578.09).
The smallest was at **200,000+ km** (JOD 2,028.02).
The bands may contain different mixes of makes and price levels.


![Test MAE by mileage band](errors_by_mileage.png)
