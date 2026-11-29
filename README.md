# DriveMyCar · used-car asking prices in Jordan

**Live app:** https://drivemycar-cyan.vercel.app

DriveMyCar estimates what a used car is listed for on Jordanian marketplaces from its make, model,
year, mileage and (optionally) fuel, condition and city. Every estimate comes with a calibrated
price range, a reliability level, an explanation of what moved the price, and real comparable ads.
It is trained on the 10,921 ads in JUCars-2024.

**Result.** On 1,623 ads held out from the start (never used for cleaning, tuning or calibration),
the model, a Ridge regression with per-make/model/fuel/body depreciation slopes blended 70/30 with
a random forest, is off by a median of **10.8%**, against **12.8%** for a standard Ridge baseline
trained and scored on the same split. **63.5%** of estimates fall within 15% of the asking price
(baseline 56.8%). The 80% price ranges contained the real ask for 79.1% of test cars. An estimate
never rises with mileage, so 0 km is always the highest price for a car.

| Metric (untouched test set, 1,623 ads) | Baseline Ridge | DriveMyCar |
|---|---:|---:|
| MAE | 2,351 JOD | 2,117 JOD |
| RMSE | 5,635 JOD | 5,492 JOD |
| Median absolute error | 1,149 JOD | 947 JOD |
| MAPE | 20.0% | 17.4% |
| Median % error | 12.8% | 10.8% |
| R² (price / log price) | 0.785 / 0.889 | 0.796 / 0.904 |
| Within 5% / 10% / 15% / 20% | 21.4 / 41.2 / 56.8 / 67.8% | 25.1 / 46.5 / 63.5 / 73.8% |

Full write-up: [`results/REPORT.md`](results/REPORT.md) · every experiment:
[`results/EXPERIMENTS.md`](results/EXPERIMENTS.md) · data exploration: [`results/EDA.md`](results/EDA.md)

> **The live site** computes the estimate in the visitor's browser, which can run a formula but not
> a random forest, so it uses the Ridge part of the model: 10.9% median error and 62.4% within 15%
> on the same test set, with its own calibrated ranges. The full blend runs in `app.py` (web app +
> JSON API) and `predict.py`. A test runs the page's own JavaScript and checks it matches Python.

## Quick start

Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py                      # clean, split, select, test once, calibrate, save (~2 min)
python experiments.py                # ablation, tuning, split/seed study, learning curve (~7 min)
python explore.py                    # exploratory charts -> results/EDA.md
python export_web.py                 # rebuild and verify the static Vercel page in web/
python -m pytest                     # 46 automated tests
python app.py                        # web app + JSON API -> http://127.0.0.1:8502
python predict.py --make toyota --model prius --year 2018 --mileage 85000 --ask 11000
```

![Web app](results/app.png)

In the web app you pick a body type, make, model, model year and mileage, and the estimate updates
as you go. The card shows the price, its 80% range and real ads for the same model on one price
line. Fuel, condition and city are optional: a detail you leave out is not treated as "unknown";
the estimate averages over the real ads for that model, so a blank fuel on a Prius counts as mostly
hybrid. The sidebar also opens a **Market** page (how the most-listed models lose value, prices by
fuel, the most-listed makes) and an **About** page (accuracy, models compared, limits).

From the command line:

```
2018 Toyota Prius · 85,000 km
  Estimated asking price: 12,300 JOD
  Likely range (80%):     10,100 JOD – 14,900 JOD
  Reliability:            high  (241 ads of this model in the data, 59 within 2 model years.)
  Your ask 11,000 JOD is within the estimated market range (-10% vs estimate).

  Why (vs an average listed car at 11,000 JOD):
    Model year                      +25%
    Make and model                  -11%
    Fuel and battery                 -2%
    ...
  Comparable 2024 ads (advertised prices, not sale prices):
    2018     90,000 - 99,999 km  Zarqa      12,500 JOD
    ...
```

Every extra field is optional:

```bash
python predict.py --make "mercedes benz" --model e-class --year 2016 --mileage 200k+ \
    --fuel Gasoline --body-condition Good --paint "Partially repainted" --city Amman
python predict.py --list-makes
python predict.py --list-models kia
python predict.py --help
```

Typos get suggestions (`toyta` → `toyota`), and the tool warns when a model has few ads, the year is
outside the training range, or the mileage is unusually low for the car's age.

## Data

**JUCars-2024** (Thalji, Al-Balqa' Applied University): 10,921 ads collected during 2024 from
OpenSooq, Dubizzle, Motory, AutoBeeb and Dooz, with 22 columns including fuel type, body and paint
condition, customs, licence and insurance status, and EV battery details. Licensed CC BY 4.0.
Included in [`data/`](data/) with its data dictionary.

- Dataset: https://data.mendeley.com/datasets/ddcz486x5t/2
- Data paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC13019964/

## Method

1. **Rule-based cleaning** (`features.py`): drop empty scraper rows, new cars, duplicates, missing
   prices, years outside 1980–2025 and prices outside 500–250,000 JOD (8,773 ads left).
2. **Untouched test set first** (`train.py`): 20% of ads, grouped so reposts of one car stay
   together, stratified by price decile, seed 42 fixed in advance. Nothing below sees it.
3. **Junk prices** (`cleaning.py`): (a) any 2016+ car under 3,000 JOD (placeholders such as
   1,000 JOD on a 2023 Camry or G-Class), 489 ads; (b) asks below 1/3 (205 ads) or above 3x
   (34 ads) of comparable cars, only when a robust gradient-boosting model *and* Ridge v2 both agree
   out-of-fold, and on the high side only for models with 10+ ads so genuinely rare cars are kept.
   Every flagged ad and its reason is in `results/flagged_listings.csv`. Test ads are judged by
   flaggers fitted on training ads only. 8,045 ads remain.
4. **Mileage** (`features.py`): mileage is recorded in 10,000 km bands, so any mileage is snapped
   to its band. In the training data only, readings under 2,500 km a year on cars 4+ years old (a
   default the seller left; 10+ year-old cars "with under 10,000 km" list at a median 3,300 JOD)
   are replaced by typical mileage for the car's age (14,000 km a year).
5. **Model selection** by 5-fold grouped cross-validation on the development rows: median baseline,
   baseline Ridge, Ridge v2, random forest, extra trees, gradient boosting and the blend. All predict
   log price. Ridge v2 adds per-make/model/fuel/body depreciation slopes, make×fuel and model×fuel
   effects and mileage transforms. Settings come from `experiments.py` (ablation + random search).
6. **Never rises with mileage** (`models.MonotoneInMileage`): each car is also priced at every higher
   mileage band and at 200,000+, and the highest price is kept, so fewer kilometres never lowers the
   estimate. It is part of the model, so it is included in every reported number.
7. **One test look** for the chosen model and the baseline on the same rows, plus robustness checks
   on all test rows, including those flagged as junk (12.1% vs 14.0%).
8. **Price ranges** per reliability level (high / medium / low, from how many comparable ads exist),
   calibrated with split-conformal prediction on out-of-fold errors and checked on the test set
   (78.4% / 81.5% / 76.7% coverage for an 80% target).
9. **Explanations**: exact Shapley values over seven input groups (make & model, year, mileage,
   fuel, body, condition, paperwork/city/colour), computed from the trained model against an
   average listed car. They describe the model, not causes in the market.
10. **Final model** refitted on all clean ads and saved to `models/price_model.joblib` with its
    preprocessing, ranges, catalogue and metrics (`results/model_info.json`).

## JSON API (`app.py`)

| Endpoint | Purpose |
|---|---|
| `POST /api/predict` | `{"make","model","year","mileage_km" or "mileage_200k_plus", optional fuel_type, body_condition, paint, city, customs, ..., "asking_price", "explain"}` → estimate, range, reliability, explanation, comparable ads, price check |
| `GET /api/brands`, `GET /api/models/<make>` | valid makes and models (with ad counts and years) |
| `GET /api/health`, `GET /api/model-info` | status, version, test metrics, range calibration |
| `POST /api/estimate` | the endpoint the web page uses |

Inputs are validated (unknown categories, ranges, types), errors never leak internals, POST
endpoints are rate-limited per client (60/min), and every prediction is logged.

## Deploying

The Vercel project (Root Directory `web`, framework preset Other, no build step) serves a static
page; nothing Python runs there. `python export_web.py` writes `web/data.json` with Ridge v2's
coefficients (including the depreciation slopes and each model's typical mix for details left
blank) and refuses to write if the browser formula differs from the scikit-learn model. A push to
`main` redeploys. To serve the full blend online, run `app.py` on a Python host (for example
`gunicorn app:app` on Render, Railway or a VPS).

## Project files

| File | Purpose |
|---|---|
| `features.py` | Loading, rule-based cleaning, mileage handling, engineered features (inside the model pipeline) |
| `cleaning.py` | Placeholder / down-payment price detection |
| `models.py` | All model definitions (baseline Ridge, Ridge v2, trees, blend, mileage guarantee) |
| `reliability.py` | Reliability levels and conformal price ranges |
| `train.py` | Split, clean, select, test once, calibrate, report, save |
| `experiments.py` | Ablation, hyperparameter search, blend weights, split/seed study, learning curve |
| `predict.py` | Estimate, explanation, comparables, price check, command-line tool |
| `app.py`, `templates/index.html` | Web app (Flask) and JSON API |
| `export_web.py`, `web/` | Static page for Vercel, running Ridge v2 in the browser |
| `explore.py` | Exploratory data analysis |
| `tests/` | 46 pytest tests: cleaning, features, models, prediction, mileage, API, web page |
| `data/` | JUCars-2024 raw CSV and data dictionary |
| `results/` | Reports, charts, cleaned and flagged listings, experiment CSVs |

## Adding data

`python train.py --data data/jucars_2024.csv --data new_ads.csv:2026` combines files with the
JUCars-2024 columns; `:2026` is the year the ads were collected (age is measured from it, and the
models can learn a market shift between years). The learning curve in EXPERIMENTS.md shows the
model is still improving with more ads, especially for rare models.

## Limitations

- Ads are from 2024, so prices have since moved (EVs especially), and there are no listing dates
  for trend modelling or a time-based test.
- These are asking prices, not sale prices.
- Mileage comes in 10,000 km bands with one 200,000+ bucket. Within the same age, low-mileage cars
  were listed only slightly higher in these ads, so the low-mileage premium the model learns is small.
- Trim, engine size, accident and service history, owners and options are not in the data, which
  caps accuracy.
- Models with under 10 ads (~18.5% median error), cars under 3,000 JOD (~19%) and cars over
  50,000 JOD (under-priced by ~23% at the median) are the weakest segments; they get a "low"
  reliability level and a wider range.
- XGBoost, LightGBM, CatBoost, Optuna and SHAP weren't available in the build environment;
  scikit-learn equivalents and an exact Shapley implementation were used instead.
