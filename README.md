# DriveMyCar · used-car asking prices in Jordan

**Live app:** https://drivemycar-cyan.vercel.app

How well can a car's make, model, age, mileage and listed condition predict its asking price
on Jordanian marketplaces? This project cleans the 10,921 ads in JUCars-2024, compares seven models,
and serves a price with a calibrated range, a reliability level, an explanation and comparable ads.

**Headline result (model v2).** On 1,624 held-out ads that no cleaning, tuning or calibration step
ever saw, the improved model (Ridge with per-make/model/fuel/body depreciation slopes, blended with
a random forest) is off by a median of **10.6%**, versus **12.8%** for the original v1 pipeline
trained and scored on the same split. **63%** of estimates are within 15% of the asking price
(v1: 56%), MAE is 2,118 JOD (v1: 2,368). The 80% price ranges contained the real ask for 79.6% of
test cars. Full write-up: [`results/REPORT.md`](results/REPORT.md) · experiments:
[`results/EXPERIMENTS.md`](results/EXPERIMENTS.md) · exploration: [`results/EDA.md`](results/EDA.md)

| Metric (untouched test set) | Original v1 | Improved v2 |
|---|---:|---:|
| MAE | 2,368 JOD | 2,118 JOD |
| Median % error | 12.8% | 10.6% |
| Within 10% / 15% / 20% | 41.1% / 56.0% / 67.1% | 47.1% / 63.2% / 73.8% |
| R² (log price) | 0.887 | 0.903 |

> **Live site.** The static page on Vercel computes the estimate in the browser, which can only run a
> linear formula, so it runs **Ridge v2** (the blend minus the forest): median error **10.8%**, 63.1%
> within 15% on the same untouched test set, with its own calibrated ranges and reliability levels.
> The full blend (10.6%) runs in `app.py` (page + JSON API) and `predict.py`.

## Quick start

Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py                      # clean, select, test once, calibrate, save model (~2 min)
python experiments.py                # ablations, tuning, split/seed study, learning curve (~6 min)
python explore.py                    # exploratory charts and tables -> results/EDA.md
python export_web.py                 # rebuild the static Vercel page in web/
python -m pytest                     # 41 automated tests
python app.py                        # web app + JSON API -> http://127.0.0.1:8502
python predict.py --make toyota --model prius --year 2018 --mileage 85000 --ask 11000
```

![Web app](results/app.png)

In the web app you pick a body type, make, model, model year and mileage, and the estimate
updates as you go. Faded years have no ads for that model. The card on the right shows the
price, its 80% range, and real ads for the same model plotted on the same price line, so you can
see at a glance whether the estimate makes sense. The sidebar also opens a **Market** page (how the
most-listed models lose value, prices by fuel, the most-listed makes) and an **About** page
(accuracy on held-out ads, the four models compared, and the limits).
Fuel, condition and city are optional. A detail you leave out isn't treated as "unknown": the estimate averages over the real ads for that model, so a blank fuel on a Prius counts as mostly hybrid.

**Deploying.** The v2 model needs Python: run `app.py` behind any Python host (e.g. `gunicorn
app:app` on Render, Railway or a VPS); it serves the page and the JSON API from the same model
file. The Vercel project (Root Directory `web`, preset Other) serves a static page; nothing Python runs
there. `python export_web.py` writes `web/data.json` with Ridge v2's coefficients (including the
per-make/model depreciation slopes and each model's typical mix for details left blank) and
refuses to write if the browser formula differs from the scikit-learn model.
`tests/test_web_export.py` runs the page's own JavaScript in Node and checks price, range and
reliability against Python on 150 random cars.

From the command line:

```
2018 Toyota Prius · 85,000 km
  Estimated asking price: 12,200 JOD
  Likely range (80%):     10,000 JOD – 14,800 JOD
  Reliability:            high  (241 ads of this model in the data, 59 within 2 model years.)
  Your ask 11,000 JOD is within the estimated market range (-10% vs estimate).

  Why (vs an average listed car at 13,300 JOD):
    Make and model                  -20%
    Model year                      +17%
    ...
  Comparable 2024 ads (advertised prices, not sale prices):
    2018     90,000 - 99,999 km  Zarqa      12,500 JOD
    ...
```

More detail gives a better estimate. Every extra field is optional:

```bash
python predict.py --make "mercedes benz" --model e-class --year 2016 --mileage 200k+ \
    --fuel Gasoline --body-condition Good --paint "Partially repainted" --city Amman
python predict.py --list-makes
python predict.py --list-models kia
python predict.py --help
```

Typos get suggestions (`toyta` → `toyota`). The tool warns when a model has few ads in the
data or the year is outside the training range.

## Data

**JUCars-2024** (Thalji, Al-Balqa' Applied University), 10,921 ads collected during 2024
from OpenSooq, Dubizzle, Motory, AutoBeeb and Dooz, with 22 columns including fuel type,
body and paint condition, customs, licence and insurance status, and EV battery details.
Licensed CC BY 4.0. Included in [`data/`](data/) with its data dictionary.

- Dataset: https://data.mendeley.com/datasets/ddcz486x5t/2
- Data paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC13019964/

## Method

1. **Rule-based cleaning** (`features.py`): drop empty scraper rows, new cars, duplicates,
   missing prices, years outside 1980–2025 and prices outside 500–250,000 JOD.
2. **Untouched test set first** (`train.py`): 20% of ads, grouped so reposts of one car stay
   together, stratified by price decile, seed fixed in advance. Nothing below sees it.
3. **Junk-price filter** (`cleaning.py`): (a) any 2016+ car under 3,000 JOD (placeholders such as
   1,000 JOD on a 2023 Camry or G-Class); (b) asks below 1/3 or above 3x of comparable cars,
   only when a robust gradient-boosting model *and* Ridge v2 both agree out-of-fold, and only on
   the high side for models with 10+ ads so genuinely rare cars are kept. v1 filtered only the
   cheap side with one model, which kept 99,999 / 133,333 placeholders and, because placeholders
   dragged rare luxury models' estimates down, could not see them. Every flagged ad and its reason
   is in `results/flagged_listings.csv`. Test ads are judged by flaggers fitted on training ads.
4. **Model selection** by 5-fold grouped CV on the development rows: median baseline, v1 Ridge,
   Ridge v2, random forest, extra trees, gradient boosting and a blend. All predict log price.
   Ridge v2 adds per-make/model/fuel/body depreciation slopes, make×fuel and model×fuel effects and
   mileage transforms; settings come from `experiments.py` (ablation + random search).
5. **One test look** for the selected model and for the full v1 pipeline on the same rows,
   plus robustness checks on all test rows (including junk-flagged ones).
6. **Price ranges** per reliability level (high / medium / low, from how many comparable ads the
   model has), calibrated with split-conformal prediction on out-of-fold errors, checked on test.
7. **Explanations**: exact Shapley values over seven input groups (make & model, year, mileage,
   fuel, body, condition, paperwork/city/colour), computed from the trained model against an
   average listed car. They describe the model, not causes in the market.
8. **Final model** refitted on all clean rows and saved to `models/price_model.joblib` with its
   preprocessing, ranges, catalogue and metrics (`results/model_info.json`).

## JSON API (`app.py`)

| Endpoint | Purpose |
|---|---|
| `POST /api/predict` | `{"make","model","year","mileage_km" or "mileage_200k_plus", optional fuel_type, body_condition, paint, city, customs, ..., "asking_price", "explain"}` → estimate, range, reliability, explanation, comparable ads, price check |
| `GET /api/brands`, `GET /api/models/<make>` | valid makes and models (with ad counts and years) |
| `GET /api/health`, `GET /api/model-info` | status, version, test metrics, range calibration |

Inputs are validated (unknown categories, ranges, types), errors never leak internals,
POST endpoints are rate-limited per client (60/min), and every prediction is logged.

## Project files

| File | Purpose |
|---|---|
| `features.py` | Loading, rule-based cleaning, engineered features (inside the model pipeline) |
| `cleaning.py` | Placeholder / down-payment detection |
| `models.py` | All model definitions (v1 baseline, Ridge v2, trees, blend) |
| `reliability.py` | Reliability levels and conformal price ranges |
| `train.py` | Split, clean, select, test once, calibrate, report, save |
| `experiments.py` | Ablations, hyperparameter search, blend weights, split/seed study, learning curve |
| `predict.py` | Estimate, explanation, comparables, price check, command-line tool |
| `app.py`, `templates/index.html` | Web app (Flask) and JSON API |
| `export_web.py`, `web/` | Static page for Vercel, running Ridge v2 in the browser |
| `tests/` | pytest suite: cleaning, features, models, prediction, API |
| `data/` | JUCars-2024 raw CSV and data dictionary |
| `results/` | Reports, charts, cleaned and flagged listings, experiment CSVs |

## Adding data

`python train.py --data data/jucars_2024.csv --data new_ads.csv:2026` combines files with the
JUCars-2024 columns; `:2026` is the year the ads were collected (age is measured from it, and the
models can learn a market shift between years). The learning curve in EXPERIMENTS.md shows the
model is still improving with more ads, especially for rare models.

## Limitations

Ads are from 2024, so prices have since moved (EVs especially), and there are no listing dates for
a time-based test. These are asking prices, not sale prices. Mileage comes in 10,000 km bands with
one 200,000+ bucket. Trim, engine size, accident and service history, owners and options aren't in
the data, which caps accuracy. Models with under 10 ads (~19% median error), cars under 3,000 JOD
and cars over 50,000 JOD (under-priced by ~24% at the median) are the weakest segments; they get a
"low" reliability level and a wider range. XGBoost, LightGBM, CatBoost, Optuna and SHAP weren't
available in the build environment; scikit-learn equivalents and an exact Shapley implementation
were used instead.
