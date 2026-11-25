# DriveMyCar · used-car asking prices in Jordan

**Live app:** https://drivemycar-cyan.vercel.app

How well can a car's make, model, age, mileage and listed condition predict its asking price
on Jordanian marketplaces? This project cleans about 11,000 ads from 2024, compares four models,
and ships a one-page web app plus a command-line tool that give a price **and** a likely range.

**Headline result.** On 1,614 held-out ads, the chosen model (Ridge regression on log price) is
off by a median of **12%** (mean absolute error 2,369 JOD), compared with 47% for always
guessing the median price. Its 80% price range contained the real ask for 82% of test cars.
Full write-up: [`results/REPORT.md`](results/REPORT.md) · exploration: [`results/EDA.md`](results/EDA.md)

## Quick start

Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py                      # clean data, compare models, write results/, save model (~40 s)
python explore.py                    # exploratory charts and tables -> results/EDA.md
python app.py                        # web app -> http://127.0.0.1:8502
python predict.py --make toyota --model prius --year 2018 --mileage 85000
```

![Web app](results/app.png)

In the web app you pick a body type, make, model, model year and mileage, and the estimate
updates as you go. Faded years have no ads for that model. The card on the right shows the
price, its 80% range, and real ads for the same model plotted on the same price line, so you can
see at a glance whether the estimate makes sense. The sidebar also opens a **Market** page (how the
most-listed models lose value, prices by fuel, the most-listed makes) and an **About** page
(accuracy on held-out ads, the four models compared, and the limits).
Fuel, condition and city are optional. A detail you leave out isn't treated as "unknown": the estimate averages over the real ads for that model, so a blank fuel on a Prius counts as mostly hybrid.

**Deploying on Vercel.** Import the repo at vercel.com/new and set **Root Directory** to `web`
(framework preset: Other). `web/vercel.json` turns off the build step, so Vercel serves the static
page; nothing Python runs on Vercel.

No Python server handy? `python export_web.py` writes a static copy to `web/`. The Ridge
model is a linear formula, so its coefficients go into `web/data.json` and the page computes the
same estimate in the browser. It's tested to match the Python model.

From the command line:

```
2018 Toyota Prius · 85,000 km
  Estimated asking price: 13,200 JOD
  Likely range (80%):     9,700 JOD – 17,300 JOD
  Note: Based on 2024 listings; today's asks may differ.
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
2. **Down-payment filter** (`train.py`): many ads list a deposit or a placeholder
   (for example 1,000 JOD for a 2023 Range Rover) as the price. Each ad is compared with an
   out-of-fold estimate from a robust model that never saw it, and asks below one third of
   that estimate are removed (706 ads, all saved in `results/flagged_listings.csv`).
3. **Model comparison**: median baseline, Ridge regression, random forest and gradient
   boosting, all predicting log price so errors are relative and estimates can't go negative.
   Selected by 5-fold cross-validation on the 80% training split only.
4. **Single test**: the selected model is scored once on the 20% held-out split.
5. **Price range**: the 10th–90th percentile of cross-validated errors, checked on the test set.
6. **Final model**: refit on all clean rows and saved to `models/price_model.joblib`.

## Project files

| File | Purpose |
|---|---|
| `features.py` | Loading, cleaning rules and feature preparation (shared) |
| `train.py` | Down-payment filter, model comparison, evaluation, plots, report, saved model |
| `explore.py` | Exploratory analysis: price distribution, depreciation, fuel, condition |
| `predict.py` | Estimation logic and command-line tool |
| `app.py`, `templates/index.html` | One-page web app (Flask) |
| `export_web.py` | Builds `web/`, a static copy of the app (no server) for GitHub Pages |
| `data/` | JUCars-2024 raw CSV and data dictionary |
| `results/` | Generated reports, charts, cleaned and flagged listings |
| `models/` | Trained model bundle (only load joblib files you trust) |

## Limitations

Ads are from 2024, so prices have since moved (EVs especially). These are asking prices,
not sale prices. Mileage comes in 10,000 km bands with one 200,000+ bucket. Trim, accident
history and options aren't in the data.
