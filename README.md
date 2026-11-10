# DriveMyCar · Jordan

DriveMyCar estimates asking prices for used cars in Jordan. The custom Flask app has a **price estimator**, a **city-filtered listings browser**, and a five-round **Price Challenge**. The model predicts Jordanian dinars (JOD) from make, model, year, and mileage in kilometers.

## Run locally

Install Python 3.12. Open PowerShell in this project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open [the local app](http://127.0.0.1:8502/). The included model and cleaned listings are ready to use. On macOS or Linux, use `python3.12 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `./.venv/bin/python`.

- **Estimator.** Choose a make, load its models, and enter the year and mileage. The default display currency is JOD. An optional currency code converts the result using a [Frankfurter reference rate](https://frankfurter.dev/) or a manually entered number of units per 1 JOD.
- **Listings.** Browse 8,144 cleaned ads from 14 cities. Filter by city, make, or model. These are historical asking prices from 2024 and the table does not track availability.
- **Price Challenge.** Guess five original asking prices from the Jordan model’s held-out set. Compare your average absolute miss with the model’s.

## Data and training

Nisrean Thalji’s **JUCars-2024** contains 10,921 Jordanian listings collected during 2024. The publisher provides it under CC BY 4.0. The model and listings browser use a cleaned subset. The original reported mileage text is shown in the browser when available. [JUCars-2024 v2 · Mendeley Data](https://data.mendeley.com/datasets/ddcz486x5t/2)

Download `cars_jordan.csv` from the source page and place it in `data`. To reproduce the model and report:

```powershell
New-Item -ItemType Directory -Force data | Out-Null
curl.exe -fL "https://data.mendeley.com/public-files/datasets/ddcz486x5t/files/7a360fd6-9bb5-49fd-8f9a-c1f8053d067a/file_downloaded" -o data/cars_jordan.csv
.\.venv\Scripts\python.exe train.py --data data/cars_jordan.csv
```

You can also use a local UTF-8 CSV with `make,model,year,mileage,price` and at least 20 valid, distinct used listings. Use JOD and kilometers. Optional columns are `condition` (rows must be labeled `Used` when supplied), `city`, and `mileage_text`.

1. **Clean.** Normalize make and model labels. Keep ads marked used, drop invalid or missing core fields, and collapse rows with identical make, model, year, mileage, and price. The source often represents mileage ranges with an approximate number. A standalone numeric mileage label such as `200,000` supplies the numeric value when the main mileage field is blank.
2. **Filter prices.** Keep asks greater than 1,000 JOD and at most 200,000 JOD. The source contains repeated 1,000 JOD asks for late-model luxury cars and several million-dinar outliers. This rule also removes some genuine low-price or luxury ads and cannot identify every placeholder.
3. **Compare.** Hold out 20% of the rows. Compare a median baseline, Ridge regression, and a random forest with five-fold cross-validation on the training rows. Each fold fits its own one-hot encoding and scaling. City is available for browsing and the model uses only the four vehicle details.
4. **Evaluate.** Refit the winner on the training split and score it and the baseline on the held-out rows. The random forest averaged **4,098.80 JOD** in absolute error versus **7,953.84 JOD** for the median baseline, a **48.5% reduction**. The snapshot measures performance on historical ads. Asking prices and listing coverage can change with the market. [Results and plots](results/results.md)

## Project files

| File | Purpose |
|---|---|
| `train.py` | Cleans data, compares models, and generates the model and evaluation |
| `app.py` | Flask routes, prediction, filters, and game session |
| `game.py` | Five Jordanian challenge cars and scoring |
| `templates/` and `static/` | HTML templates, CSS, and the pixel-art illustration |
| `jordan_price_model.joblib` | Fitted pipeline, metadata, and cleaned listing fields |
| [`DEMO.md`](DEMO.md) | Class presentation and live demo |

Use the bundled model or one you trained yourself. Load joblib files only from sources you trust.
