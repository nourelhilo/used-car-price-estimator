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
- **Listings.** Open OpenSooq or Dooz for cars currently for sale. Filter the 1,153 archived ads in DriveMyCar by city, make, or model.
- **Price Challenge.** Guess five original asking prices from the Jordan model’s held-out set. Compare your average absolute miss with the model’s.

## Data and training

The bundled model uses Hamzeh Alfrhod’s **Jordan Cars Market 2026**, version 1, published on February 14, 2026. The export contains 2,095 Jordanian OpenSooq ads. It gives model years and asking prices, with no per-ad collection or listing dates. The model bundle contains cleaned fields from the dataset, credited under the CC BY-NC-SA 4.0 license listed in Kaggle’s metadata. [Dataset](https://www.kaggle.com/datasets/alzyood95/jordan-cars-market-2026) · [License](https://creativecommons.org/licenses/by-nc-sa/4.0/)

Download and extract `cars.csv` into `data` to reproduce the model and report.

```powershell
New-Item -ItemType Directory -Force data | Out-Null
curl.exe -fL "https://www.kaggle.com/api/v1/datasets/download/alzyood95/jordan-cars-market-2026" -o data/jordan-market.zip
Expand-Archive -LiteralPath data/jordan-market.zip -DestinationPath data -Force
.\.venv\Scripts\python.exe train.py --data data/cars.csv
```

For a fresher training run, provide a local UTF-8 CSV with `make,model,year,mileage,price` and at least 20 valid, distinct used listings. Use JOD and kilometers. Optional columns are `condition` (rows must be labeled `Used` when supplied), `city`, `mileage_text`, and `listing_date` in `YYYY-MM-DD` format. DriveMyCar shows the date range when dates are available. The earlier JUCars-2024 CSV is also supported. [JUCars-2024 v2](https://data.mendeley.com/datasets/ddcz486x5t/2)

1. **Clean.** Split the make from the vehicle title and keep the remaining model and trim text. Keep ads marked used, drop invalid or missing core fields, and collapse rows with identical make, model, year, mileage, and price. Convert mileage ranges to their midpoint for modeling and use 200,000 for the open-ended category. The table shows the original reported ranges.
2. **Filter prices.** Keep asks greater than 1,000 JOD and at most 200,000 JOD to reduce the effect of placeholder prices and extreme values. This rule also removes some genuine low-price or luxury ads.
3. **Compare.** Hold out 20% of the rows. Compare a median baseline, Ridge regression, and a random forest with five-fold cross-validation on the training rows. Each fold fits its own one-hot encoding and scaling. City is available for browsing and the model uses only the four vehicle details.
4. **Evaluate.** Refit the winner on the training split and score it and the baseline on the held-out rows. Ridge regression averaged **5,083.61 JOD** in absolute error versus **8,872.66 JOD** for the median baseline, a **42.7% reduction**. The test measures performance within this snapshot. [Results and plots](results/results.md)

## Project files

| File | Purpose |
|---|---|
| `train.py` | Cleans data, compares models, and generates the model and evaluation |
| `app.py` | Flask routes, prediction, filters, and game session |
| `game.py` | Five Jordanian challenge cars and scoring |
| `templates/` and `static/` | HTML templates, CSS, pixel-art scenery, and Pixelify Sans |
| `jordan_price_model.joblib` | Fitted pipeline, metadata, and cleaned listing fields |
| [`DEMO.md`](DEMO.md) | Class presentation and live demo |

Use the bundled model or one you trained yourself. Load joblib files only from sources you trust.

## Artwork

The start screen and map backgrounds were created with the built-in ImageGen tool. Pixelify Sans is bundled with its license. [Font source](https://github.com/google/fonts/tree/main/ofl/pixelifysans)

<details>
<summary>Artwork prompts</summary>

**arcade-sky.png**

> Create an original wide landscape (about 2:1 or 16:9) 1990s 16-bit side-scrolling driving game title-screen BACKGROUND asset. It is based on the visual direction of the earlier blue arcade reference: use a saturated uniform periwinkle-cobalt blue sky, with two chunky pale lavender and cyan pixel cloud groups at left and right edges, a chunky green pine at the lower left, a vivid pink/magenta boxy four-door vintage compact car in a strict side profile facing right centered at about 78% of image height, a grassy verge and dark gray pixel asphalt with roadside stone blocks at the very bottom. Use a consistent chunky pixel grid, crisp square steps, no blur, richly layered but flat colorful pixel palettes, readable dark outlines, retro console charm. Keep the middle upper sky flat blue and clear for actual HTML text/buttons, keep the car fully visible on narrow crops, keep the car/grass/road in the bottom quarter. No text, typography, logos, HUD, characters, shadows outside the scenery, watermarks, UI or buttons. This is a real app background. Landscape composition, crisp hand-placed pixel clusters.

**arcade-roadmap.png**

> Create an original pixel-art portrait background for a 5-stop used-car arcade road map. The provided image is a visual reference for style only. Bright lush lime and mint green grass terrain, square pixel texture, a charcoal road with cool grey curb and ivory pixel lane dashes winding in a wide readable S curve from bottom-left through the middle toward top-right. Add just a few pixel pine trees, little yellow flowers, and rocks, keeping the road prominent. An overhead 16-bit game level map with large visible pixels, playful saturated high contrast like the reference. Full-bleed landscape terrain, about 3:4 portrait. Important: output just the road and the world; NO text, NO text boxes, NO user interface, NO badges, NO map markers or numbered labels (the website overlays its five real level markers), no characters or cars, no gradient or blur. Original composition.

</details>
