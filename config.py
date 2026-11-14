from datetime import date
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "jordan_price_model.joblib"
SOURCE_URL = "https://data.mendeley.com/datasets/ddcz486x5t/2"
MARKET_2026_URL = "https://www.kaggle.com/datasets/alzyood95/jordan-cars-market-2026"
JUCARS_SOURCE = {
    "name": "JUCars-2024",
    "url": SOURCE_URL,
    "period": "Ads collected in 2024",
}
MARKET_2026_SOURCE = {
    "name": "Jordan Cars Market 2026",
    "url": MARKET_2026_URL,
    "period": "Dataset published February 2026. Listing dates are unavailable.",
}
FEATURES = ["make", "model", "year", "mileage"]
MIN_YEAR = 1900
MAX_YEAR = date.today().year + 1
