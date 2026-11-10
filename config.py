from datetime import date
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "jordan_price_model.joblib"
SOURCE_URL = "https://data.mendeley.com/datasets/ddcz486x5t/2"
FEATURES = ["make", "model", "year", "mileage"]
MIN_YEAR = 1900
MAX_YEAR = date.today().year + 1
