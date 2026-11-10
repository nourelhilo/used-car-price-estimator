from datetime import date
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "car_price_model.joblib"
FEATURES = ["make", "model", "year", "mileage"]
MIN_YEAR = 1900
MAX_YEAR = date.today().year + 1
