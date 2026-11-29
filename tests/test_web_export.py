"""The static page must compute the same estimate, range and reliability as the Python model."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_page_javascript_matches_python(bundle):
    import predict
    from app import CATALOGUE, CITIES, CONDITIONS, FUELS

    web = bundle["web_model"]
    web_bundle = dict(bundle, model=web["model"], bands=web["bands"])
    rng = np.random.default_rng(1)
    names = list(CATALOGUE)
    cars, expected = [], []
    for _ in range(150):
        model = names[rng.integers(len(names))]
        info = CATALOGUE[model]
        year = int(rng.choice(info["years"])) if rng.random() < .8 else int(rng.integers(1985, 2026))
        plus = bool(rng.random() < .15)
        km = 200000 if plus else int(rng.integers(0, 40) * 5000)
        fuel = str(rng.choice(FUELS)) if rng.random() < .5 else None
        cond = str(rng.choice(CONDITIONS)) if rng.random() < .5 else None
        city = str(rng.choice(CITIES)) if rng.random() < .5 else ""
        details = {k: v for k, v in (("fuel_type", fuel), ("body_condition", cond), ("city", city)) if v}
        py = predict.estimate(web_bundle, info["make"], model, year, None if plus else km, plus, None, details)
        cars.append({"model": model, "year": year, "mileage": km, "plus": plus,
                     "fuel": fuel, "condition": cond, "city": city})
        expected.append(py)
    res = subprocess.run(["node", str(ROOT / "tests" / "web_estimate.mjs")], input=json.dumps(cars),
                         capture_output=True, text=True, check=True)
    got = json.loads(res.stdout)
    for js, py in zip(got, expected):
        assert js["price"] == pytest.approx(py["price"], rel=1e-4)
        assert js["low"] == pytest.approx(py["low"], rel=1e-4)
        assert js["high"] == pytest.approx(py["high"], rel=1e-4)
        assert js["reliability"] == py["reliability"]


def test_page_reports_browser_model_metrics(bundle):
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    pct = bundle["web_model"]["test_metrics"]["Median % error"]
    assert f"within {pct:.0f}% of the asking price" in html
    assert "Ridge v2" in html
