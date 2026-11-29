import pytest

CAR = {"make": "toyota", "model": "prius", "year": 2018, "mileage_km": 85000}


def test_health_and_info(client):
    assert client.get("/api/health").get_json()["status"] == "ok"
    info = client.get("/api/model-info").get_json()
    assert info["test_metrics"]["Median % error"] > 0 and "price_ranges" in info


def test_brands_and_models(client):
    brands = client.get("/api/brands").get_json()["brands"]
    assert any(b["key"] == "toyota" for b in brands)
    models = client.get("/api/models/toyota").get_json()["models"]
    assert any(m["key"] == "toyota prius" for m in models)
    assert client.get("/api/models/nope").status_code == 404


def test_predict_full(client):
    r = client.post("/api/predict", json={**CAR, "fuel_type": "Hybrid", "asking_price": 11000})
    assert r.status_code == 200
    body = r.get_json()
    assert body["range_jod"]["low"] < body["estimate_jod"] < body["range_jod"]["high"]
    assert body["reliability"]["level"] in {"high", "medium", "low"}
    assert body["explanation"]["contributions"] and body["comparable_ads"]
    assert body["price_check"]["verdict"]
    assert body["price_type"] == "advertised asking price"


def test_predict_200k_plus_without_explanation(client):
    r = client.post("/api/predict", json={"make": "kia", "model": "kia cerato", "year": 2012,
                                          "mileage_200k_plus": True, "explain": False})
    assert r.status_code == 200 and "explanation" not in r.get_json()


@pytest.mark.parametrize("bad", [
    {},
    {**CAR, "make": "unicorn"},
    {**CAR, "model": "not-a-model"},
    {**CAR, "year": "abc"},
    {**CAR, "year": 1800},
    {**CAR, "mileage_km": -1},
    {k: v for k, v in CAR.items() if k != "mileage_km"},
    {**CAR, "fuel_type": "Steam"},
    {**CAR, "seats": "many"},
    {**CAR, "asking_price": -5},
])
def test_predict_rejects_bad_input(client, bad):
    r = client.post("/api/predict", json=bad)
    assert r.status_code == 400 and "error" in r.get_json()


def test_predict_rejects_non_json(client):
    assert client.post("/api/predict", data="hello", content_type="text/plain").status_code == 400


def test_rate_limit(client, monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "RATE_LIMIT", 2)
    app_module._hits.clear()
    codes = [client.post("/api/predict", json={**CAR, "explain": False}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    app_module._hits.clear()


def test_legacy_ui_endpoint_still_works(client):
    r = client.post("/api/estimate", json={"model": "toyota prius", "year": 2018, "mileage": 85000})
    assert r.status_code == 200 and r.get_json()["price"] > 0
