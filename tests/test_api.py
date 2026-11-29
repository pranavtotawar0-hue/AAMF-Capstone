import pytest
from fastapi.testclient import TestClient

import aamf.config as C


@pytest.fixture
def client():
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_health_and_predict(client):
    assert client.get("/health").json()["ok"]
    data = (C.SAMPLE_DIR / "cat_1.png").read_bytes()
    r = client.post("/predict", files={"file": ("cat_1.png", data, "image/png")})
    assert r.status_code == 200 and r.json()["primary_class"] == "cat"


def test_bad_upload_rejected(client):
    r = client.post("/predict", files={"file": ("x.png", b"garbage", "image/png")})
    assert r.status_code == 400
    r = client.post("/predict", files={"file": ("x.png", b"", "image/png")})
    assert r.status_code == 400


def test_attack_endpoint_and_dashboard_feeds(client):
    r = client.post("/predict/sample/dog_1.png", params={"mode": "pgd", "eps": 8 / 255}).json()
    assert r["severity"] == "HIGH" and r["simulator"]["linf_255"] <= 8.01
    s = client.get("/metrics/summary").json()
    assert s["severity_counts"]["HIGH"] == 1
    assert client.get("/alerts").json()["items"][0]["pred_id"] == r["pred_id"]
    assert client.get("/models").json()["primary_unchanged"] is True


def test_path_traversal_and_bad_params(client):
    assert client.post("/predict/sample/..%2F..%2Fmodels%2Fcifar10_cnn.pt").status_code == 404
    assert client.post("/predict/sample/dog_1.png", params={"mode": "pgd", "eps": 1.0}).status_code == 400


def test_operator_cannot_set_adv_threshold(client):
    before = client.get("/config").json()["live"]["thresholds"]
    client.put("/config", json={"adv_th": 0.2, "window_size": 64})
    after = client.get("/config").json()["live"]
    assert after["thresholds"] == before and after["window_size"] == 64


def test_retrain_flow(client):
    assert client.get("/retrain").json()["items"] == []
    assert client.post("/retrain/R-NOPE", json={"approve": True}).status_code == 404
