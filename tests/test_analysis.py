import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
from calibrate import cutoff, probabilities, reliability
from train import classifier


def test_probability_order_is_preserved():
    scores = np.array([[1.0, -2.0, 3.0], [0.5, 0.1, -0.9]])
    p = probabilities(scores, 0.25)
    np.testing.assert_allclose(p.sum(1), 1)
    np.testing.assert_array_equal(p.argmax(1), scores.argmax(1))


def test_conformal_small_sample():
    assert cutoff(np.eye(3), np.arange(3), 0.95) == 0


def test_conformal_quantile():
    p = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4]])
    assert cutoff(p, np.zeros(4, dtype=int), 0.6) == pytest.approx(0.7)


def test_reliability_perfect():
    assert reliability(np.eye(3), np.arange(3))["ece"] == 0


def test_batch_margin_decomposition(monkeypatch):
    model = classifier().fit(
        ["card missing", "cash pending", "close account"] * 4,
        ["card", "cash", "close"] * 4,
    )
    monkeypatch.setattr(api, "artifact", lambda: (model, 0.5))
    r = TestClient(api.app).post(
        "/analyze", json={"tickets": [{"text": "card missing"}, {"text": "###"}]}
    )
    assert r.status_code == 200
    a, b = r.json()
    e = a["explanation"]
    assert a["margin"] == pytest.approx(e["words"] + e["chars"] + e["bias"])
    assert b["unknown"] and b["review"]
    assert a["ranking"][0]["label"] == "card"


def test_batch_limit():
    assert (
        TestClient(api.app)
        .post("/analyze", json={"tickets": [{"text": "valid"}] * 65})
        .status_code
        == 422
    )
