import numpy as np
from fastapi.testclient import TestClient

import api
from train import choose_threshold, classifier

client = TestClient(api.app)


def test_ties_are_indivisible():
    assert choose_threshold(np.array([1.0, 1.0]), np.array([True, False])) is None


def test_maximal_coverage():
    assert (
        choose_threshold(np.array([0.1, 0.4, 0.7]), np.array([False, True, True]))
        == 0.4
    )


def test_validation():
    assert client.post("/route", json={"text": "   "}).status_code == 422


def test_manual_review(monkeypatch):
    model = classifier().fit(
        ["card missing", "cash pending", "close account"] * 3,
        ["card", "cash", "close"] * 3,
    )
    monkeypatch.setattr(api, "artifact", lambda: (model, None))
    response = client.post("/route", json={"text": "card missing"}).json()
    assert response["review"] and response["intent"] is None
    assert response["candidates"][0] == "card"
