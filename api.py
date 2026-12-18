import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from calibrate import probabilities
from train import rank

app = FastAPI(title="Intent Router")


class Ticket(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    text: str = Field(min_length=3, max_length=1500)


@lru_cache
def artifact():
    try:
        return joblib.load("router.joblib")
    except FileNotFoundError as e:
        raise HTTPException(503, "Run train.py first") from e


@app.post("/route")
def route(ticket: Ticket):
    model, threshold = artifact()
    labels, gaps = rank(model, [ticket.text])
    accepted = threshold is not None and gaps[0] >= threshold
    return {
        "intent": str(labels[0, 0]) if accepted else None,
        "review": not accepted,
        "candidates": labels[0].tolist(),
        "margin": float(gaps[0]),
    }


CAL = json.loads(Path("calibration.json").read_text())


class Batch(BaseModel):
    tickets: list[Ticket] = Field(min_length=1, max_length=64)
    target: int = Field(default=95, ge=90, le=99)


@app.get("/policy")
def policy():
    model, _ = artifact()
    return {
        **CAL,
        "classes": model.classes_.tolist(),
        "metrics": json.loads(Path("metrics.json").read_text()),
    }


@lru_cache(maxsize=1)
def vocabulary(model):
    return model[0].transformer_list[0][1].get_feature_names_out()


def explain(model, features, first, second):
    # Sparse feature contributions to the top-two decision margin.
    words = vocabulary(model)
    svm = model[-1]
    ix = features.indices
    weights = (svm.coef_[first, ix] - svm.coef_[second, ix]) * features.data
    tokens = [
        {"term": str(words[i]), "delta": float(w)}
        for i, w in zip(ix, weights, strict=True)
        if i < len(words)
    ]
    return {
        "terms": sorted(tokens, key=lambda t: abs(t["delta"]), reverse=True)[:6],
        "chars": float(weights[ix >= len(words)].sum()),
        "words": float(weights[ix < len(words)].sum()),
        "bias": float(svm.intercept_[first] - svm.intercept_[second]),
    }


@app.post("/analyze")
def analyze(batch: Batch):
    model, _ = artifact()
    guard = next(
        (p["gap"] for p in CAL["policies"] if p["target"] == batch.target), None
    )
    x = model[0].transform([t.text for t in batch.tickets])
    scores = model[-1].decision_function(x)
    probs = probabilities(scores, CAL["temperature"])
    rows = []
    for i, prob in enumerate(probs):
        order = np.argsort(-prob)
        a, b = order[:2]
        gap = float(scores[i, a] - scores[i, b])
        rows.append(
            {
                "margin": gap,
                "unknown": x[i].nnz == 0,
                "review": guard is None or gap < guard or x[i].nnz == 0,
                "ranking": [
                    {"label": str(model.classes_[j]), "prob": float(prob[j])}
                    for j in order[:5]
                ],
                "set": [
                    str(model.classes_[j])
                    for j in order
                    if prob[j] >= CAL["sets"]["95"]["cutoff"]
                ],
                "explanation": explain(model, x[i], a, b),
            }
        )
    return rows


app.mount("/", StaticFiles(directory="web", html=True), name="studio")
