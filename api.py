from functools import lru_cache

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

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
