"""Fit temperature on one split, construct conformal label sets on another."""

import json
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.model_selection import train_test_split

from train import choose_threshold, load


def probabilities(scores, temp):
    return softmax(scores / temp, axis=1)


def tune(scores, targets):
    def loss(t):
        return -log_softmax(scores / t, axis=1)[np.arange(len(targets)), targets].mean()

    return float(minimize_scalar(loss, bounds=(0.01, 5), method="bounded").x)


def cutoff(prob, targets, level):
    # Include every label with p >= the lower-tail order statistic.
    true_p = prob[np.arange(len(targets)), targets]
    k = int(np.ceil((len(targets) + 1) * level))
    return float(np.sort(true_p)[-k]) if k <= len(targets) else 0.0


def reliability(prob, y):
    correct = prob.argmax(1) == y
    confidence = prob.max(1)
    bins = np.minimum(9, (confidence * 10).astype(int))
    rows = []
    for i in np.unique(bins):
        mask = bins == i
        rows.append(
            {
                "bin": int(i),
                "n": int(mask.sum()),
                "confidence": float(confidence[mask].mean()),
                "accuracy": float(correct[mask].mean()),
            }
        )
    return {
        "bins": rows,
        "ece": sum(abs(r["confidence"] - r["accuracy"]) * r["n"] for r in rows)
        / len(y),
    }


def measure(model, frame):
    return model.decision_function(frame.text), np.searchsorted(
        model.classes_, frame.category.to_numpy()
    )


def main():
    train = load("train")
    _, val = train_test_split(
        train, test_size=0.2, stratify=train.category, random_state=42
    )
    tune_set, cal_set = train_test_split(
        val, test_size=0.5, stratify=val.category, random_state=7
    )
    model, _ = joblib.load("router.joblib")
    a, b = measure(model, tune_set)
    temp = tune(a, b)
    scores, y = measure(model, cal_set)
    cal = probabilities(scores, temp)
    test, labels = measure(model, load("test"))
    prob = probabilities(test, temp)
    report = {
        "temperature": temp,
        "before": reliability(probabilities(test, 1), labels),
        "after": reliability(prob, labels),
        "sets": {},
        "policies": [],
    }
    for level in (80, 90, 95, 99):
        threshold = cutoff(cal, y, level / 100)
        included = prob >= threshold
        report["sets"][str(level)] = {
            "cutoff": threshold,
            "coverage": float(included[np.arange(len(labels)), labels].mean()),
            "size": float(included.sum(1).mean()),
            "empty": int((included.sum(1) == 0).sum()),
        }

    def margins(x):
        ordered = np.sort(x, axis=1)
        return ordered[:, -1] - ordered[:, -2]

    all_scores = np.vstack([a, scores])
    correct = all_scores.argmax(1) == np.r_[b, y]
    for target in range(90, 100):
        gap = choose_threshold(margins(all_scores), correct, target / 100)
        if gap is None:
            continue
        selected = margins(test) >= gap
        if selected.any():
            report["policies"].append(
                {
                    "target": target,
                    "gap": gap,
                    "coverage": float(selected.mean()),
                    "accuracy": float(
                        (test.argmax(1)[selected] == labels[selected]).mean()
                    ),
                }
            )
    Path("calibration.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
