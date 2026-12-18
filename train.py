import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

from dataset import fetch

ROOT = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/"
HASHES = {
    "train": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}


def load(split):
    name = f"{split}.csv"
    return pd.read_csv(fetch(name, ROOT + name, HASHES[split]))


def classifier(chars=True):
    features = [("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True))]
    if chars:
        features.append(
            (
                "chars",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True
                ),
            )
        )
    return make_pipeline(FeatureUnion(features), LinearSVC(C=2, random_state=42))


def choose_threshold(gap, correct, target=0.95):
    # Evaluate ties as one group so serving uses the same decision rule.
    order = np.argsort(-gap)
    precision = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    ends = np.r_[np.diff(gap[order]) != 0, True]
    eligible = np.flatnonzero(ends & (precision >= target))
    return float(gap[order[eligible[-1]]]) if eligible.size else None


def rank(model, texts):
    scores = model.decision_function(texts)
    indices = np.argsort(-scores, axis=1)[:, :3]
    best = np.take_along_axis(scores, indices, axis=1)
    return model.classes_[indices], best[:, 0] - best[:, 1]


def main():
    train, test = load("train"), load("test")
    fit, val = train_test_split(
        train, test_size=0.2, stratify=train.category, random_state=42
    )
    model = classifier().fit(fit.text, fit.category)
    labels, gaps = rank(model, val.text)
    threshold = choose_threshold(gaps, labels[:, 0] == val.category.to_numpy())
    baseline = classifier(False).fit(fit.text, fit.category)
    y = test.category.to_numpy()
    labels, gaps = rank(model, test.text)
    ok = labels[:, 0] == y
    accepted = gaps >= threshold if threshold is not None else np.zeros(len(y), bool)
    report = {
        "train": len(fit),
        "validation": len(val),
        "test": len(y),
        "classes": len(model.classes_),
        "words_macro_f1": f1_score(y, baseline.predict(test.text), average="macro"),
        "macro_f1": f1_score(y, labels[:, 0], average="macro"),
        "accuracy": ok.mean(),
        "top3": (labels == y[:, None]).any(axis=1).mean(),
        "threshold": threshold,
        "coverage": accepted.mean(),
        "accepted_accuracy": ok[accepted].mean() if accepted.any() else None,
        "review": int((~accepted).sum()),
    }
    errors = pd.DataFrame({"actual": y[~ok], "predicted": labels[~ok, 0]})
    errors.value_counts().head(10).to_csv("confusions.csv")
    Path("metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    joblib.dump((model, threshold), "router.joblib", compress=3)


if __name__ == "__main__":
    main()
