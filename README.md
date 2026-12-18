# Intent Router

Which incoming support tickets can be routed automatically? A linear SVM ranks 77 English banking intents and sends ambiguous requests to a review queue. The API returns three candidates so an operator can see the alternatives.

## Results on 3,080 held-out tickets

| Decision rule | Accuracy | Coverage |
| --- | ---: | ---: |
| Always take the highest score | 90.42% | 100% |
| Require a validation-selected margin | 95.22% | 89.74% |

The selective policy sends **316 tickets** to review. Top-three recall is 96.53%. Adding character n-grams to word TF-IDF raises macro F1 from 0.882 to 0.904 on the same split. See [metrics](metrics.json) and [most frequent errors](confusions.csv). Five failed top-ups were classified as reversed top-ups.

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) from the repository root.

```bash
uv sync --locked
uv run pytest -q
uv run python train.py
uv run uvicorn api:app --port 8003
```

Open [the interactive API](http://127.0.0.1:8003/docs) to try the request below. Training downloads the data once, checks SHA-256 on every run and builds a local joblib artifact. Load only artifacts you trained yourself. Restart the API after retraining.

**POST `/route`**

```json
{"text":"My card has not arrived yet"}
```

The example routes to `card_arrival`. When `review` is true the primary intent is null. The margin is the difference between the two largest decision scores. It is not a probability.

## Evaluation design

[PolyAI BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) · Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807). The loader pins the upstream revision. Data stays outside Git.

1. Split the official training file by class with seed 42 into 8,002 fitting and 2,001 validation rows.
2. Fit both vectorizers and the classifier on the fitting rows. Sort validation margins and select the largest coverage reaching 95% accuracy, keeping tied margins together.
3. Freeze the model and threshold before scoring the official test set.

The validation target is an empirical operating point. New topics and languages may receive high scores. Before deployment, measure performance on out-of-domain traffic, audit per-class errors and recalibrate when ticket mix changes. This demo makes no account decisions.
