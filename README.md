# Intent Router

**How much support traffic can a classifier handle before its mistakes become too expensive?** Compare routing policies, inspect the features behind ambiguous tickets and send a batch through a human review workflow across 77 English banking intents.

![Inbox showing an ambiguous card ticket and the contributions behind its routing decision](docs/preview.png)

## Run the demo

From the repository root with Python 3.12 and [uv](https://docs.astral.sh/uv/)

```bash
uv run --locked python demo.py
```

Open [the workspace](http://127.0.0.1:18103/) or [the API reference](http://127.0.0.1:18103/docs). The first run downloads checksum-verified data and trains locally. Load only joblib files you produced yourself. The UI is served by FastAPI with bundled fonts. No Node installation or cloud key is needed.

## Work the queue

1. Set a target from 90% to 99%. The policy strip displays measured test accuracy and coverage at that validation-selected threshold. The top-right curve tracks coverage as the target increases.
2. Open **Can I use my card in Japan?** Compare card acceptance with card not working. Each feature contributes its TF-IDF value times the difference between the two class weights. The word total, character total and intercept difference reconstruct the margin before rounding.
3. Add up to 64 fictional tickets at once. Correct a label or choose out of scope. Decisions stay in the tab until exported to JSON. Confirmations do not retrain the model.

`POST /analyze` takes a target and tickets, then returns top-five calibrated probabilities, explanations, 95% conformal sets and review flags. `GET /policy` exposes the threshold sweep and reliability bins. For example

```json
{"target":95,"tickets":[{"text":"Can I use my card in Japan?"}]}
```

## How reliable are the scores?

The model fits on 8,002 examples. Split the remaining 2,001 training examples into 1,000 for temperature scaling and 1,001 for conformal calibration. Temperature minimizes multiclass log loss. The conformal cutoff uses the finite-sample quantile of one minus the probability assigned to the true class. The routing threshold is selected separately on the whole validation set using raw margins.

| Test metric | Result |
| --- | ---: |
| Expected calibration error, softmax on raw scores | 78.52% |
| Expected calibration error, scaled scores | **2.39%** |
| Coverage of nominal 95% prediction sets | 94.25% |
| Mean labels in those sets | 1.21 |

ECE uses ten equal-width bins. Coverage of the label set and the fraction of tickets routed automatically answer different questions. Exchangeability can fail under distribution shift. For unknown vocabulary, the batch endpoint requests manual review. This does not detect every unrelated message.

Run `uv run python train.py` and then `uv run python calibrate.py` to rebuild the classifier and [calibration report](calibration.json) together. Restart the API after changing either artifact.

## Results on 3,080 held-out tickets

| Decision rule | Accuracy | Coverage |
| --- | ---: | ---: |
| Always take the highest score | 90.42% | 100% |
| Require a validation-selected margin | 95.22% | 89.74% |

The selective policy sends **316 tickets** to review. Top-three recall is 96.53%. Adding character n-grams to word TF-IDF raises macro F1 from 0.882 to 0.904 on the same split. See [metrics](metrics.json) and [most frequent errors](confusions.csv). Five failed top-ups were classified as reversed top-ups.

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

## Quality checks

```bash
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

With the demo running, test the interface in Chromium and regenerate the screenshot

```bash
uv run --with playwright python -m playwright install chromium --only-shell
uv run --with playwright python smoke.py
```

The smoke test checks desktop and narrow layouts. Use this application on loopback. It has no user authentication or multi-tenant isolation.
