# Driftwatch

**A model can keep returning predictions while quietly becoming wrong.**

Driftwatch is a local machine-learning observability system that separates distribution drift from measured model quality. It includes trainable logistic regression, persistent prediction and outcome records, event-time evaluation windows and an HTML review report. No model API, cloud account, or GPU is needed.

![Synthetic model degradation: observed cohort evidence](docs/evidence.svg)

[Review report](docs/cohort.html) · [Raw metrics](docs/cohort.json) · [Tests](tests/test_core.py)

[Engineering code review](docs/code-review.md) · [Regression tests](tests/test_review_regressions.py)

## What happens when labels arrive late?

Imagine a classification service whose upstream data changes and whose ground truth is recorded only later. Comparing predictions made today to all labels currently in the database produces an unfair and sometimes misleading result.

Driftwatch selects predictions by event time, then joins only labels available at a specified evaluation cutoff. This lets an investigator reproduce a historical report even after additional labels have arrived.

The demonstration trains a real binary classifier on 1,200 generated training rows, then monitors two 500-prediction cohorts. The simulated production data has a shifted input distribution and a deliberately changed relationship between features and outcomes.

| Measurement | Reference | Production |
| :--- | ---: | ---: |
| Predictions | 500 | 500 |
| Labels available | 500 | 333 |
| Accuracy on available labels | 78.6% | 13.5% |
| Brier loss | 0.149 | 0.738 |
| Label coverage | 100% | 66.6% |

The severe degradation is intentionally synthetic, not a model-quality claim about real customers.

## Run

Python 3.10+, standard library only.

```sh
python driftwatch.py --demo --db demo.sqlite --output report.json
python -m unittest discover -s tests -v
```

Open `report.html`. The SQLite database persists data across runs.

For your own model, ingest its predictions and outcomes with the Python interface:

```python
from driftwatch import Store

store = Store("predictions.sqlite")
store.record("request-42", 100, "fraud-v1", .83, {"amount": 540.0})
store.label("request-42", 160, 1)
store.close()
```

You can also ingest JSONL without embedding the library. Prediction lines contain `id`, `ts`, `model`, `score`, `features`; label lines contain `id`, `ts`, `outcome`.

```sh
python ingest.py predictions predictions.jsonl --db predictions.sqlite
python ingest.py labels outcomes.jsonl --db predictions.sqlite
```

Import is row-transactional. If a malformed row stops an import, earlier valid rows stay committed; retrying identical input is safe.

Then compare event-time windows at a cutoff using one model version:

```sh
python driftwatch.py --db predictions.sqlite --model fraud-v1 \
  --reference 0 1000 --current 1000 2000 --as-of 2200
```

Both cohorts must contain records. Timestamps are integer units chosen consistently by the caller.

## Architecture

```mermaid
flowchart TD
  A[Prediction service] --> B[SQLite prediction journal]
  C[Delayed outcomes] --> D[SQLite label journal]
  B --> E[Event-time cohort join]
  D --> E
  E --> F[Drift and quality metrics]
  F --> G[Local review report]
```

The journals use primary keys for idempotent retries and refuse conflicting duplicates. Labels cannot predate their predictions. An index on model and timestamp bounds the cohort query.

The included classifier standardizes numeric inputs and minimizes binary cross-entropy with full-batch gradient descent. Its learned parameters are ordinary Python data; external models can replace it by calling the same prediction journal.

## Drift mathematics

Reference quantiles define histogram bins, including the open-ended tails. Both cohorts use those same bins, with a half-count added to each bin to stabilize zero-frequency comparisons. Jensen–Shannon divergence in base 2 compares the resulting distributions; values lie between zero and one.

The demo triggers warnings at 0.08, finding feature utilization (0.345) and prediction score (0.324) shifted, while tenure remains relatively stable (0.005).

Accuracy uses a 0.5 decision threshold. The Brier loss is the mean squared difference between predicted probability and binary outcome. Both metrics exclude missing labels explicitly rather than treating them as negatives. A cohort smaller than 100 observations is marked insufficient for the default drift alert policy.

## What this does not prove

- Feature drift is not automatically concept drift; labeled evidence is necessary.
- A partially labeled cohort can be biased by which outcomes arrive early.
- The histogram threshold is a configurable heuristic, not a statistical significance test.
- The demonstration uses synthetic observations. No real-world dataset or fairness claims.
- This is a numeric binary-classification monitor, not a general MLOps platform. It uses a local SQLite connection per store instance, and assumes serialized writes through that instance.

## Files

`driftwatch.py` contains training, prediction, journaling and analysis. `report.py` renders the review page. The test suite checks learning, divergence, delayed labels, duplicate conflicts and sample-size gating.

MIT licensed.
