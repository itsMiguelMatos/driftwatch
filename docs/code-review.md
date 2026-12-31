# Engineering code review

## Findings and remediation

Concurrent writers could race between SELECT and INSERT. Acquire the SQLite write reservation before checking existing rows, preserving idempotent retry semantics across connections. Remaining risk: event-time cutoffs do not reconstruct ingestion-time history for backfilled labels.

## Verification

Run `python -m unittest discover -s tests -v` from the repository root. Regression tests are included in this change. Execution has not been verified during this review.
