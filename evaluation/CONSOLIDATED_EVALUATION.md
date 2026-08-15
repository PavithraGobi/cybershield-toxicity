# CyberShield Tanglish — Consolidated Evaluation Report

**Use this file, not `outputs/metrics.json`, when writing report numbers.**
`outputs/metrics.json` scores the 5 category models against all 120
toxic rows — including the rows they were trained on (a deliberate
choice in `core/evaluation.py`, documented there, but not appropriate
to quote as "model performance" since it's optimistic by construction).
The numbers below come from `models/metrics.json`, which reproduces
the actual held-out 80/20 split (`random_state=42`) used at training
time. **Report these.**

## Dataset
- 241 total rows, 120 toxic, 0 duplicates, 0 missing values
- Held-out test set: 24 rows (from the 120 toxic rows), fixed split, `random_state=42`

## Task 1 — Toxic/Clean Gate (lexicon-based, ablation study)
`outputs/ablation_results.json` — 49-row held-out test (test_size=0.2, n=241)

| Condition | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Lexicon gate (used in production) | 0.939 | 1.000 | 0.875 | 0.933 |
| ML-only baseline | 0.837 | 0.833 | 0.833 | 0.833 |

**Finding:** the lexicon gate outperforms an ML-only baseline by 0.10 F1
on this dataset size, and — importantly — has zero false positives.
This is real evidence for the "why lexicon-first, not ML-first"
architecture decision in `predictor.py`, not just a design preference.

## Task 2 — Category Classifiers (held-out test, n=24)

| Category | Precision | Recall | F1 | Test positives | Reliable? |
|---|---|---|---|---|---|
| insult | 0.875 | 0.778 | 0.824 | 9 | ✅ |
| threat | 1.000 | 0.667 | 0.800 | 6 | ✅ |
| hate_speech | 1.000 | 0.333 | 0.500 | 3 | ⚠️ borderline (clears 15-positive rule, but only 3 test positives) |
| body_shaming | 1.000 | 0.500 | 0.667 | 2 | ❌ not reliable (10 training positives, below 15 threshold) |
| harassment | — | — | — | 2 | ❌ not reliable (8 training positives, below 15 threshold) |

**Honest framing for the report:** insult and threat are your two
defensible, report-ready categories. hate_speech is directionally
correct but built on too few test examples to claim confidently.
body_shaming and harassment should be presented as "lexicon-layer
detection works; ML category classification is a known limitation
addressed by architecture (weak-class downgrade → `review_needed`),
not swept under the rug."

## Why this matters for the verdict engine
`predictor.py`'s `weak_class_downgrade` rule automatically converts a
`toxic` verdict into `review_needed` when every category that fired is
in the unreliable set. This means the two weakest categories don't
silently produce overconfident `toxic` labels — verified live in
`tests/test_pipeline.py`.

## What NOT to quote in the report
- `outputs/metrics.json`'s "overall_metrics" (98% accuracy) — evaluated
  on training-inclusive data, not held-out
- Any per-category accuracy from that same file — same issue
