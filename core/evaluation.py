"""
Module 17 (part 1): Evaluation Engine

Computes evaluation metrics for the 5 Task 2 category models
(insult, threat, hate_speech, body_shaming, harassment) trained in
module14_train_category_models.py.

Reuses, not re-trains:
  - The 5 saved model_path entries already live in models/metrics.json
    (written by Module 14), so this module loads those exact pickles
    rather than re-fitting anything.
  - The shared tfidf_task2.pkl vectorizer, same as predictor.py uses
    at inference time - this keeps evaluation features identical to
    what the models actually see in production.
  - data/multilabel_dataset.csv as the labeled source, same file
    Module 14 trained from, filtered the same way (is_toxic == 1
    rows only, since these are toxic-only category classifiers).

Provides:
    accuracy, precision, recall, F1            (per category + overall)
    confusion matrix                            (per category)
    per-category metrics report                 (dict, JSON-friendly)
    Tanglish-only metrics slice                  (per the Module 17 spec)

Tanglish-only metric rule (explicit, not a heuristic):
    - If the dataset has a "language" column, filter to rows where
      language is one of {"ta", "tanglish", "code_mixed"} and compute
      metrics on that subset.
    - If no "language" column exists (true for the current dataset),
      fall back to the full dataset and label the result clearly as
      "Tanglish metrics (fallback: entire dataset)" so nothing is
      silently misrepresented as a filtered subset when it isn't.
    No language heuristics are built and the source CSVs are never
    modified by this module.
"""

import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = os.path.join(BASE_DIR, "data", "multilabel_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")

CATEGORIES = ["insult", "threat", "hate_speech", "body_shaming", "harassment"]

# Values in a "language" column that count as Tanglish / code-mixed,
# per the explicit rule above. Not used unless the column is present.
TANGLISH_LANGUAGE_VALUES = {"ta", "tanglish", "code_mixed"}

TANGLISH_FALLBACK_LABEL = "Tanglish metrics (fallback: entire dataset)"
TANGLISH_FILTERED_LABEL = "Tanglish metrics (filtered by language column)"


def _load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def _load_artifacts():
    """Load the shared TF-IDF vectorizer and the 5 saved category
    models. Mirrors predictor.py's loading, kept independent here so
    evaluation.py has no runtime dependency on the Streamlit pages."""
    tfidf = joblib.load(os.path.join(MODELS_DIR, "tfidf_task2.pkl"))
    models = {}
    for cat in CATEGORIES:
        model_path = os.path.join(MODELS_DIR, f"task2_{cat}_model.pkl")
        models[cat] = joblib.load(model_path)
    return tfidf, models


def _confusion_matrix_dict(y_true, y_pred) -> dict:
    """Confusion matrix as a labeled dict instead of a bare 2x2 list,
    so callers (evaluation_page.py, export_reports.py) don't need to
    remember sklearn's [ [tn, fp], [fn, tp] ] ordering by heart."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "true_negative": int(cm[0][0]),
        "false_positive": int(cm[0][1]),
        "false_negative": int(cm[1][0]),
        "true_positive": int(cm[1][1]),
    }


def _category_metrics(model, tfidf, df: pd.DataFrame, category: str) -> dict:
    """Run one category's model over the given (already toxic-only)
    rows and compute accuracy/precision/recall/F1 + confusion matrix."""
    if len(df) == 0 or category not in df.columns:
        return {
            "n_rows": 0,
            "n_positive": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "confusion_matrix": None,
            "note": "No rows available to evaluate.",
        }

    y_true = df[category].astype(int).tolist()
    X = tfidf.transform(df["comment_text"])
    y_pred = model.predict(X).tolist()

    return {
        "n_rows": int(len(df)),
        "n_positive": int(sum(y_true)),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "confusion_matrix": _confusion_matrix_dict(y_true, y_pred),
    }


def _overall_metrics(per_category: dict) -> dict:
    """Macro-average across categories that had rows to evaluate, so
    one empty/skipped category can't silently zero out the others."""
    scored = [m for m in per_category.values() if m["accuracy"] is not None]
    if not scored:
        return {"accuracy": None, "precision": None, "recall": None, "f1": None}

    def _avg(key):
        return round(sum(m[key] for m in scored) / len(scored), 4)

    return {
        "accuracy": _avg("accuracy"),
        "precision": _avg("precision"),
        "recall": _avg("recall"),
        "f1": _avg("f1"),
    }


def evaluate_categories(df: pd.DataFrame, tfidf, models: dict) -> dict:
    """Per-category metrics + macro-averaged overall metrics for the
    given (already toxic-only) dataframe slice."""
    per_category = {
        cat: _category_metrics(models[cat], tfidf, df, cat) for cat in CATEGORIES
    }
    return {
        "overall": _overall_metrics(per_category),
        "categories": per_category,
    }


def _tanglish_slice(df: pd.DataFrame) -> tuple:
    """Returns (subset_df, label) per the explicit Tanglish rule:
    filter by a 'language' column if present, otherwise fall back to
    the full dataset with an honest fallback label."""
    if "language" in df.columns:
        mask = df["language"].astype(str).str.lower().isin(TANGLISH_LANGUAGE_VALUES)
        return df[mask].reset_index(drop=True), TANGLISH_FILTERED_LABEL
    return df, TANGLISH_FALLBACK_LABEL


def run_full_evaluation() -> dict:
    """Single entry point used by export_reports.py and
    evaluation_page.py. Loads data + artifacts once, evaluates the
    full toxic-only set, then the Tanglish-only slice.

    Returns a JSON-serializable dict:
        {
          "n_total_rows": ...,
          "n_toxic_rows": ...,
          "full": { "overall": {...}, "categories": {...} },
          "tanglish": {
              "label": "...",
              "overall": {...},
              "categories": {...}
          }
        }
    """
    df = _load_dataset()
    tfidf, models = _load_artifacts()

    toxic_df = df[df["is_toxic"] == 1].reset_index(drop=True)
    full_results = evaluate_categories(toxic_df, tfidf, models)

    tanglish_df, tanglish_label = _tanglish_slice(toxic_df)
    tanglish_results = evaluate_categories(tanglish_df, tfidf, models)
    tanglish_results["label"] = tanglish_label
    tanglish_results["n_rows_in_slice"] = int(len(tanglish_df))

    return {
        "n_total_rows": int(len(df)),
        "n_toxic_rows": int(len(toxic_df)),
        "full": full_results,
        "tanglish": tanglish_results,
    }


def _reproduce_test_split(toxic_df: pd.DataFrame, tfidf, category: str):
    """Reproduces the EXACT held-out test split module14_train_category_models.py
    used when training this category's model - same X_all (from the
    already-fit tfidf_task2.pkl, not refit here), same
    train_test_split(test_size=0.2, random_state=42, stratify=y) call,
    same fallback to non-stratified on a ValueError (a class too small
    to stratify).

    This is NOT the same data evaluate_categories()/run_full_evaluation()
    above score against - those deliberately evaluate on the FULL
    120-row toxic set (including rows the model was trained on), which
    is appropriate for the existing precision/recall/F1 report but
    would make calibration look artificially good if reused here -
    a model is always more "confident and correct" on data it was
    trained on. Calibration specifically needs the held-out test rows
    the model never saw during training, hence this separate function.

    Verified by direct comparison against metrics.json's recorded
    test_set_positives for all 5 categories (9/6/3/2/2) - confirms this
    is really the same split module14_train_category_models.py used,
    not a similar-looking one that happens to share the same
    random_state.

    Returns (X_test, y_test) - y_test as a plain list of ints.
    """
    y = toxic_df[category]
    X_all = tfidf.transform(toxic_df["comment_text"])
    try:
        _, X_test, _, y_test = train_test_split(
            X_all, y, test_size=0.2, random_state=42, stratify=y
        )
    except ValueError:
        _, X_test, _, y_test = train_test_split(
            X_all, y, test_size=0.2, random_state=42
        )
    return X_test, y_test.astype(int).tolist()


# Below this many positive examples in the held-out test set, a
# calibration curve is mostly noise - reported anyway (never hidden),
# but every output below carries this caveat explicitly rather than
# applying it only to the categories that look obviously thin. Matches
# module14_train_category_models.py's own MIN_RELIABLE_POSITIVES_FOR_SPLIT_EVAL
# threshold (15) so "reliable enough to report calibration on" uses
# the same bar the training script already uses for precision/recall.
MIN_TEST_POSITIVES_FOR_CALIBRATION = 15


def compute_calibration(model, X_test, y_test, n_bins: int = 5) -> dict:
    """Reliability-diagram calculation: bins predictions by their
    predicted probability of the positive class, then compares the
    MEAN PREDICTED probability in each bin against the ACTUAL fraction
    of positives in that bin. A well-calibrated model has these two
    numbers close together in every bin (e.g. among predictions given
    ~70% confidence, ~70% really are positive); a model that's
    systematically over- or under-confident shows a gap.

    n_bins=5 bins of width 0.2 ([0-0.2), [0.2-0.4), ... [0.8-1.0]) -
    this is the standard reliability-diagram bucketing, not a new
    calculation - grouping + averaging on data already loaded as a
    DataFrame/array, same level of complexity as the precision/recall
    already computed above.

    Returns a dict with a "bins" list (one entry per non-empty bin:
    bin_range, mean_predicted, actual_fraction, n_samples) and an
    "interpretation" field - the latter MUST be read alongside
    n_test_positives, since a 5-bin curve built from very few positive
    examples is not the same kind of evidence as one built from many,
    even if the shape of the curve looks identical.
    """
    n_test_positives = int(sum(y_test))
    n_test_total = len(y_test)

    if n_test_total == 0:
        return {
            "bins": [],
            "n_test_positives": 0,
            "n_test_total": 0,
            "interpretation": "No test rows available - cannot compute calibration.",
            "low_sample_warning": True,
        }

    proba = model.predict_proba(X_test)[:, 1]
    bin_edges = [i / n_bins for i in range(n_bins + 1)]

    bins = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        # Last bin is inclusive on both ends so a probability of
        # exactly 1.0 isn't silently dropped from every bin.
        if i == n_bins - 1:
            in_bin = [(p, y) for p, y in zip(proba, y_test) if lo <= p <= hi]
        else:
            in_bin = [(p, y) for p, y in zip(proba, y_test) if lo <= p < hi]

        if not in_bin:
            continue

        bin_probas = [p for p, _ in in_bin]
        bin_labels = [y for _, y in in_bin]
        bins.append({
            "bin_range": f"[{lo:.1f}, {hi:.1f}{']' if i == n_bins - 1 else ')'}",
            "mean_predicted": round(sum(bin_probas) / len(bin_probas), 4),
            "actual_fraction": round(sum(bin_labels) / len(bin_labels), 4),
            "n_samples": len(in_bin),
        })

    low_sample = n_test_positives < MIN_TEST_POSITIVES_FOR_CALIBRATION
    if low_sample:
        interpretation = (
            f"Only {n_test_positives} positive examples in the held-out test "
            f"set - this calibration curve is built from too little data to "
            f"trust as a real measurement of whether confidence scores are "
            f"accurate. Treat any pattern below as a hint at best, not a "
            f"finding, regardless of how smooth or skewed it looks."
        )
    else:
        # Rough over/under-confidence signal: average signed gap between
        # predicted and actual across populated bins, weighted by bin size.
        total_weight = sum(b["n_samples"] for b in bins)
        if total_weight > 0:
            weighted_gap = sum(
                (b["mean_predicted"] - b["actual_fraction"]) * b["n_samples"]
                for b in bins
            ) / total_weight
        else:
            weighted_gap = 0.0

        if weighted_gap > 0.1:
            direction = "over-confident (predicted probabilities tend to run higher than actual outcomes)"
        elif weighted_gap < -0.1:
            direction = "under-confident (predicted probabilities tend to run lower than actual outcomes)"
        else:
            direction = "roughly calibrated (predicted and actual rates are close across bins)"
        interpretation = (
            f"Based on {n_test_positives} positive / {n_test_total} total "
            f"held-out test examples, this category's predicted "
            f"probabilities look {direction}."
        )

    return {
        "bins": bins,
        "n_test_positives": n_test_positives,
        "n_test_total": n_test_total,
        "interpretation": interpretation,
        "low_sample_warning": low_sample,
    }


def run_calibration_report(n_bins: int = 5) -> dict:
    """Single entry point for calibration, mirroring run_full_evaluation()'s
    role for precision/recall/F1 - evaluation_page.py calls this, not
    compute_calibration() directly, so the held-out-split reproduction
    logic stays in one place.

    Returns a dict keyed by category, each value compute_calibration()'s
    output dict. Every category is included, low-sample ones too -
    per the v3 spec's instruction not to bury the caveat by simply
    omitting categories that don't have enough data; the caveat is
    attached and shown, not used as a reason to hide the result.
    """
    df = _load_dataset()
    tfidf, models = _load_artifacts()
    toxic_df = df[df["is_toxic"] == 1].reset_index(drop=True)

    report = {}
    for cat in CATEGORIES:
        X_test, y_test = _reproduce_test_split(toxic_df, tfidf, cat)
        report[cat] = compute_calibration(models[cat], X_test, y_test, n_bins=n_bins)
    return report


if __name__ == "__main__":
    report = run_full_evaluation()
    print(json.dumps(report, indent=2))

    print()
    print("=" * 70)
    print("CALIBRATION REPORT (held-out test split, NOT the full training set)")
    print("=" * 70)
    calibration = run_calibration_report()
    for cat, result in calibration.items():
        print(f"\n[{cat}] n_test_positives={result['n_test_positives']} / "
              f"n_test_total={result['n_test_total']}"
              f"{'  ⚠️ LOW SAMPLE' if result['low_sample_warning'] else ''}")
        for b in result["bins"]:
            print(f"    {b['bin_range']:14} predicted={b['mean_predicted']:.3f}  "
                  f"actual={b['actual_fraction']:.3f}  n={b['n_samples']}")
        print(f"    -> {result['interpretation']}")
