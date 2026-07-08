"""
Module 17 (part 3): Export Reports

Exports two artifacts for the evaluation page (and anyone else who
wants the numbers outside Streamlit):

  1. outputs/metrics.json
     A single JSON-serializable snapshot combining:
       - core.evaluation.run_full_evaluation()   (overall/per-category/
         confusion matrices/Tanglish metrics, evaluation_scope)
       - core.model_comparison.compare_models()  (per-model results,
         ranking, best_model, evaluation_scope)
     No metric is recomputed here - this module only calls into
     evaluation.py and model_comparison.py and serializes what comes
     back, so there is exactly one place each metric is calculated.

  2. outputs/prediction_report.csv
     One row per comment in the full dataset (data/multilabel_dataset.csv
     by default), re-run live through core.inference_pipeline.analyze()
     - the same Task 1 + Task 2 + explainability pipeline the Predict
       and Explainability pages use - so the CSV reflects exactly what
       the running app would say about each comment, not a separate
       offline scoring path that could silently drift from it.

     Columns:
       comment_id, true_label, predicted_label, confidence,
       triggered_categories, category_probabilities, matched_lexicon_terms

     confidence is the Task 1 lexicon score (Predictor's
     "toxic_confidence"), clamped to [0, 1] before export. The
     underlying score is an additive severity tally with no natural
     upper bound, so without clamping a "confidence" column could
     read above 100% - clamping here matches the defensive handling
     prediction_page.py already applies to the same value in its UI.

     true_label / predicted_label are the is_toxic verdict (true vs
     predicted), per the Module 17 spec - this is a multi-label system
     underneath (5 categories per comment), and that detail isn't lost:
     it's carried in triggered_categories and category_probabilities,
     just not flattened into the single true/predicted_label columns.

No retraining happens anywhere in this module - it only loads what
evaluation.py, model_comparison.py, and inference_pipeline.py already
load.
"""

import os
import json
import csv
import tempfile
from datetime import datetime, timezone

import pandas as pd

from core.evaluation import run_full_evaluation, run_calibration_report, DATA_PATH
from core.model_comparison import compare_models
from core.inference_pipeline import analyze
from core.styles import reliability_tier, reliability_caveat_text

OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
DEFAULT_METRICS_PATH = os.path.join(OUTPUTS_DIR, "metrics.json")
DEFAULT_PREDICTION_REPORT_PATH = os.path.join(OUTPUTS_DIR, "prediction_report.csv")

PREDICTION_REPORT_COLUMNS = [
    "comment_id",
    "true_label",
    "predicted_label",
    "confidence",
    "triggered_categories",
    "category_probabilities",
    "matched_lexicon_terms",
    # Added so the weak-class warning survives export, not just the
    # live UI. Previously a downloaded CSV had triggered_categories
    # listing e.g. "harassment" with nothing on the row to indicate
    # that category's predictions are backed by only 8 training
    # examples - someone filtering this CSV outside the app for
    # "harassment" rows would see no warning at all. One tier + one
    # caveat sentence per triggered category, using the exact same
    # core.styles.reliability_tier() / reliability_caveat_text()
    # functions the UI pages call, so the wording can never drift
    # between what's shown live and what's exported.
    "category_reliability_tiers",
    "category_reliability_caveats",
]


def _ensure_parent_dir(path: str) -> None:
    """Create the parent directory for `path` if it doesn't exist yet
    (covers both the default outputs/ folder and any custom path the
    caller passes in)."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _atomic_write_text(output_path: str, write_fn) -> None:
    """Write to a temp file in the same directory, then os.replace()
    into place. os.replace is atomic on both POSIX and Windows, so a
    reader (e.g. evaluation_page.py) only ever sees either the
    complete previous file or the complete new one - never a
    truncated/partial write from a process that crashed or was
    killed mid-export.

    write_fn(file_handle) does the actual content writing (json.dump
    or csv.DictWriter), kept as a callback so this helper is shared
    by both export functions below without duplicating the
    open/replace boilerplate.
    """
    _ensure_parent_dir(output_path)
    parent = os.path.dirname(output_path) or "."

    fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=".tmp_export_", suffix=".part")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            write_fn(f)
        os.replace(tmp_path, output_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def export_metrics_json(output_path: str = DEFAULT_METRICS_PATH) -> str:
    """Build the combined metrics.json snapshot and write it to disk.

    Contents (all reused, nothing recomputed here):
        - generated_at                (UTC timestamp of this export run,
                                       so a stale snapshot - e.g. after
                                       models were retrained but the
                                       export wasn't re-run - is visibly
                                       dated rather than silently passed
                                       off as current)
        - overall metrics            (evaluation.run_full_evaluation()["full"]["overall"])
        - per-category metrics       (...["full"]["categories"])
        - confusion matrices         (nested inside each category's metrics)
        - Tanglish metrics           (evaluation.run_full_evaluation()["tanglish"])
        - model comparison results   (model_comparison.compare_models()["models"])
        - best model                 (...["best_model"])
        - calibration                (evaluation.run_calibration_report() - per-
                                       category reliability-diagram bins,
                                       computed on the SAME held-out test
                                       split module14_train_category_models.py
                                       used, not the full toxic dataset the
                                       precision/recall numbers above use -
                                       see evaluation.py's _reproduce_test_split
                                       docstring for why those two need to
                                       differ. Every category is included
                                       even when its test set has very few
                                       positives - the "low_sample_warning"
                                       field and "interpretation" string say
                                       so explicitly rather than the category
                                       being silently omitted.)
        - evaluation_scope           (present at the top level and inside
                                       both sub-reports, since evaluation.py
                                       and model_comparison.py each already
                                       stamp it - kept rather than collapsed,
                                       so this file matches its sources
                                       exactly)

    Written atomically (temp file + os.replace) so a crash mid-write
    can never leave a truncated/corrupt metrics.json on disk for
    evaluation_page.py to choke on.

    Returns the path the file was written to.
    """
    evaluation_report = run_full_evaluation()
    comparison_report = compare_models()
    calibration_report = run_calibration_report()

    combined = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "evaluation_scope": comparison_report.get("evaluation_scope"),
        "dataset": {
            "n_total_rows": evaluation_report.get("n_total_rows"),
            "n_toxic_rows": evaluation_report.get("n_toxic_rows"),
        },
        "overall_metrics": evaluation_report.get("full", {}).get("overall"),
        "per_category_metrics": evaluation_report.get("full", {}).get("categories"),
        "tanglish_metrics": evaluation_report.get("tanglish"),
        "model_comparison": comparison_report.get("models"),
        "model_ranking": comparison_report.get("ranking"),
        "best_model": comparison_report.get("best_model"),
        "calibration": calibration_report,
    }

    _atomic_write_text(output_path, lambda f: json.dump(combined, f, indent=2))

    return output_path


def _safe_analyze(text: str) -> dict:
    """Wrap inference_pipeline.analyze() so one malformed/empty row
    can't abort the whole export - missing/failed rows are recorded
    with graceful placeholder values instead of raising."""
    try:
        if not isinstance(text, str) or not text.strip():
            return {"_error": "empty_or_missing_text"}
        return analyze(text)
    except Exception as exc:
        return {"_error": str(exc)}


def _row_from_result(comment_id, true_label, result: dict) -> dict:
    """Flatten one analyze() result into the fixed CSV column set.
    Any missing optional field (no fired categories, no lexicon
    matches, an analyze() failure) degrades to an empty/neutral value
    rather than raising, per the Module 17 spec."""
    if "_error" in result:
        return {
            "comment_id": comment_id,
            "true_label": true_label,
            "predicted_label": None,
            "confidence": None,
            "triggered_categories": "",
            "category_probabilities": json.dumps({}),
            "matched_lexicon_terms": "",
            "category_reliability_tiers": json.dumps({}),
            "category_reliability_caveats": json.dumps({}),
        }

    predicted_label = int(result.get("is_toxic", False))

    # toxic_confidence (Predictor's "overall_lexicon_score") is an
    # additive severity score, not a calibrated probability - it has
    # no upper bound by construction (prediction_page.py already
    # clamps the same value before showing it in a gauge). Clamped
    # to [0, 1] here too so a "confidence" column in this report
    # actually behaves like one, never silently exceeding 100%.
    raw_confidence = result.get("toxic_confidence")
    confidence = (
        max(0.0, min(1.0, raw_confidence))
        if isinstance(raw_confidence, (int, float))
        else raw_confidence
    )

    categories = result.get("categories", {}) or {}
    triggered = [cat for cat, r in categories.items() if r.get("predicted")]
    probabilities = {cat: r.get("probability") for cat, r in categories.items()}

    # Reliability info, one entry per TRIGGERED category only (not
    # every category that ran) - matches triggered_categories'
    # existing scope, and avoids cluttering this column with tiers for
    # categories that didn't even fire on this comment.
    reliability_tiers = {}
    reliability_caveats = {}
    for cat in triggered:
        cat_result = categories[cat]
        tier = reliability_tier(
            cat_result.get("reliable", False), cat_result.get("test_set_positives")
        )
        caveat = reliability_caveat_text(
            cat_result.get("reliable", False),
            cat_result.get("n_positive_total"),
            cat_result.get("test_set_positives"),
        )
        reliability_tiers[cat] = tier
        if caveat:
            reliability_caveats[cat] = caveat

    explanation = result.get("explanation", {}) or {}
    lexicon = explanation.get("lexicon", {}) or {}
    highlights = lexicon.get("highlights", []) or []
    matched_terms = [h.get("term") for h in highlights if h.get("term")]

    return {
        "comment_id": comment_id,
        "true_label": true_label,
        "predicted_label": predicted_label,
        "confidence": confidence,
        "triggered_categories": ", ".join(triggered),
        "category_probabilities": json.dumps(probabilities),
        "matched_lexicon_terms": ", ".join(matched_terms),
        "category_reliability_tiers": json.dumps(reliability_tiers),
        "category_reliability_caveats": json.dumps(reliability_caveats),
    }


def export_prediction_report(df: pd.DataFrame = None, output_path: str = DEFAULT_PREDICTION_REPORT_PATH) -> str:
    """Run every comment in `df` through the live inference pipeline
    and write a flat per-comment CSV report.

    df: must have a "comment_text" column and, if available, an
        "is_toxic" column (used as true_label - if absent, true_label
        is written as None rather than guessed). Defaults to the full
        project dataset (data/multilabel_dataset.csv) when not given.

    Returns the path the file was written to.
    """
    if df is None:
        df = pd.read_csv(DATA_PATH)

    has_true_label = "is_toxic" in df.columns
    rows = []

    for idx, row in df.reset_index(drop=True).iterrows():
        text = row.get("comment_text")
        true_label = int(row["is_toxic"]) if has_true_label and pd.notna(row.get("is_toxic")) else None

        result = _safe_analyze(text)
        rows.append(_row_from_result(comment_id=idx, true_label=true_label, result=result))

    def _write_csv(f):
        writer = csv.DictWriter(f, fieldnames=PREDICTION_REPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    _atomic_write_text(output_path, _write_csv)

    return output_path


def export_all_reports(metrics_path: str = DEFAULT_METRICS_PATH,
                        prediction_report_path: str = DEFAULT_PREDICTION_REPORT_PATH,
                        df: pd.DataFrame = None) -> dict:
    """Run both exports and return the resulting file paths.

    Returns:
        {"metrics_json": "<path>", "prediction_report_csv": "<path>"}
    """
    metrics_out = export_metrics_json(metrics_path)
    report_out = export_prediction_report(df=df, output_path=prediction_report_path)
    return {
        "metrics_json": metrics_out,
        "prediction_report_csv": report_out,
    }


if __name__ == "__main__":
    paths = export_all_reports()
    print(json.dumps(paths, indent=2))
