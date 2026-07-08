"""
Module 17 (part 2): Model Comparison

Compares 3 candidate model families per Task 2 category:
    "logistic_regression"  - the model actually trained and saved
                              by module14_train_category_models.py
    "linear_svm"            - not currently trained/saved anywhere
                              in this project
    "naive_bayes"           - not currently trained/saved anywhere
                              in this project

Design rule (explicit, matches the Module 17 spec): this module never
trains a model on its own initiative. It only evaluates whatever
artifact already exists on disk, reusing the shared tfidf_task2.pkl
features exactly as predictor.py and evaluation.py do. If a model
family has no saved artifact, it is skipped gracefully and reported
with "status": "artifact_not_found" rather than silently trained
in the background - comparing models that were actually shipped is
the whole point, not comparing models conjured up for this report.

Today, only "logistic_regression" has saved artifacts (the 5
task2_<category>_model.pkl files from Module 14). "linear_svm" and
"naive_bayes" will report artifact_not_found for every category
until/unless those are trained and saved under the path convention
below - at which point this module picks them up with no code
changes required.

Expected save-path convention if/when SVM or Naive Bayes models are
added later (kept consistent with Module 14's naming):
    models/task2_<category>_svm_model.pkl
    models/task2_<category>_nb_model.pkl

Evaluation scope: since no held-out test split is persisted from
Module 14, metrics here come from running the saved model over the
full toxic-only dataset (same rows used in training), not a true
held-out set. Reported honestly via "evaluation_scope": "full_dataset"
on every result, exactly like evaluation.py.

Functions:
    load_models()      -> per-family, per-category model lookup + status
    evaluate_model(name) -> metrics for one model family across categories
    compare_models()   -> metrics for all 3 families + ranking + best
    get_best_model()    -> convenience wrapper, just the top of the ranking
"""

import os
import joblib
import pandas as pd

from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

from core.evaluation import (
    BASE_DIR,
    DATA_PATH,
    MODELS_DIR,
    CATEGORIES,
    _confusion_matrix_dict,
)

EVALUATION_SCOPE = "full_dataset"

# model_name -> file suffix used when looking up models/task2_<category>_<suffix>.pkl
# "logistic_regression" matches Module 14's existing naming exactly
# (no "_lr" suffix), the other two follow the convention documented
# above for whenever they're trained and saved.
MODEL_FILE_SUFFIXES = {
    "logistic_regression": "model",
    "linear_svm": "svm_model",
    "naive_bayes": "nb_model",
}


def _model_path(category: str, model_name: str) -> str:
    suffix = MODEL_FILE_SUFFIXES[model_name]
    return os.path.join(MODELS_DIR, f"task2_{category}_{suffix}.pkl")


def load_models() -> dict:
    """Load whatever model artifacts currently exist on disk for all
    3 candidate families, across all 5 categories. No training.

    Returns:
        {
          "logistic_regression": {
              "insult": {"model": <obj>, "status": "loaded"},
              ...
          },
          "linear_svm": {
              "insult": {"model": None, "status": "artifact_not_found"},
              ...
          },
          "naive_bayes": {...},
        }
    """
    loaded = {}
    for model_name in MODEL_FILE_SUFFIXES:
        loaded[model_name] = {}
        for cat in CATEGORIES:
            path = _model_path(cat, model_name)
            if os.path.exists(path):
                loaded[model_name][cat] = {
                    "model": joblib.load(path),
                    "status": "loaded",
                }
            else:
                loaded[model_name][cat] = {
                    "model": None,
                    "status": "artifact_not_found",
                }
    return loaded


def _load_tfidf():
    return joblib.load(os.path.join(MODELS_DIR, "tfidf_task2.pkl"))


def _load_toxic_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return df[df["is_toxic"] == 1].reset_index(drop=True)


def evaluate_model(model_name: str, models: dict = None, tfidf=None, df: pd.DataFrame = None) -> dict:
    """Evaluate one model family (e.g. "logistic_regression") across
    all 5 categories, reusing the shared TF-IDF features.

    models/tfidf/df are optional so compare_models() can load them
    once and pass them down to all 3 evaluate_model() calls instead
    of re-reading the same dataset and vectorizer 3 times.
    """
    if model_name not in MODEL_FILE_SUFFIXES:
        raise ValueError(
            f"Unknown model_name '{model_name}'. Expected one of: "
            f"{list(MODEL_FILE_SUFFIXES)}"
        )

    if models is None:
        models = load_models()
    if tfidf is None:
        tfidf = _load_tfidf()
    if df is None:
        df = _load_toxic_dataset()

    family = models[model_name]
    X = tfidf.transform(df["comment_text"]) if len(df) else None

    categories_report = {}
    macro_f1_values = []

    for cat in CATEGORIES:
        entry = family[cat]
        if entry["status"] != "loaded" or len(df) == 0:
            categories_report[cat] = {
                "status": "artifact_not_found" if entry["status"] != "loaded" else "no_data",
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1": None,
                "support": int(len(df)) if len(df) else 0,
                "confusion_matrix": None,
            }
            continue

        y_true = df[cat].astype(int).tolist()
        y_pred = entry["model"].predict(X).tolist()
        f1 = f1_score(y_true, y_pred, zero_division=0)
        macro_f1_values.append(f1)

        categories_report[cat] = {
            "status": "evaluated",
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
            "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
            "f1": round(f1, 4),
            "support": int(len(y_true)),
            "confusion_matrix": _confusion_matrix_dict(y_true, y_pred),
        }

    any_evaluated = len(macro_f1_values) > 0
    macro_f1 = round(sum(macro_f1_values) / len(macro_f1_values), 4) if any_evaluated else None

    return {
        "model_name": model_name,
        "evaluation_scope": EVALUATION_SCOPE,
        "status": "evaluated" if any_evaluated else "artifact_not_found",
        "macro_f1": macro_f1,
        "categories": categories_report,
    }


def compare_models() -> dict:
    """Evaluate all 3 candidate model families and rank them by
    macro_f1 (categories with no saved artifact contribute nothing
    to a family's macro_f1 and are clearly marked, not zero-filled).

    Returns:
        {
          "evaluation_scope": "full_dataset",
          "models": { "logistic_regression": {...}, "linear_svm": {...}, "naive_bayes": {...} },
          "ranking": [ {"model_name": ..., "macro_f1": ...}, ... ]  # best first, unevaluated last
          "best_model": {...}  # same shape as one ranking entry, or None if nothing evaluated
        }
    """
    models = load_models()
    tfidf = _load_tfidf()
    df = _load_toxic_dataset()

    results = {
        model_name: evaluate_model(model_name, models=models, tfidf=tfidf, df=df)
        for model_name in MODEL_FILE_SUFFIXES
    }

    ranking = sorted(
        (
            {
                "model_name": name,
                "macro_f1": r["macro_f1"],
                "status": r["status"],
            }
            for name, r in results.items()
        ),
        key=lambda r: (r["macro_f1"] is None, -(r["macro_f1"] or 0)),
    )

    best_model = None
    for entry in ranking:
        if entry["status"] == "evaluated":
            best_model = entry
            break

    return {
        "evaluation_scope": EVALUATION_SCOPE,
        "models": results,
        "ranking": ranking,
        "best_model": best_model,
    }


def get_best_model() -> dict:
    """Convenience wrapper - just the top of compare_models()'s
    ranking, for callers (e.g. evaluation_page.py) that only want to
    highlight a single "winning" model without the full comparison."""
    result = compare_models()
    return result["best_model"]


if __name__ == "__main__":
    import json
    print(json.dumps(compare_models(), indent=2))
