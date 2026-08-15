"""
Ablation Study: Lexicon Gate vs. ML-Only Baseline (Task 1)

Question this answers: does the rule-based LexiconEngine gate
(core/predictor.py's is_toxic decision) actually do anything useful,
or would a standard ML classifier alone do just as well for deciding
toxic vs. clean on Tanglish comments?

Why this needed a NEW baseline model, not a comparison against
something already in the codebase: predictor.py's own docstring
states there is no separate Task-1 ML model anywhere in this
project - the 5 category classifiers in module14 were deliberately
trained ONLY on rows already known to be toxic, so none of them can
answer "is this toxic at all". A real ablation needs a genuine
ML-only competitor, so this script trains one from scratch, here,
specifically for this comparison - it is not used anywhere else in
the app.

Data: data/multilabel_dataset.csv (241 rows, 120 toxic / 121 clean -
the same 120 toxic rows metrics.json's n_toxic_rows refers to).
Split 80/20 (stratified) so the ML baseline is tested on comments it
never trained on - evaluating it on its own training data would
inflate its score and make the comparison meaningless.

Both conditions are evaluated on the EXACT SAME 20% test split:
  (A) Lexicon gate:  core.predictor.Predictor (real production code,
      not reimplemented here) - this gate uses no training/test split
      itself since it's a rule engine, but it's still only scored on
      the held-out 20% so the comparison is apples-to-apples with (B).
  (B) ML-only baseline: TfidfVectorizer + LogisticRegression trained
      fresh on the 80% training split, evaluated on the 20% test split.

Whatever numbers come out of this run are written verbatim to
outputs/ablation_results.json and printed to console - this script
does not get to decide in advance which condition "wins". If the
lexicon gate loses on this dataset, that is the honest result to
report, not something to hide or rerun until it looks better.

Run with:
    python core/ablation_study.py
(from the project root, so the core.* and data/ paths resolve)
"""

import os
import json

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

from core.predictor import Predictor, TOXIC_GATE_THRESHOLD

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = os.path.join(BASE_DIR, "data", "multilabel_dataset.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "outputs", "ablation_results.json")

RANDOM_STATE = 42  # fixed so this run is reproducible, not cherry-picked
TEST_SIZE = 0.2


def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. This ablation needs the "
            f"labeled dataset - check it wasn't excluded from this copy "
            f"of the project."
        )
    df = pd.read_csv(DATA_PATH)
    required_cols = {"comment_text", "is_toxic"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df


def evaluate(y_true, y_pred, label: str) -> dict:
    """Computes the same 4 metrics metrics.json already uses
    elsewhere (accuracy/precision/recall/f1), so this ablation's
    output format matches the rest of the project's reporting
    instead of introducing a third metric style."""
    return {
        "condition": label,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
    }


def run_lexicon_gate(test_texts: list) -> list:
    """Condition A - the real, already-deployed Predictor. Imported
    from core.predictor, not reimplemented, so this ablation tests
    the actual production code path, not a stand-in approximation
    of it that could silently drift from what predictor.py really
    does.

    Uses toxic_confidence (the raw overall_lexicon_score) compared
    against TOXIC_GATE_THRESHOLD (0.0), NOT result["is_toxic"].
    is_toxic now reflects the separate, deliberately conservative
    3-band verdict policy (clean/review_needed/toxic) added after
    this ablation was written, and answers a different question
    ("should this be auto-flagged without human review?") than what
    this ablation is testing ("does the lexicon gate separate
    toxic from clean at all, vs. a plain ML baseline?"). Using
    is_toxic here would conflate those two policies."""
    predictor = Predictor()
    predictions = []
    for text in test_texts:
        result = predictor.predict(text)
        predictions.append(int(result["toxic_confidence"] > TOXIC_GATE_THRESHOLD))
    return predictions


def run_ml_baseline(X_train, y_train, X_test) -> list:
    """Condition B - a fresh TF-IDF + LogisticRegression classifier,
    trained ONLY on the 80% training split. This is deliberately a
    plain, standard baseline (no lexicon features, no special
    Tanglish handling) - the point of an ablation is to isolate what
    the lexicon gate specifically contributes, so the competitor
    should be as close to "generic ML toxic/clean classifier" as
    reasonably possible."""
    tfidf = TfidfVectorizer(max_features=3000, min_df=1)
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train_vec, y_train)

    return model.predict(X_test_vec).tolist()


def main():
    print("=" * 70)
    print("ABLATION STUDY: Lexicon Gate vs. ML-Only Baseline (Task 1)")
    print("=" * 70)

    df = load_data()
    print(f"\nLoaded {len(df)} rows ({df['is_toxic'].sum()} toxic, "
          f"{(df['is_toxic'] == 0).sum()} clean)")

    X_train, X_test, y_train, y_test = train_test_split(
        df["comment_text"], df["is_toxic"],
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["is_toxic"],
    )
    print(f"Split: {len(X_train)} train / {len(X_test)} test "
          f"(test set: {y_test.sum()} toxic, {(y_test == 0).sum()} clean)")

    print("\n[A] Running lexicon gate (core.predictor.Predictor) on test set...")
    lexicon_preds = run_lexicon_gate(X_test.tolist())
    lexicon_metrics = evaluate(y_test.tolist(), lexicon_preds, "lexicon_gate")

    print("[B] Training + evaluating ML-only baseline (TF-IDF + LogisticRegression)...")
    ml_preds = run_ml_baseline(X_train.tolist(), y_train.tolist(), X_test.tolist())
    ml_metrics = evaluate(y_test.tolist(), ml_preds, "ml_only_baseline")

    print("\n" + "=" * 70)
    print("RESULTS (exactly as measured - not adjusted)")
    print("=" * 70)
    for m in (lexicon_metrics, ml_metrics):
        print(f"\n{m['condition']}:")
        print(f"  accuracy:  {m['accuracy']}")
        print(f"  precision: {m['precision']}")
        print(f"  recall:    {m['recall']}")
        print(f"  f1:        {m['f1']}")

    f1_diff = lexicon_metrics["f1"] - ml_metrics["f1"]
    print(f"\nF1 difference (lexicon_gate - ml_only_baseline): {f1_diff:+.4f}")
    if f1_diff > 0:
        print("-> Lexicon gate outperformed the ML-only baseline on this test split.")
    elif f1_diff < 0:
        print("-> ML-only baseline outperformed the lexicon gate on this test split.")
    else:
        print("-> Both conditions scored identically on this test split.")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    output = {
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_test_toxic": int(y_test.sum()),
        "n_test_clean": int((y_test == 0).sum()),
        "results": [lexicon_metrics, ml_metrics],
        "f1_difference_lexicon_minus_ml": round(f1_diff, 4),
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nFull results written to {OUTPUT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
