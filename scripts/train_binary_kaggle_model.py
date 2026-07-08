"""
scripts/train_binary_kaggle_model.py

Trains a SEPARATE, standalone binary toxic/clean classifier on
data/exploratory_merged_kaggle.csv (1231 rows: 241 hand-built + 990
Kaggle, both is_toxic-labeled).

WHAT THIS IS NOT:
- NOT a replacement for core/predictor.py's lexicon gate or the 5 Task
  2 category models (insult/threat/hate_speech/body_shaming/
  harassment). Those are untouched by this script and continue to
  work exactly as before.
- NOT a 5-category model. Per the decision already made (see
  scripts/merge_kaggle_data.py's own docstring and README.md's Data
  Provenance section): the Kaggle source only provides ONE binary
  label. Auto-deriving 5 category labels via LexiconEngine was
  investigated and rejected - a 200-row sample of real toxic Kaggle
  text showed the lexicon engine fires on only ~2.5% of it (the
  vocabulary is almost entirely different from what the hand-built
  lexicons were written around - heavy explicit Tanglish profanity
  vs. the hand-built set's more measured insult/threat phrasing).
  Building a 5-category model on that would mean labeling ~97.5% of
  real toxic Kaggle rows as "no category fired", which misrepresents
  them, not just under-labels them.

WHAT THIS IS:
A binary toxic/clean TF-IDF + LogisticRegression model, trained
ONLY on the genuine human-annotated signal Kaggle's "class" column
actually provides (bully/non bully), with no auto-labeling step
anywhere in this pipeline.

WHY THE TRAIN/TEST SPLIT IS SOURCE-AWARE, NOT JUST LABEL-AWARE:
A naive random split would let a model that's just learned to detect
explicit Tanglish slang (heavily present in the 990 Kaggle rows, see
the vocabulary-overlap finding above) score deceptively well overall,
while telling you nothing about whether it generalizes to the
politer-register toxicity the hand-built 241-row set represents (and
that this whole project's UI/UX was actually built and demonstrated
against). This script reports THREE numbers, not one:
  1. Standard random split metrics (what most training scripts report)
  2. Same-source generalization (train+test both from one source)
  3. Cross-source transfer (train on one source, test ONLY on the
     other) - this is the number that actually answers "does this
     model work on text unlike what it was trained on", and it is
     reported even if it looks bad, not cherry-picked.

Run from project root:
    python scripts/train_binary_kaggle_model.py
"""

import os
import json

import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = os.path.join(BASE_DIR, "data", "exploratory_merged_kaggle.csv")

# Saved to a clearly separate subdirectory, not models/ - so nothing
# that loads from models/ (core/predictor.py, core/explainability.py,
# core/export_reports.py) can ever accidentally pick this up. This
# model has no wiring into the live app; it exists as a standalone
# artifact + report, the same separation principle as
# data/exploratory_merged_kaggle.csv vs data/multilabel_dataset.csv.
MODELS_OUT_DIR = os.path.join(BASE_DIR, "models_kaggle_binary")
RESULTS_PATH = os.path.join(BASE_DIR, "outputs", "kaggle_binary_model_results.json")

RANDOM_STATE = 42
TEST_SIZE = 0.2


def evaluate(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {
        "n": len(y_true),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "confusion_matrix": {"labels": ["clean(0)", "toxic(1)"], "matrix": cm},
    }


def main():
    print("=" * 70)
    print("Training standalone binary toxic/clean model")
    print("(NOT connected to core/predictor.py or the 5 Task 2 category models)")
    print("=" * 70)

    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["comment_text", "is_toxic"]).reset_index(drop=True)
    df["is_toxic"] = df["is_toxic"].astype(int)
    print(f"\nLoaded {len(df)} rows ({df['source'].value_counts().to_dict()})")

    # --- Split 1: standard random split, stratified on is_toxic only ---
    # This is the number most training scripts would report alone.
    # Reported here too, but NOT as the headline number, since it
    # mixes both sources into both train and test and so can't reveal
    # the cross-source generalization gap this dataset actually has.
    X_train, X_test, y_train, y_test = train_test_split(
        df["comment_text"], df["is_toxic"],
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["is_toxic"],
    )

    tfidf = TfidfVectorizer(max_features=5000, min_df=2)
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_test_vec)
    random_split_metrics = evaluate(y_test, preds)
    print(f"\n[1] Standard random split (mixed sources in train AND test):")
    print(f"    accuracy={random_split_metrics['accuracy']}  "
          f"precision={random_split_metrics['precision']}  "
          f"recall={random_split_metrics['recall']}  "
          f"f1={random_split_metrics['f1']}")

    # --- Split 2 & 3: source-aware splits, using the SAME tfidf+model
    # trained above is wrong for a clean cross-source test (it already
    # saw both sources during fit). Train fresh models for each
    # source-aware comparison so each one is a fair, independent test. ---

    hand_built = df[df["source"] == "hand_built"].reset_index(drop=True)
    kaggle = df[df["source"] == "kaggle"].reset_index(drop=True)

    def fit_and_eval(train_df, test_df, label):
        tfidf_s = TfidfVectorizer(max_features=5000, min_df=2)
        X_tr = tfidf_s.fit_transform(train_df["comment_text"])
        X_te = tfidf_s.transform(test_df["comment_text"])
        m = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
        m.fit(X_tr, train_df["is_toxic"])
        preds = m.predict(X_te)
        result = evaluate(test_df["is_toxic"], preds)
        print(f"\n[{label}]")
        print(f"    train_n={len(train_df)}  test_n={len(test_df)}  "
              f"accuracy={result['accuracy']}  precision={result['precision']}  "
              f"recall={result['recall']}  f1={result['f1']}")
        return result

    # Same-source generalization: each source split internally, trained
    # and tested only on itself.
    hb_train, hb_test = train_test_split(
        hand_built, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=hand_built["is_toxic"]
    )
    same_source_hand_built = fit_and_eval(
        hb_train, hb_test, "2a] Same-source: train+test BOTH hand_built"
    )

    kg_train, kg_test = train_test_split(
        kaggle, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=kaggle["is_toxic"]
    )
    same_source_kaggle = fit_and_eval(
        kg_train, kg_test, "2b] Same-source: train+test BOTH kaggle"
    )

    # Cross-source transfer: THE number that matters most for honesty
    # about whether this model generalizes, not just memorizes one
    # source's vocabulary. Reported even though (per the vocabulary-
    # overlap finding in this script's docstring) it is expected to be
    # weak in the kaggle->hand_built direction.
    cross_kaggle_to_handbuilt = fit_and_eval(
        kaggle, hand_built, "3a] CROSS-SOURCE: train on kaggle, test on hand_built"
    )
    cross_handbuilt_to_kaggle = fit_and_eval(
        hand_built, kaggle, "3b] CROSS-SOURCE: train on hand_built, test on kaggle"
    )

    # --- Save the final model: trained on ALL 1231 rows (no held-out
    # split) for actual use, since the splits above exist to MEASURE
    # honesty, not to decide what ships. A separate decision from "is
    # this model worth using at all", which the cross-source numbers
    # above should inform. ---
    final_tfidf = TfidfVectorizer(max_features=5000, min_df=2)
    X_all = final_tfidf.fit_transform(df["comment_text"])
    final_model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    final_model.fit(X_all, df["is_toxic"])

    os.makedirs(MODELS_OUT_DIR, exist_ok=True)
    joblib.dump(final_tfidf, os.path.join(MODELS_OUT_DIR, "tfidf_binary.pkl"))
    joblib.dump(final_model, os.path.join(MODELS_OUT_DIR, "binary_toxic_model.pkl"))

    results = {
        "description": (
            "Standalone binary toxic/clean model trained on the merged "
            "Kaggle+hand-built dataset. NOT wired into core/predictor.py "
            "or any live app code - artifacts saved to models_kaggle_binary/, "
            "deliberately separate from models/ (the live Task 1/Task 2 "
            "pipeline's directory)."
        ),
        "dataset": {
            "path": DATA_PATH,
            "n_total": len(df),
            "n_hand_built": len(hand_built),
            "n_kaggle": len(kaggle),
        },
        "1_random_split_mixed_sources": random_split_metrics,
        "2a_same_source_hand_built": same_source_hand_built,
        "2b_same_source_kaggle": same_source_kaggle,
        "3a_cross_source_kaggle_to_hand_built": cross_kaggle_to_handbuilt,
        "3b_cross_source_hand_built_to_kaggle": cross_handbuilt_to_kaggle,
        "interpretation": (
            "If 3a (kaggle->hand_built) is notably weaker than 2a (hand_built "
            "same-source), that confirms this model's apparent skill comes "
            "largely from learning Kaggle's heavily-explicit-profanity "
            "vocabulary rather than general toxicity detection - it would "
            "mean the model does not transfer well to the politer-register "
            "toxicity the hand-built set (and this project's UI/demos) "
            "represent. Read 3a/3b before trusting the random-split number "
            "in section 1, which mixes both sources and can look "
            "deceptively strong on its own."
        ),
        "final_model_artifacts": {
            "tfidf": os.path.join(MODELS_OUT_DIR, "tfidf_binary.pkl"),
            "model": os.path.join(MODELS_OUT_DIR, "binary_toxic_model.pkl"),
            "trained_on": "all 1231 rows, no held-out split (the splits above exist to measure generalization, not to decide what ships)",
        },
    }

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print(f"Full results written to {RESULTS_PATH}")
    print(f"Model artifacts written to {MODELS_OUT_DIR}/")
    print("=" * 70)
    print(f"\n{results['interpretation']}")


if __name__ == "__main__":
    main()
