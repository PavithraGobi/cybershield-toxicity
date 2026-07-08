"""
Module 14: Train Category Models

Input: data/multilabel_dataset.csv (output of Module 13)

Trains 5 independent binary classifiers (One-vs-Rest style, per the
ML architecture design):
    insult, threat, hate_speech, body_shaming, harassment

Each is trained ONLY on toxic rows (is_toxic == 1), since there is
no point detecting "threat" on something already known to be clean -
matches the Task 2 architecture from the design phase.

Uses Logistic Regression per category (chosen earlier for native
calibrated probability output, important for per-category confidence
display in the UI).

Saves:
    models/task2_<category>_model.pkl   x5
    models/tfidf_task2.pkl              (shared vectorizer for Task 2)
    models/metrics.json                  (precision/recall/F1 per category)
"""

import os
import json
import warnings
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "multilabel_dataset.csv")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

CATEGORIES = ["insult", "threat", "hate_speech", "body_shaming", "harassment"]

# Below this many positive examples, test-set precision/recall/F1
# is too noisy to trust - flagged explicitly in the report rather
# than silently presented as a normal metric.
MIN_RELIABLE_POSITIVES_FOR_SPLIT_EVAL = 15


def small_sample_warning(category, n_positive):
    return (n_positive < MIN_RELIABLE_POSITIVES_FOR_SPLIT_EVAL)


def train_category_models():
    print("=" * 70)
    print("MODULE 14: Train Category Models")
    print("=" * 70)

    df = pd.read_csv(DATA_PATH)
    toxic_df = df[df["is_toxic"] == 1].reset_index(drop=True)
    print(f"Loaded {len(df)} total rows, {len(toxic_df)} toxic rows used for training Task 2.")

    for cat in CATEGORIES:
        n_pos = toxic_df[cat].sum()
        print(f"  {cat:15s}: {n_pos} positive / {len(toxic_df)} toxic rows "
              f"({n_pos/len(toxic_df)*100:.1f}%)")

    os.makedirs(MODELS_DIR, exist_ok=True)

    # Shared TF-IDF vectorizer for Task 2, fit on toxic comments only
    # (consistent with: these models only ever run on already-toxic text)
    tfidf = TfidfVectorizer(max_features=3000, stop_words="english", min_df=1)
    X_all = tfidf.fit_transform(toxic_df["comment_text"])
    joblib.dump(tfidf, os.path.join(MODELS_DIR, "tfidf_task2.pkl"))

    metrics_report = {
        "n_toxic_rows": int(len(toxic_df)),
        "min_reliable_positives_threshold": MIN_RELIABLE_POSITIVES_FOR_SPLIT_EVAL,
        "categories": {}
    }

    print()
    print("-" * 70)
    print("TRAINING PER CATEGORY")
    print("-" * 70)

    for cat in CATEGORIES:
        y = toxic_df[cat]
        n_pos = int(y.sum())
        unreliable = small_sample_warning(cat, n_pos)

        print(f"\n[{cat}] positives={n_pos}", "⚠️ SMALL SAMPLE" if unreliable else "")

        # Stratified split where possible; fall back to non-stratified
        # if a class has too few members to stratify safely.
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X_all, y, test_size=0.2, random_state=42, stratify=y
            )
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(
                X_all, y, test_size=0.2, random_state=42
            )

        model = LogisticRegression(max_iter=1000, class_weight="balanced")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

        test_positives = int(y_test.sum())

        print(f"  Test set: {len(y_test)} rows, {test_positives} positive")
        print(f"  Precision: {precision:.3f}  Recall: {recall:.3f}  F1: {f1:.3f}")
        if unreliable or test_positives < 3:
            print(f"  ⚠️  Only {test_positives} positive examples in test set - "
                  f"these metrics are NOT statistically reliable. Reported honestly, "
                  f"not hidden. More labeled data needed for {cat}.")

        model_path = os.path.join(MODELS_DIR, f"task2_{cat}_model.pkl")
        joblib.dump(model, model_path)

        metrics_report["categories"][cat] = {
            "n_positive_total": n_pos,
            "n_positive_pct_of_toxic": round(n_pos / len(toxic_df) * 100, 1),
            "test_set_size": int(len(y_test)),
            "test_set_positives": test_positives,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "confusion_matrix": cm,
            "confusion_matrix_labels": ["true_negative", "false_positive", "false_negative", "true_positive"],
            "reliable": not unreliable and test_positives >= 3,
            "model_path": f"models/task2_{cat}_model.pkl",
        }

    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=2)

    print()
    print("-" * 70)
    print("SUMMARY")
    print("-" * 70)
    print(f"{'Category':15s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s} {'Reliable?':>10s}")
    for cat in CATEGORIES:
        m = metrics_report["categories"][cat]
        reliable = "Yes" if m["reliable"] else "NO (small n)"
        print(f"{cat:15s} {m['precision']:>10.3f} {m['recall']:>10.3f} {m['f1']:>10.3f} {reliable:>10s}")

    print(f"\n5 models saved to {MODELS_DIR}/task2_<category>_model.pkl")
    print(f"Shared TF-IDF vectorizer saved to {MODELS_DIR}/tfidf_task2.pkl")
    print(f"Full metrics report saved to {metrics_path}")

    return metrics_report


if __name__ == "__main__":
    train_category_models()
