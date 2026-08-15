"""
scripts/retrain_with_frozen_test.py

Addresses a gap in core/module14_train_category_models.py: that script
does a fresh stratified train_test_split() every run, so if you add
new labeled rows and retrain, the test set silently changes too - you
can't tell if a metric moved because the model got better, or because
it just got a different (easier/harder) test set. This script freezes
the test set ONE TIME (by row content, not just index, so it survives
new rows being appended anywhere in the file) and reuses that same
frozen test set on every subsequent retrain, so precision/recall/F1
comparisons across "before adding data" and "after adding data" are
actually apples-to-apples.

Workflow:
    1. First run: no frozen test set exists yet -> creates
       data/frozen_test_set.csv (20% of CURRENT multilabel_dataset.csv,
       stratified on is_toxic) and data/frozen_train_pool.csv (the
       rest). Trains + evaluates on this split, saves as the new
       baseline in outputs/retrain_comparison_log.json.
    2. You add new verified rows to data/multilabel_dataset.csv (e.g.
       from data/candidate_annotations_UNVERIFIED.csv after human
       review - see data/annotation_guidelines_body_shaming_harassment.md).
    3. Re-run this script. It keeps the SAME frozen test rows (matched
       by comment_text, so re-running is safe even if row order
       changes), adds any new rows to the train pool only, retrains,
       and prints a before/after diff per category.

This does not replace core/module14_train_category_models.py or touch
models/*.pkl used by the live app until you're satisfied with the
comparison - it writes to models/ only at the end, same file paths, so
re-run module14 as before once you're happy, or let this script do it
(it uses the same training logic).

Run from project root:
    python scripts/retrain_with_frozen_test.py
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

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = os.path.join(BASE_DIR, "data", "multilabel_dataset.csv")
FROZEN_TEST_PATH = os.path.join(BASE_DIR, "data", "frozen_test_set.csv")
FROZEN_TRAIN_POOL_PATH = os.path.join(BASE_DIR, "data", "frozen_train_pool.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOG_PATH = os.path.join(BASE_DIR, "outputs", "retrain_comparison_log.json")

CATEGORIES = ["insult", "threat", "hate_speech", "body_shaming", "harassment"]
MIN_RELIABLE_POSITIVES = 15
RANDOM_STATE = 42


def get_or_create_frozen_split(df: pd.DataFrame):
    if os.path.exists(FROZEN_TEST_PATH) and os.path.exists(FROZEN_TRAIN_POOL_PATH):
        test_df = pd.read_csv(FROZEN_TEST_PATH)
        train_pool = pd.read_csv(FROZEN_TRAIN_POOL_PATH)

        # Fold in any rows added to multilabel_dataset.csv since the
        # freeze that aren't already in either half (matched on
        # comment_text) - new rows go to the train pool, never the
        # frozen test set, so the test set never grows/shifts.
        known_text = set(test_df["comment_text"]) | set(train_pool["comment_text"])
        new_rows = df[~df["comment_text"].isin(known_text)]
        if len(new_rows) > 0:
            print(f"Found {len(new_rows)} new row(s) since the test set was frozen "
                  f"- adding them to the TRAIN pool only.")
            train_pool = pd.concat([train_pool, new_rows], ignore_index=True)
            train_pool.to_csv(FROZEN_TRAIN_POOL_PATH, index=False)
        return train_pool, test_df

    print("No frozen test set found - creating one now (20%, stratified on is_toxic).")
    train_pool, test_df = train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE, stratify=df["is_toxic"]
    )
    train_pool.to_csv(FROZEN_TRAIN_POOL_PATH, index=False)
    test_df.to_csv(FROZEN_TEST_PATH, index=False)
    print(f"Frozen test set saved: {FROZEN_TEST_PATH} ({len(test_df)} rows)")
    print(f"Train pool saved:      {FROZEN_TRAIN_POOL_PATH} ({len(train_pool)} rows)")
    return train_pool, test_df


def train_and_eval(train_pool: pd.DataFrame, test_df: pd.DataFrame):
    train_toxic = train_pool[train_pool["is_toxic"] == 1].reset_index(drop=True)
    test_toxic = test_df[test_df["is_toxic"] == 1].reset_index(drop=True)

    tfidf = TfidfVectorizer(max_features=3000, stop_words="english", min_df=1)
    X_train_all = tfidf.fit_transform(train_toxic["comment_text"])
    X_test_all = tfidf.transform(test_toxic["comment_text"])
    joblib.dump(tfidf, os.path.join(MODELS_DIR, "tfidf_task2.pkl"))

    results = {}
    for cat in CATEGORIES:
        y_train = train_toxic[cat]
        y_test = test_toxic[cat]
        n_pos_train = int(y_train.sum())
        n_pos_test = int(y_test.sum())

        model = LogisticRegression(max_iter=1000, class_weight="balanced")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train_all, y_train)

        y_pred = model.predict(X_test_all)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

        reliable = n_pos_train >= MIN_RELIABLE_POSITIVES and n_pos_test >= 3

        results[cat] = {
            "n_positive_train": n_pos_train,
            "n_positive_test": n_pos_test,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "confusion_matrix": cm,
            "reliable": reliable,
        }

        joblib.dump(model, os.path.join(MODELS_DIR, f"task2_{cat}_model.pkl"))

    return results


def print_comparison(previous: dict, current: dict):
    print()
    print("=" * 78)
    print(f"{'Category':15s} {'Prec (old->new)':>22s} {'Recall (old->new)':>22s} {'F1 (old->new)':>18s}")
    print("=" * 78)
    for cat in CATEGORIES:
        cur = current[cat]
        if previous and cat in previous:
            prev = previous[cat]
            p_str = f"{prev['precision']:.3f} -> {cur['precision']:.3f}"
            r_str = f"{prev['recall']:.3f} -> {cur['recall']:.3f}"
            f_str = f"{prev['f1']:.3f} -> {cur['f1']:.3f}"
        else:
            p_str = f"(new) {cur['precision']:.3f}"
            r_str = f"(new) {cur['recall']:.3f}"
            f_str = f"(new) {cur['f1']:.3f}"
        flag = "" if cur["reliable"] else "  [still small-sample]"
        print(f"{cat:15s} {p_str:>22s} {r_str:>22s} {f_str:>18s}{flag}")
    print("=" * 78)


def main():
    print("=" * 78)
    print("RETRAIN WITH FROZEN TEST SET")
    print("=" * 78)

    df = pd.read_csv(DATA_PATH)
    train_pool, test_df = get_or_create_frozen_split(df)

    print(f"\nTrain pool: {len(train_pool)} rows | Frozen test: {len(test_df)} rows")

    previous = None
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, "r", encoding="utf-8") as f:
            log = json.load(f)
        if log.get("runs"):
            previous = log["runs"][-1]["results"]

    current = train_and_eval(train_pool, test_df)
    print_comparison(previous, current)

    log = {"runs": []}
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, "r", encoding="utf-8") as f:
            log = json.load(f)
    log["runs"].append({
        "n_train_pool": len(train_pool),
        "n_frozen_test": len(test_df),
        "results": current,
    })
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    print(f"\nModels updated in {MODELS_DIR}/ (live app will pick these up).")
    print(f"Comparison log appended to {LOG_PATH}")
    print(f"\nNOTE: models/metrics.json (from module14) was NOT touched by this "
          f"script - it uses a different, non-frozen split. This script's own "
          f"log ({LOG_PATH}) is the source of truth for before/after comparison.")


if __name__ == "__main__":
    main()
