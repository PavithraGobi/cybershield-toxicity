"""
Module 13: Multi-Label Annotation Module

Converts:
    comment_text | is_toxic
into:
    comment_text | is_toxic | insult | threat | hate_speech | body_shaming | harassment

Step 1: Schema - defined by MultiLabelRow below.
Step 2: Auto-prelabel using LexiconEngine match results.
Step 3: Human verification - prints a review sheet for toxic rows only.
Step 4: Save final dataset.

Output files:
    data/toxic_comments.csv      - only rows where is_toxic == 1
    data/category_labels.csv     - id + 5 category columns only (for review)
    data/multilabel_dataset.csv  - full final dataset, all columns
"""

import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from core.lexicon_engine import LexiconEngine
from core.normalizer import normalize

INPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "tanglish_dataset", "tanglish_toxicity.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

CATEGORY_COLUMNS = ["insult", "threat", "hate_speech", "body_shaming", "harassment"]


def simple_tokenize(text: str) -> list:
    """Lightweight tokenizer matching what LexiconEngine expects.
    (Full Day-1 preprocessing pipeline can replace this later -
    this is intentionally simple since lexicon terms are already
    stored in plain lowercase Tanglish form.)

    normalize() runs first - same call, same order, as
    core/predictor.py's simple_tokenize(). Deliberately kept
    identical between the two: this function relabels the training
    data and predictor.py's labels live comments, so if the two
    normalized differently the model would be trained on one
    spelling convention and scored on another."""
    cleaned = normalize(text).lower()
    for ch in [",", ".", "!", "?", '"', "'"]:
        cleaned = cleaned.replace(ch, "")
    return cleaned.split()


def auto_prelabel(comment_text: str, engine: LexiconEngine) -> dict:
    """Step 2: run the comment through LexiconEngine and derive
    the 5 binary category labels from match results."""
    tokens = simple_tokenize(comment_text)
    features = engine.generate_features(tokens)
    matches = features["_matches"]

    categories_fired = {cat: False for cat in [
        "insults", "threats", "hate_speech_indicators", "body_shaming", "harassment"
    ]}
    for m in matches:
        if m.category in categories_fired:
            categories_fired[m.category] = True

    return {
        "insult": int(categories_fired["insults"]),
        "threat": int(categories_fired["threats"]),
        "hate_speech": int(categories_fired["hate_speech_indicators"]),
        "body_shaming": int(categories_fired["body_shaming"]),
        "harassment": int(categories_fired["harassment"]),
    }, matches


def run_module_13():
    print("=" * 70)
    print("MODULE 13: Multi-Label Annotation")
    print("=" * 70)

    engine = LexiconEngine()
    engine.load_lexicons()
    print("Lexicons loaded: insults, threats, hate_patterns, body_shaming, "
          "harassment, supportive_words, identity_terms")

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"Loaded {len(rows)} rows from {os.path.basename(INPUT_PATH)}")

    final_rows = []
    review_rows = []  # toxic-only, for human verification step
    category_counts = {c: 0 for c in CATEGORY_COLUMNS}
    no_category_toxic = 0  # toxic=1 but no lexicon category fired (needs manual review most)

    for i, row in enumerate(rows):
        comment_text = row["comment_text"]
        is_toxic = int(row["label"])

        labels, matches = auto_prelabel(comment_text, engine)

        final_row = {
            "comment_text": comment_text,
            "is_toxic": is_toxic,
            **labels,
        }
        final_rows.append(final_row)

        for c in CATEGORY_COLUMNS:
            category_counts[c] += final_row[c]

        if is_toxic == 1:
            fired = [c for c in CATEGORY_COLUMNS if final_row[c] == 1]
            if not fired:
                no_category_toxic += 1
            review_rows.append({
                "id": i,
                "comment_text": comment_text,
                "suggested_labels": ", ".join(fired) if fired else "(none matched - needs manual label)",
            })

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Step 4: Save final dataset ──
    multilabel_path = os.path.join(OUTPUT_DIR, "multilabel_dataset.csv")
    with open(multilabel_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["comment_text", "is_toxic"] + CATEGORY_COLUMNS)
        writer.writeheader()
        writer.writerows(final_rows)

    # toxic_comments.csv - only toxic rows, full columns
    toxic_only = [r for r in final_rows if r["is_toxic"] == 1]
    toxic_path = os.path.join(OUTPUT_DIR, "toxic_comments.csv")
    with open(toxic_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["comment_text", "is_toxic"] + CATEGORY_COLUMNS)
        writer.writeheader()
        writer.writerows(toxic_only)

    # category_labels.csv - id + category columns only, for quick review
    category_path = os.path.join(OUTPUT_DIR, "category_labels.csv")
    with open(category_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "comment_text", "suggested_labels"])
        writer.writeheader()
        writer.writerows(review_rows)

    # ── Summary ──
    print()
    print("-" * 70)
    print("AUTO-PRELABEL SUMMARY")
    print("-" * 70)
    print(f"Total rows: {len(final_rows)}")
    print(f"Toxic rows: {len(toxic_only)}")
    print()
    print("Category counts (among all rows, includes any false fires on clean rows):")
    for c in CATEGORY_COLUMNS:
        print(f"  {c:15s}: {category_counts[c]}")
    print()
    print(f"⚠️  Toxic rows with NO category matched (need manual labeling): {no_category_toxic} "
          f"out of {len(toxic_only)} ({no_category_toxic/len(toxic_only)*100:.1f}%)")
    print()
    print("-" * 70)
    print("STEP 3: HUMAN VERIFICATION - sample review (first 15 toxic rows)")
    print("-" * 70)
    for r in review_rows[:15]:
        print(f"  [{r['id']}] {r['comment_text']!r}")
        print(f"        -> suggested: {r['suggested_labels']}")
    print()
    print(f"Full review sheet saved to: {category_path}")
    print(f"Toxic-only subset saved to: {toxic_path}")
    print(f"Final multi-label dataset saved to: {multilabel_path}")

    return final_rows, no_category_toxic


if __name__ == "__main__":
    run_module_13()
