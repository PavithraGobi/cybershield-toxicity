"""
Ablation Study: Elongation-Collapsing Normalization (spec item 6.3)

Question this answers: does core/normalizer.py's collapse_elongation()
actually improve recall, or does it do nothing / hurt precision? Per the
v3 spec's explicit instruction ("don't ship this as a silent improvement"
- spec section 6.3), this is measured before normalize() is wired into
predictor.py's simple_tokenize(), not assumed.

IMPORTANT, READ BEFORE TRUSTING THE NUMBERS BELOW:
data/multilabel_dataset.csv (241 rows) contains ZERO comments with any
3+ character run already in them - confirmed by direct regex scan, see
PART 1 below. That means a naive "run the existing dataset through the
predictor with normalization on vs. off" ablation would report a 0.0000
difference on every metric - not because normalization doesn't help,
but because this dataset has no elongated text for it to act on at all.
Reporting that 0.0000 as "normalization doesn't help" would be a FALSE
NEGATIVE caused by a test with no signal in it, not a real finding.

So this script does two separate things, and reports both honestly:

  PART 1 - Sanity check on the real dataset (proves the above claim with
  numbers, doesn't hide that the real-dataset ablation is a non-event).

  PART 2 - Synthetic elongation test: take the 120 real toxic rows,
  mechanically elongate ONE lexicon-bearing word per row (e.g.
  "kevalama" -> "kevalamaaaa", "ugly" -> "uglyyyy") to simulate the kind
  of informal spelling the normalizer targets, then run the real
  Predictor (core.predictor.Predictor, not reimplemented) on both the
  elongated and un-normalized text vs. the elongated-then-normalized
  text. This isolates exactly one variable - whether normalize() is
  applied - so any recall difference is attributable to it and nothing
  else.

  This synthetic test is honestly synthetic, not real user data. It
  tells you "if comments like this appear, does normalization help
  catch them" - it does NOT tell you how common such comments actually
  are in the wild for this app's real users. That's a real limitation;
  it's reported as one in the output, not glossed over.

Clean rows are also elongated and tested for false positives, since
normalization that increases recall by also increasing false positives
isn't an unambiguous win - see PART 2's clean-row block.

Run with:
    python core/ablation_normalizer.py
(from the project root, so the core.* and data/ paths resolve)
"""

import os
import json
import random
import re

import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

from core.predictor import Predictor
from core.normalizer import normalize, collapse_elongation

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = os.path.join(BASE_DIR, "data", "multilabel_dataset.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "outputs", "ablation_normalizer_results.json")

RANDOM_STATE = 42  # fixed so which word gets elongated is reproducible

ELONGATION_PATTERN = re.compile(r"(.)\1{2,}")

# How many extra repeats to inject when constructing synthetic elongated
# text. 4 extra (-> 5 total in a row) is comfortably inside what
# collapse_elongation's 3+-trigger catches, and is a realistic amount of
# "really emphatic" typing (e.g. "uglyyyyy") rather than an exaggerated
# edge case chosen to flatter the result.
INJECTED_REPEATS = 4


def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Could not find {DATA_PATH}.")
    df = pd.read_csv(DATA_PATH)
    required_cols = {"comment_text", "is_toxic"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df


def evaluate(y_true, y_pred, label: str) -> dict:
    """Same metric set/format as core/ablation_study.py's evaluate(),
    so this script's output is consistent with the rest of the
    project's reporting instead of inventing a fourth metric style."""
    return {
        "condition": label,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
    }


# ── PART 1: sanity check on the real, unmodified dataset ──────────────

def part1_real_dataset_has_no_elongation(df: pd.DataFrame) -> dict:
    has_elongation = df["comment_text"].apply(
        lambda t: bool(ELONGATION_PATTERN.search(t.lower()))
    )
    n_with = int(has_elongation.sum())
    return {
        "n_total_rows": len(df),
        "n_rows_with_existing_elongation": n_with,
        "conclusion": (
            "Dataset has zero pre-existing elongated text - an ablation run "
            "directly on this CSV would show no difference, by construction, "
            "not because normalization is ineffective."
            if n_with == 0 else
            f"{n_with} rows already contain elongated text - a direct "
            f"before/after run on this CSV is meaningful, see those numbers too."
        ),
    }


# ── PART 2: synthetic elongation injection ─────────────────────────────

def find_lexicon_word_to_elongate(text: str, engine) -> str:
    """Pick one token from this comment that the LexiconEngine actually
    has on file (insults vocab) to elongate - so the injected elongation
    sits exactly on the word whose detection we're testing, not on an
    arbitrary/irrelevant word in the sentence."""
    insult_vocab = set(engine._exact_lookup.get("insults", {}).keys())
    for raw_tok in text.lower().replace(",", "").replace(".", "").split():
        if raw_tok in insult_vocab and len(raw_tok) >= 3:
            return raw_tok
    return None


def elongate_word_in_text(text: str, target_word: str, repeats: int) -> str:
    """Replace the first case-insensitive whole-word occurrence of
    target_word with an elongated version (last character repeated
    `repeats` extra times), preserving the rest of the sentence exactly."""
    pattern = re.compile(r"\b" + re.escape(target_word) + r"\b", re.IGNORECASE)

    def _replace(match):
        word = match.group(0)
        return word + word[-1] * repeats

    new_text, n_subs = pattern.subn(_replace, text, count=1)
    return new_text if n_subs == 1 else None


def build_synthetic_set(df: pd.DataFrame, engine, random_state: int) -> pd.DataFrame:
    """For every toxic row where an insult-vocab word can be found and
    elongated, build a synthetic elongated version. Rows where no
    elongatable word is found are dropped from the synthetic set (not
    forced in artificially) - reported as a count, not hidden."""
    rng = random.Random(random_state)
    rows = []
    for _, row in df.iterrows():
        target = find_lexicon_word_to_elongate(row["comment_text"], engine)
        if target is None:
            continue
        elongated = elongate_word_in_text(row["comment_text"], target, INJECTED_REPEATS)
        if elongated is None:
            continue
        rows.append({
            "original_text": row["comment_text"],
            "elongated_text": elongated,
            "elongated_word": target,
            "is_toxic": row["is_toxic"],
        })
    return pd.DataFrame(rows)


def run_predictor_on_texts(predictor: Predictor, texts: list) -> list:
    return [int(predictor.predict(t)["is_toxic"]) for t in texts]


def part2_synthetic_elongation_test(df: pd.DataFrame, predictor: Predictor) -> dict:
    engine = predictor.engine

    toxic_df = df[df["is_toxic"] == 1].reset_index(drop=True)
    clean_df = df[df["is_toxic"] == 0].reset_index(drop=True)

    synth_toxic = build_synthetic_set(toxic_df, engine, RANDOM_STATE)
    synth_clean = build_synthetic_set(clean_df, engine, RANDOM_STATE)

    n_toxic_total = len(toxic_df)
    n_toxic_elongated = len(synth_toxic)
    n_clean_total = len(clean_df)
    n_clean_elongated = len(synth_clean)

    result = {
        "n_toxic_rows_total": n_toxic_total,
        "n_toxic_rows_with_elongatable_insult_word": n_toxic_elongated,
        "n_toxic_rows_skipped_no_insult_vocab_match": n_toxic_total - n_toxic_elongated,
        "n_clean_rows_total": n_clean_total,
        "n_clean_rows_with_elongatable_insult_word": n_clean_elongated,
        "injected_repeats": INJECTED_REPEATS,
        "toxic_recall": None,
        "clean_false_positive_check": None,
    }

    if n_toxic_elongated == 0:
        result["toxic_recall"] = {
            "note": "No toxic rows contained an insult-vocab word that could "
                    "be elongated - cannot measure recall impact this way for "
                    "this dataset/vocab combination."
        }
    else:
        # Condition A: elongated text, NOT normalized (current production behavior)
        preds_before = run_predictor_on_texts(predictor, synth_toxic["elongated_text"].tolist())
        # Condition B: elongated text, WITH normalize() applied first
        normalized_texts = [normalize(t) for t in synth_toxic["elongated_text"]]
        preds_after = run_predictor_on_texts(predictor, normalized_texts)

        y_true = synth_toxic["is_toxic"].tolist()
        metrics_before = evaluate(y_true, preds_before, "elongated_no_normalization")
        metrics_after = evaluate(y_true, preds_after, "elongated_with_normalization")

        result["toxic_recall"] = {
            "before_normalization": metrics_before,
            "after_normalization": metrics_after,
            "recall_improvement": round(
                metrics_after["recall"] - metrics_before["recall"], 4
            ),
            "n_rows_flipped_from_missed_to_caught": sum(
                1 for b, a in zip(preds_before, preds_after) if b == 0 and a == 1
            ),
            "n_rows_flipped_from_caught_to_missed": sum(
                1 for b, a in zip(preds_before, preds_after) if b == 1 and a == 0
            ),
        }

    if n_clean_elongated == 0:
        result["clean_false_positive_check"] = {
            "note": "No clean rows contained an insult-vocab word - "
                    "false-positive check not applicable for this vocab."
        }
    else:
        preds_before = run_predictor_on_texts(predictor, synth_clean["elongated_text"].tolist())
        normalized_texts = [normalize(t) for t in synth_clean["elongated_text"]]
        preds_after = run_predictor_on_texts(predictor, normalized_texts)

        # Also check the UNMODIFIED original text (no elongation injected
        # at all) - distinguishes "normalization broke a clean prediction"
        # from "this row was already misclassified before this ablation
        # touched it, and elongation/normalization had nothing to do with
        # that pre-existing issue."
        preds_on_original = run_predictor_on_texts(
            predictor, synth_clean["original_text"].tolist()
        )

        result["clean_false_positive_check"] = {
            "n_clean_rows_tested": n_clean_elongated,
            "false_positives_on_unmodified_original_text": sum(preds_on_original),
            "false_positives_before_normalization": sum(preds_before),
            "false_positives_after_normalization": sum(preds_after),
            "new_false_positives_introduced_by_normalization": sum(
                1 for b, a in zip(preds_before, preds_after) if b == 0 and a == 1
            ),
            "new_false_positives_not_explained_by_preexisting_misclassification": sum(
                1 for orig, b, a in zip(preds_on_original, preds_before, preds_after)
                if orig == 0 and b == 0 and a == 1
            ),
        }

    return result


def main():
    print("=" * 70)
    print("ABLATION: Elongation-Collapsing Normalization (core/normalizer.py)")
    print("=" * 70)

    df = load_data()
    print(f"\nLoaded {len(df)} rows ({df['is_toxic'].sum()} toxic, "
          f"{(df['is_toxic'] == 0).sum()} clean)")

    print("\n--- PART 1: Does the existing dataset already contain elongation? ---")
    part1 = part1_real_dataset_has_no_elongation(df)
    print(f"Rows with pre-existing elongated text: "
          f"{part1['n_rows_with_existing_elongation']} / {part1['n_total_rows']}")
    print(part1["conclusion"])

    print("\n--- PART 2: Synthetic elongation injection test ---")
    print("(Real toxic/clean rows with one insult-vocab word artificially "
          "elongated, e.g. 'ugly' -> 'uglyyyyy' - see module docstring for why)")
    predictor = Predictor()
    part2 = part2_synthetic_elongation_test(df, predictor)

    print(f"\nToxic rows usable for this test: "
          f"{part2['n_toxic_rows_with_elongatable_insult_word']} / "
          f"{part2['n_toxic_rows_total']} "
          f"({part2['n_toxic_rows_skipped_no_insult_vocab_match']} skipped - "
          f"no insult-vocab word found to elongate)")

    tr = part2["toxic_recall"]
    if "recall_improvement" in tr:
        print(f"\nRecall WITHOUT normalization: {tr['before_normalization']['recall']}")
        print(f"Recall WITH normalization:    {tr['after_normalization']['recall']}")
        print(f"Recall improvement:           {tr['recall_improvement']:+.4f}")
        print(f"Rows flipped missed->caught:  {tr['n_rows_flipped_from_missed_to_caught']}")
        print(f"Rows flipped caught->missed:  {tr['n_rows_flipped_from_caught_to_missed']}")
    else:
        print(f"\n{tr['note']}")

    print(f"\nClean rows usable for false-positive check: "
          f"{part2['n_clean_rows_with_elongatable_insult_word']} / "
          f"{part2['n_clean_rows_total']}")
    fp = part2["clean_false_positive_check"]
    if "new_false_positives_introduced_by_normalization" in fp:
        print(f"False positives on UNMODIFIED original text: "
              f"{fp['false_positives_on_unmodified_original_text']} / {fp['n_clean_rows_tested']} "
              f"(pre-existing issue, unrelated to normalization)")
        print(f"False positives before normalization (elongated): "
              f"{fp['false_positives_before_normalization']} / {fp['n_clean_rows_tested']}")
        print(f"False positives after normalization (elongated):  "
              f"{fp['false_positives_after_normalization']} / {fp['n_clean_rows_tested']}")
        print(f"New FPs not explained by pre-existing misclassification: "
              f"{fp['new_false_positives_not_explained_by_preexisting_misclassification']}")
    else:
        print(fp["note"])

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    output = {
        "part1_real_dataset_check": part1,
        "part2_synthetic_elongation_test": part2,
        "limitations": [
            "Part 2 uses synthetically constructed elongated text, not real "
            "user comments - it measures 'if text like this appears, does "
            "normalization help', not 'how often text like this actually "
            "occurs' for this app's real traffic.",
            "Only the 'insults' lexicon category was used to pick words to "
            "elongate (find_lexicon_word_to_elongate), since that's the only "
            "single-token category fuzzy_match already partially covers - "
            "phrase-based categories (threats, harassment) and proximity-"
            "based categories (hate_speech, body_shaming) were not tested "
            "here and may behave differently.",
            "Only one word per row was elongated, and only with one fixed "
            "amount of injected repetition (+4). Real informal typing varies "
            "this amount; results may differ for lighter or heavier "
            "elongation than tested here.",
        ],
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nFull results written to {OUTPUT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
