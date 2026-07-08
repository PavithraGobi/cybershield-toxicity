"""
scripts/merge_kaggle_data.py

EXPLORATORY merge of the hand-built dataset with the Kaggle archive -
NOT a production training-data update.

This script exists to let you LOOK at what a merge would actually
contain, without that output being mistaken for real training input.
Per this project's own provenance decision (see README.md's "Data
Provenance" section and the v3 spec's item 8), archive.zip/merged.csv
is documented but deliberately NOT wired into model training. This
script does not change that - core/predictor.py, module13_annotation.py,
and module14_train_category_models.py are untouched, and nothing in
core/ reads the file this script writes.

Output: data/exploratory_merged_kaggle.csv
(NOT data/merged_training_data.csv - that name was avoided on purpose,
since "training_data" in the filename invites exactly the "just point
the trainer at this" mistake this script is trying not to set up.)

WHY THIS ISN'T A CLEAN 5-CATEGORY MERGE (read before trusting the output):

The hand-built dataset (data/multilabel_dataset.csv) has 6 label
columns: is_toxic, insult, threat, hate_speech, body_shaming,
harassment. The Kaggle source (archive.zip/merged.csv) has exactly ONE
label column - "class", valued "bully" / "non bully". There is no
honest way to derive 5 category labels from a binary label. This
script does NOT attempt to: it fills is_toxic from the Kaggle "class"
column and leaves all 5 category columns as NaN for every Kaggle row.
Concretely, that means:

  - harassment (8 positives) and body_shaming (10 positives) - the two
    categories this project's own metrics.json already flags as too
    small to trust - get ZERO new positive examples from this merge.
    Adding ~910 rows with unknown category labels does not fix that
    problem; seeing the row counts below should make it obvious this
    merge alone doesn't address it.
  - Any future use of this file for training MUST either (a) train a
    separate binary toxic/clean model that ignores the 5 category
    columns entirely, or (b) re-run the Kaggle rows through
    core/lexicon_engine.py to auto-derive category labels the same way
    module13_annotation.py did for the hand-built set - which means
    trusting the same lexicon engine whose recall gaps this project's
    own ablation work (core/ablation_normalizer.py) has been actively
    characterizing, to label 910 new examples with zero human review.
    Neither option is implemented here; this script stops at producing
    the honest merged-but-incomplete table and flagging the gap.

Run from project root:
    python scripts/merge_kaggle_data.py
"""

import os
import zipfile

import pandas as pd

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
HAND_BUILT_PATH = os.path.join(BASE_DIR, "data", "multilabel_dataset.csv")

# This script looks for the Kaggle source two ways, in order, since
# different copies of this project keep it differently:
#   1. An already-extracted data/archive/merged.csv (or similar)
#   2. A zip file containing merged.csv, checked at a couple of likely
#      locations relative to the project, since "archive.zip" wasn't
#      committed inside cyberbully_project_final/ in the copy this
#      script was written against.
KAGGLE_CSV_CANDIDATES = [
    os.path.join(BASE_DIR, "data", "archive", "merged.csv"),
    os.path.join(BASE_DIR, "archive", "merged.csv"),
    os.path.join(BASE_DIR, "..", "archive", "merged.csv"),
]
KAGGLE_ZIP_CANDIDATES = [
    os.path.join(BASE_DIR, "archive.zip"),
    os.path.join(BASE_DIR, "..", "archive.zip"),
]

OUTPUT_PATH = os.path.join(BASE_DIR, "data", "exploratory_merged_kaggle.csv")

CATEGORY_COLUMNS = ["insult", "threat", "hate_speech", "body_shaming", "harassment"]

# Kaggle's class column uses "non bully" (a space, not a hyphen) and
# "bully" - confirmed by inspecting the actual file, not assumed from
# how the label is commonly written elsewhere.
CLASS_TO_IS_TOXIC = {
    "bully": 1,
    "non bully": 0,
}


def find_kaggle_csv() -> str:
    for path in KAGGLE_CSV_CANDIDATES:
        if os.path.exists(path):
            return path

    for zip_path in KAGGLE_ZIP_CANDIDATES:
        if os.path.exists(zip_path):
            extract_dir = os.path.join(BASE_DIR, "data", "_kaggle_extracted")
            os.makedirs(extract_dir, exist_ok=True)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(extract_dir)
            extracted_csv = os.path.join(extract_dir, "merged.csv")
            if os.path.exists(extracted_csv):
                return extracted_csv

    raise FileNotFoundError(
        "Could not find merged.csv (checked extracted-csv candidates and "
        "archive.zip candidates). Place archive.zip at the project root "
        "or extract merged.csv to data/archive/merged.csv and re-run."
    )


def load_hand_built() -> pd.DataFrame:
    if not os.path.exists(HAND_BUILT_PATH):
        raise FileNotFoundError(f"Could not find {HAND_BUILT_PATH}.")
    df = pd.read_csv(HAND_BUILT_PATH)
    required = {"comment_text", "is_toxic"} | set(CATEGORY_COLUMNS)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Hand-built dataset is missing columns: {missing}")
    df["source"] = "hand_built"
    return df


def load_kaggle() -> pd.DataFrame:
    csv_path = find_kaggle_csv()

    # merged.csv is not valid UTF-8 (confirmed by direct inspection -
    # decoding fails partway through on a non-UTF-8 byte). latin-1
    # never raises a decode error for any byte sequence, which is what
    # we want here: this is a raw third-party file, not something to
    # silently drop rows from over an encoding mismatch.
    df = pd.read_csv(csv_path, encoding="latin-1")

    # The file has 4 trailing all-null columns (Unnamed: 4..7) - junk
    # from however the original export added trailing commas. Drop any
    # column that's entirely null rather than hardcoding the exact
    # count/names, so this doesn't break if a slightly different export
    # of the same dataset has a different number of trailing commas.
    df = df.dropna(axis=1, how="all")

    required = {"tweet", "class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Kaggle file is missing expected columns: {missing}. "
            f"Found columns: {df.columns.tolist()}"
        )

    df["class_normalized"] = df["class"].astype(str).str.strip().str.lower()
    unmapped = set(df["class_normalized"].unique()) - set(CLASS_TO_IS_TOXIC.keys())
    if unmapped:
        raise ValueError(
            f"Found class values with no mapping: {unmapped}. "
            f"Expected only {list(CLASS_TO_IS_TOXIC.keys())} - check the "
            f"source file hasn't changed its label spelling."
        )

    df["is_toxic"] = df["class_normalized"].map(CLASS_TO_IS_TOXIC)
    df["comment_text"] = df["tweet"]

    # All 5 category columns are explicitly unknown for every Kaggle
    # row, not guessed or defaulted to 0 - defaulting to 0 would be a
    # silent claim that none of these 462 toxic tweets contain a
    # threat, an insult, hate speech, body-shaming, or harassment,
    # which is not something this binary-labeled source can tell us.
    for cat in CATEGORY_COLUMNS:
        df[cat] = pd.NA

    df["source"] = "kaggle"

    keep_cols = ["comment_text", "is_toxic"] + CATEGORY_COLUMNS + ["source"]
    return df[keep_cols]


def print_label_distribution(df: pd.DataFrame, title: str) -> None:
    print(f"\n{title}")
    print(f"  is_toxic=1 (toxic): {(df['is_toxic'] == 1).sum()}")
    print(f"  is_toxic=0 (clean): {(df['is_toxic'] == 0).sum()}")
    for cat in CATEGORY_COLUMNS:
        known = df[cat].notna()
        n_known = known.sum()
        if n_known == 0:
            print(f"  {cat}: 0 known (100% unlabeled in this slice)")
        else:
            n_pos = (df.loc[known, cat] == 1).sum()
            print(f"  {cat}: {n_pos} positive / {n_known} known "
                  f"({(df[cat].isna()).sum()} unlabeled)")


def main():
    print("=" * 70)
    print("EXPLORATORY Kaggle merge - NOT production training data")
    print("=" * 70)

    hand_built = load_hand_built()
    n_hand_built = len(hand_built)
    print(f"\nHand-built rows loaded:  {n_hand_built}  (from {HAND_BUILT_PATH})")

    kaggle = load_kaggle()
    n_kaggle = len(kaggle)
    print(f"Kaggle rows loaded:      {n_kaggle}")

    hand_built_cols = ["comment_text", "is_toxic"] + CATEGORY_COLUMNS + ["source"]
    merged = pd.concat(
        [hand_built[hand_built_cols], kaggle[hand_built_cols]],
        ignore_index=True,
    )
    n_total = len(merged)
    print(f"Total merged rows:       {n_total}")

    print_label_distribution(hand_built, "Label distribution - HAND-BUILT only:")
    print_label_distribution(kaggle, "Label distribution - KAGGLE only:")
    print_label_distribution(merged, "Label distribution - MERGED (combined):")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    merged.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 70)
    print(f"Written to: {OUTPUT_PATH}")
    print("=" * 70)
    print(
        "\nREMINDER: this file has 5 category columns fully unlabeled for "
        f"{n_kaggle} of {n_total} rows ({n_kaggle / n_total:.0%}). It is NOT "
        "a drop-in replacement for data/multilabel_dataset.csv and nothing "
        "in core/ reads this file. See this script's module docstring "
        "before using it for anything beyond looking at the numbers."
    )


if __name__ == "__main__":
    main()
