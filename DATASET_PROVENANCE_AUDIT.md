# Dataset Provenance & Contribution Audit — CyberShield Tanglish

Scope: audit only. No source files, dataset files, metrics, or model
artifacts were modified while producing this document. All statements
below are backed by a file/line reference or a live command output —
nothing is inferred.

## 1. Dataset source

**Two distinct datasets exist in this repo. Only one is used by the live app.**

| File | Rows | Label type | Source | Used in `core/predictor.py`? |
|---|---|---|---|---|
| `data/multilabel_dataset.csv` (= `toxic_comments.csv` + `category_labels.csv`) | 241 | 6 columns: `is_toxic` + 5 categories | Hand-built (README.md:134–140) | **Yes — this is the live model's training data** |
| `archive.zip` / `merged.csv` | 990 | 1 column: `bully`/`non bully` | **Kaggle** (README.md:143) | **No** |

Verified directly: `grep -rln "models_kaggle_binary\|kaggle_binary" core/ app.py` returns
**zero matches** — nothing in the live pipeline touches the Kaggle-derived
model or data.

**Kaggle attribution status:** README.md line 143 states the source
explicitly (`source: Kaggle`) but originally did not include a dataset
name, URL, uploader, or license. **Resolved by user (Shine):**

- Dataset: "Cyberbullying Dataset Tanglish"
- URL: https://www.kaggle.com/datasets/mrchamp/cyberbullying-dataset-tanglish
- Uploader: mrchamp
- License: **not confirmed by this audit** — Kaggle's license field wasn't
  retrievable via automated fetch (JS-rendered page). Check the page
  directly for the license badge before quoting reuse terms in the
  report; most Kaggle datasets are CC-family but this must be verified
  per-dataset, not assumed.

## 2. Dataset usage

- **Loader for the live model:** `core/module14_train_category_models.py` and `scripts/retrain_with_frozen_test.py` both read `data/multilabel_dataset.csv` exclusively.
- **Columns used:** `comment_text` (feature) + `is_toxic`, `insult`, `threat`, `hate_speech`, `body_shaming`, `harassment` (labels).
- **Rows used:** all 241, no subsetting.
- **Frozen splits confirmed Kaggle-free:** `data/frozen_train_pool.csv` (192 rows) + `data/frozen_test_set.csv` (49 rows) sum to exactly 241 — both drawn only from the hand-built set. Verified zero row-content overlap between the two files.
- **Annotation script input path:** `core/module13_annotation.py` line 28 points to `../../tanglish_dataset/tanglish_toxicity.csv` — a path **outside this zip's contents**. That raw pre-annotation file is not present in what you uploaded, so the human-verification *process* is documented in code but the *original seed file* itself is **Cannot verify** from this submission alone.

## 3. Data modifications — item by item

| Item | Status | Evidence |
|---|---|---|
| Missing-value handling | Confirmed | `multilabel_dataset.csv`: 0 nulls (live check) |
| Duplicate removal | Confirmed | 0 duplicate `comment_text` rows (live check) |
| Label normalization | Confirmed | Binary Kaggle `bully`/`non bully` → `is_toxic` 0/1 mapping, `scripts/merge_kaggle_data.py` |
| Text normalization | Confirmed | `core/normalizer.py` (elongation collapsing), applied at inference in `core/predictor.py` |
| Category mapping | **Not found** for Kaggle rows | `merge_kaggle_data.py`'s own docstring: 5 category columns left `NaN`, not derived — by design, not oversight |
| Tanglish spelling transformation | Confirmed | `lexicons/*.json` `variants` fields + fuzzy matching in `core/lexicon_engine.py` |
| New sample addition | Confirmed (hand-built set) | 241 hand-built rows exist; process for creating them documented in `core/module13_annotation.py`, though the raw pre-annotation seed file itself is Cannot verify (see §2) |
| Manual annotation | Partially confirmed | Code path exists (`module13_annotation.py` = auto-prelabel + human review step); cannot verify from the zip alone that every one of the 241 rows was actually reviewed by a human, only that the mechanism exists |
| Class balancing | Not found | No oversampling/undersampling code found anywhere in `core/` or `scripts/` |
| Train/test splitting | Confirmed | `train_test_split(test_size=0.2, random_state=42, stratify=...)`, `core/evaluation.py` |
| Frozen split creation | Confirmed | `scripts/retrain_with_frozen_test.py`, matched by `comment_text` not index |
| Leakage prevention | Confirmed | Frozen test set matched by content; live-verified 0 overlap |

## 4. Project-created contribution (with exact file/function citations)

| Component | File / Class / Function |
|---|---|
| Tanglish normalization | `core/normalizer.py` → `normalize()`, `collapse_elongation()` |
| Exact lexicon matching | `core/lexicon_engine.py` → `LexiconEngine.exact_match()` |
| Fuzzy matching | `core/lexicon_engine.py` → `LexiconEngine.fuzzy_match()` (difflib, 0.84 cutoff) |
| Phrase matching | `core/lexicon_engine.py` → `LexiconEngine.phrase_match()` |
| Proximity matching | `core/lexicon_engine.py` → `LexiconEngine.proximity_match()` |
| Supportive-word dampening | `lexicons/supportive_words.json` + scoring logic in `LexiconEngine.calculate_scores()` |
| 5 category classifiers | `core/module14_train_category_models.py`, artifacts in `models/task2_*.pkl` |
| Hybrid verdict engine | `core/predictor.py` → `Predictor._compute_verdict()`, incl. `weak_class_downgrade` rule |
| clean/toxic/review_needed states | `core/predictor.py` → `Predictor.predict()` return `verdict` field |
| Explanation generation | `core/explainability.py`, `core/rag_engine.py` |
| Human-review queue | `core/review_queue.py` |
| Bias regression tests | `tests/test_bias.py` |
| Ablation study | `core/ablation_study.py`, `outputs/ablation_results.json` |
| Frozen held-out evaluation | `scripts/retrain_with_frozen_test.py` |
| Streamlit application | `app.py` + Streamlit pages |
| Evaluation/export reports | `core/evaluation.py`, `core/export_reports.py` |
| Pipeline regression tests | `tests/test_pipeline.py` (added this session — normalizer, exact/fuzzy/phrase/proximity, end-to-end) |

**This list is long relative to the dataset-collection work — that
asymmetry is the actual point to make in the report:** the dataset is
small and mostly hand-built; the engineering built on top of it is
the substantial project contribution.

## 5. Dataset statistics (live-verified, not copied from any JSON)

- Total rows: 241 | Columns: 7 (`comment_text` + `is_toxic` + 5 categories)
- Missing values: 0 | Duplicate rows: 0
- `is_toxic` positives: 120 / 241
- Category positives: insult (highest), threat, hate_speech, body_shaming (10), harassment (8) — the last two below the project's own 15-positive reliability threshold
- Frozen train pool: 192 rows | Frozen test set: 49 rows | Overlap: 0 rows

## 6. Kaggle attribution risk — problematic statements found

None of the checked files (`README.md`, no `report.docx`/LinkedIn/resume
draft present in this zip) currently claim the full dataset is
self-created — README.md is explicit that the 241-row set is hand-built
and that a separate 990-row Kaggle set exists but isn't used for
training. **Risk is currently low, but only because you haven't yet
written the report/LinkedIn/resume text.** The risk appears the moment
someone writes "we built a dataset of 1,231 Tanglish comments" or
similar — that would misrepresent the 990 untrained Kaggle rows as
contributing to the live model.

## 7. Limitations
- Kaggle listing name/URL now confirmed (see §1); **license still needs manual confirmation** on the Kaggle page before the report cites reuse terms.
- The pre-annotation seed file for the 241 hand-built rows isn't in this zip, so "was every row human-reviewed" rests on code-level evidence (the mechanism exists) rather than a verifiable annotation log.
- The exploratory Kaggle-merged binary model (`models_kaggle_binary/`) exists and has real cross-source transfer numbers (worth mentioning as "future work / exploratory analysis" — see Viva Q&A) but is not part of the deployed system.

## Final classification

- **Dataset source:** Hand-built (241 rows, live model) + Kaggle (990 rows, exploratory only, not trained on)
- **Dataset contribution level:** Low–Medium (small hand-built set; Kaggle set explicitly not used for the deployed model)
- **Project engineering contribution:** High — normalization, 4-mode lexicon engine, 5-category ML, hybrid verdict logic, explainability, bias testing, ablation study, frozen evaluation, full app
- **Academic honesty risk:** Low currently, contingent on report wording — do not describe the dataset as self-created in full, do not claim 1,231 rows trained the live model
- **Report readiness:** Ready — Kaggle source URL/name now on file (see §1). One open item: confirm the license badge on the Kaggle page.
- **Changes required before Phase 5:** None to code. One action item for you: check the license field on the Kaggle page.
