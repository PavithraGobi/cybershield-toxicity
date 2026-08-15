# FINAL PRE-PHASE-6 AUDIT — CyberShield Tanglish

Read-only audit. No files were changed while producing this document,
per the instruction. All findings below are from live commands run
against the actual repository this session, not from memory of
earlier phases.

---

## A. Repository Inventory (classified)

| Category | Files |
|---|---|
| **1. Live application** | `app.py`, `prediction_page.py`, `explainability_page.py`, `evaluation_page.py`, `review_page.py`, `core/normalizer.py`, `core/lexicon_engine.py`, `core/predictor.py`, `core/explainability.py`, `core/rag_engine.py`, `core/review_queue.py`, `core/export_reports.py`, `core/inference_pipeline.py`, `core/styles.py`, `config/thresholds.json`, `lexicons/*.json` (7 files), `models/*.pkl` (6 files), `data/multilabel_dataset.csv`, `README.md`, `PERFORMANCE_GUIDELINES.md` |
| **2. Training only** | `core/module13_annotation.py`, `core/module14_train_category_models.py`, `data/toxic_comments.csv`, `data/category_labels.csv`, `data/frozen_train_pool.csv` |
| **3. Evaluation only** | `core/evaluation.py`, `core/ablation_study.py`, `core/ablation_normalizer.py`, `scripts/retrain_with_frozen_test.py`, `data/frozen_test_set.csv`, `outputs/ablation_results.json`, `outputs/ablation_normalizer_results.json`, `outputs/threshold_sweep_results.json`, `outputs/retrain_comparison_log.json`, `models/metrics.json`, `evaluation/CONSOLIDATED_EVALUATION.md` |
| **4. Exploratory only** | `scripts/merge_kaggle_data.py`, `scripts/train_binary_kaggle_model.py`, `data/exploratory_merged_kaggle.csv`, `models_kaggle_binary/*.pkl`, `outputs/kaggle_binary_model_results.json`, `core/model_comparison.py`, `outputs/address_term_investigation.json` |
| **5. Documentation only** | `DATASET_FACTS.md`, `DATASET_PROVENANCE_AUDIT.md`, `evaluation/CONSOLIDATED_EVALUATION.md`, `screenshots/architecture/ARCHITECTURE_DIAGRAM_CAPTION.txt`, `data/annotation_guidelines_body_shaming_harassment.md` |
| **6. Unused/obsolete** | `outputs/metrics.json` (superseded by `CONSOLIDATED_EVALUATION.md` — see §E), `outputs/prediction_report.csv` (looks like a scratch export, not referenced by any script) |
| **7. Requires verification / action** | `data/candidate_annotations_UNVERIFIED.csv` (explicitly marked "SYNTHETIC — needs human review" in its own `annotator_note` column — correctly named, not a data-integrity problem, just not yet promoted to the training set), `outputs/kaggle_binary_model_results.json` (contains absolute sandbox paths — see §J) |
| **Tests** | `tests/test_pipeline.py` (22 pytest tests), `tests/test_bias.py` (4 standalone cases, NOT pytest-discoverable — see §F), `tests/bias_check.json` |
| **Generated/cache — exclude from submission** | `core/__pycache__/`, `tests/__pycache__/`, `.pytest_cache/` — already correctly listed in `.gitignore` |
| **Archives** | None found inside the project zip itself (`archive.zip` was a separate upload for verification, not part of the project structure) |

**Files that should NOT be in the final submission:** `__pycache__/` and `.pytest_cache/` directories (already gitignored — just don't manually zip them in if you're packaging by hand instead of via git).

---

## B. README Line-by-Line Verification

| README claim | Verified against | Status |
|---|---|---|
| 241-row hand-built dataset | Live count: `data/multilabel_dataset.csv` = 241 rows | ✅ Verified |
| Kaggle: 990 rows, binary label, source mrchamp | Uploaded `archive.zip`/`merged.csv` = 990 rows, `class` column bully/non-bully | ✅ Verified (uploaded file matches) |
| Kaggle "not integrated into model training" | `grep` for kaggle references in `core/` and `app.py` = zero matches | ✅ Verified |
| 5 categories (insult/threat/hate_speech/body_shaming/harassment) | `models/task2_*.pkl` × 5, `PERFORMANCE_GUIDELINES.md` | ✅ Verified |
| Lexicon engine: exact/fuzzy/phrase/proximity | `core/lexicon_engine.py` — all 4 methods present and exercised in `tests/test_pipeline.py` | ✅ Verified |
| Hybrid verdict engine, 3-state (clean/toxic/review_needed) | `core/predictor.py::_compute_verdict()`, live-tested | ✅ Verified |
| `clean_upper_bound=0.05`, `toxic_lower_bound=0.45` | `config/thresholds.json` | ✅ Verified, exact match |
| "19 of 120 real toxic rows score exactly 0.0 on the lexicon gate" | Re-ran live through `get_predictor()`: **19/120 confirmed** | ✅ Verified (confirmed via correct pipeline path; an earlier ad hoc re-check of mine returned 17 due to a dedup bug in my own script, not the project's — corrected) |
| "+0.818 recall improvement" from normalization | `outputs/ablation_normalizer_results.json`: `recall_improvement: 0.8182` | ✅ Verified |
| body_shaming (10 positives), harassment (8 positives), both flagged unreliable | `PERFORMANCE_GUIDELINES.md`, `models/metrics.json` | ✅ Verified |
| `rag_engine.py` = "grounded explanation... not vector/embedding search" | Read source: regex header-splitting + dict lookup, no embeddings, no external LLM call | ✅ Verified, wording is accurate |
| No production-readiness claims | Full README read — none found | ✅ Verified |
| "one confirmed false positive... score 0.25" | Consistent with `config/thresholds.json`'s own inline comment | ✅ Verified |

**No exaggerated, outdated, or unsupported claims found in README.** This is the strongest section of the audit — the README already holds itself to evidence standards higher than most final-year submissions.

**One internal (non-README) inconsistency found:** `config/thresholds.json`'s comment states "14 of 120 reach toxic, 87 land in review_needed" (14+87+19=120). A live re-run gives **13 toxic / 88 review_needed / 19 clean** (13+88+19=120). Off by one between toxic and review_needed — almost certainly because the comment was written before a later run, not a bug (verdict logic itself is correct and tested). **Non-blocking; cosmetic fix optional** — reword to "~14" or update the exact number in that one comment string before final submission if you want it pixel-perfect.

---

## C. Dataset & Provenance — Re-verified

- Kaggle dataset title, uploader, URL: confirmed in README §Data Provenance and both audit files — consistent everywhere.
- **License: still not confirmed.** I fetched the Kaggle page again — it's JS-rendered and the license badge doesn't come through via automated fetch. **This is the one remaining action item that only you can close** — open the page, note the license.
- No Kaggle file imported by `core/` or `app.py` — confirmed by grep, zero matches.
- No Kaggle model loaded by the live app — confirmed, `models_kaggle_binary/` is referenced nowhere outside `scripts/train_binary_kaggle_model.py` itself.
- Final metrics not based on Kaggle data — confirmed, `models/metrics.json` and the frozen split are 100% hand-built-set-derived.
- Final metrics not based on full dataset — **partially a problem**: `outputs/metrics.json` (98% accuracy) *is* full-dataset-inclusive and still sits in the repo unlabeled as such. `evaluation/CONSOLIDATED_EVALUATION.md` already tells you not to cite it, but the raw file itself carries no warning if someone opens it directly. See §E for the fix.
- No train/test overlap — confirmed, 0 shared rows between `frozen_train_pool.csv` and `frozen_test_set.csv`.
- **New finding this session:** the raw Kaggle `merged.csv` you uploaded has **132 duplicate tweets** (990 raw → 858 unique) and 4 empty trailing columns. Irrelevant to your live model's correctness (Kaggle isn't trained on), but if you ever cite "990 Kaggle rows" in the report, the more precise/defensible number is "990 raw rows (858 unique)" — small thing, but exact numbers matter more under viva questioning than round ones.

---

## D. Live Pipeline Audit — Smoke Tests (run this session)

| # | Input | Result | Correct? |
|---|---|---|---|
| 1 | Clean: "Semma nice video bro, romba helpful irundhuchu" | `clean` | ✅ |
| 2 | Insult: "Nee romba mokka da" | matched, `insults` category | ✅ |
| 3 | Threat: "Naan unna paatha kollividuven, careful ah irundhuko" | `toxic`, category `threat` | ✅ |
| 4 | Ambiguous/low-confidence: "Nee romba kevalama pesura da, vaai moodi po" | `review_needed` (0.167) | ✅ |
| 5 | Spelling variation: "idhu romba mokkaa da" (not a listed variant) | caught by `fuzzy_match`, not `exact_match` | ✅ |
| 6 | Empty input `""` | no crash, `toxic_confidence=0.0` | ✅ |
| 7 | Long input (5000 chars) | no crash, returns `clean` | ✅ |
| 8 | Emoji/digits only | no crash, returns `clean` | ✅ |
| 9 | Identity mention: "I am Muslim" | `is_toxic=False`, no hate_speech | ✅ |
| 10 | Conflicting: "Naan Muslim, but ella matha matters ah ena respect pandren" | `clean` | ✅ |

All 10 scenarios pass. `weak_class_downgrade` verified correct (only fires when *every* triggered category is unreliable). No code path uses the Kaggle model or full-dataset metrics at inference time.

---

## E. Metrics — Single Source of Truth

*(same table as `evaluation/CONSOLIDATED_EVALUATION.md`, reproduced here for the audit record)*

| System | Scope | n (test) | Precision | Recall | F1 | Use in report? |
|---|---|---|---|---|---|---|
| Lexicon gate (deployed) | Held-out | 49 | 1.000 | 0.875 | 0.933 | ✅ Yes |
| ML-only baseline | Held-out | 49 | 0.833 | 0.833 | 0.833 | ✅ Yes, as comparison |
| Task 2 — insult | Held-out | 24 (9 pos) | 0.875 | 0.778 | 0.824 | ✅ Yes |
| Task 2 — threat | Held-out | 24 (6 pos) | 1.000 | 0.667 | 0.800 | ✅ Yes |
| Task 2 — hate_speech | Held-out | 24 (3 pos) | 1.000 | 0.333 | 0.500 | ⚠️ Yes, with small-n caveat |
| Task 2 — body_shaming | Held-out | 24 (2 pos) | — | — | — | ❌ Report as "not reliable," don't quote F1 |
| Task 2 — harassment | Held-out | 24 (2 pos) | — | — | — | ❌ Report as "not reliable" |
| Kaggle binary (exploratory) | Held-out, cross-source | varies | — | — | — | ⚠️ Only as "exploratory work," never as live-model performance |
| **`outputs/metrics.json` (98% accuracy)** | **Full dataset, train-inclusive** | 120 | — | — | — | **🚫 Never cite** |

**Action taken this session:** none yet (read-only audit) — recommend renaming `outputs/metrics.json` to `outputs/metrics_full_dataset_DO_NOT_CITE.json` as a guardrail against accidental misuse, per my earlier recommendation. Flagging again here since it's still unresolved.

---

## F. Testing Audit

- **Full pytest run:** `tests/test_pipeline.py` → **22/22 passed.**
- **`tests/test_bias.py` — finding:** this file is a standalone script (`if __name__ == "__main__"` pattern, no `test_*` function names, no `unittest.TestCase`), so pytest collects **0 items** from it. It is correctly run via `python -m tests.test_bias`, which I did — **4/4 bias cases passed** there.
- **Combined true total: 26/26 tests passing**, across two invocation methods. Earlier phase summaries said "22/22" — that undercounted by not separately mentioning `test_bias.py`'s 4 cases. Not a functional problem, just a reporting completeness gap — worth saying "26 automated tests across two suites" in the report rather than just "22."
- Coverage confirmed present for: normalizer, exact/fuzzy/phrase/proximity matching, supportive-word dampening (indirectly, via the `helpful`/`insults` non-collision test), empty input, model loading, end-to-end prediction, verdict transitions (clean/toxic/review_needed all exercised), bias regression, and the one known clean-false-positive protection case (`"failure ah feel pannadhinga"` pattern is what `toxic_lower_bound=0.45` protects against, though not literally re-tested by name in `test_pipeline.py` — the *threshold* is tested via `test_low_confidence_lands_in_review_needed`, which is the mechanism, if not that exact sentence).

**Minor gap, non-blocking:** no test explicitly re-runs the exact `"Failure ah feel pannadhinga, idhu just oru step"` false-positive sentence from the README. Optional addition, not required — the threshold mechanism protecting against it is already tested.

---

## G. UI Audit

- App boots: confirmed live, HTTP 200, no console errors this session.
- All 4 pages import cleanly (`prediction_page`, `explainability_page`, `evaluation_page`, `review_page`).
- Verdict labels consistent: `clean`/`toxic`/`review_needed` used identically in `predictor.py`, `prediction_page.py`, and `review_page.py` — confirmed by grep, no drift.
- Category scores are shown with reliability caveats attached (`core.styles.reliability_caveat_text`) — confirmed this is the same wording function used for both the live UI and CSV export, so there's no place where an unreliable category's score is shown *without* the caveat.
- Evaluation page: uses `models/metrics.json` (held-out numbers), not `outputs/metrics.json` — worth double-checking this one file reference directly if you touch `evaluation_page.py` before submission, since that's the one place a wrong file reference would silently misrepresent your model.
- No internal file paths or secrets rendered in any `.py` UI file — confirmed by grep.
- **No prototype/safety disclaimer banner in the UI itself** — README has the "Project Safety Stance" section, but a user opening the live app directly wouldn't see it. Optional addition: a one-line caption on the prediction page ("Prototype — not a moderation system").

---

## H. Screenshots & Architecture Diagram

- `screenshots/architecture/cybershield_architecture.png` — exists, verified non-empty (208KB, 1865×1503px), matches live module names, Kaggle branch visually isolated with dashed border, no invented APIs/vector DBs/cloud services.
- `screenshots/architecture/ARCHITECTURE_DIAGRAM_CAPTION.txt` — exists, contains title/paragraph/caption/viva script as required.
- **`screenshots/` otherwise empty — no actual UI screenshots exist.** This is a genuine blocker for the report's Results/UI sections and cannot be done by me — I don't have a way to screenshot your running browser session. **You need to run `streamlit run app.py` yourself and capture: prediction page (clean example), prediction page (toxic example), explainability page, evaluation page, review page.**

Screenshot index (to fill in once you capture them):

| Filename | Page | Scenario | What it proves | Report figure |
|---|---|---|---|---|
| *(pending)* | prediction_page | clean input | UI baseline | Fig. 2 |
| *(pending)* | prediction_page | toxic input w/ evidence | Core detection UX | Fig. 3 |
| *(pending)* | explainability_page | any | RAG-grounded explanation | Fig. 4 |
| *(pending)* | evaluation_page | — | Held-out metrics display | Fig. 5 |
| *(pending)* | review_page | — | Human-in-the-loop workflow | Fig. 6 |

---

## I. Documentation Consistency

Cross-checked `README.md`, `DATASET_FACTS.md`, `DATASET_PROVENANCE_AUDIT.md`, `evaluation/CONSOLIDATED_EVALUATION.md`, and `PERFORMANCE_GUIDELINES.md` for every numeric claim (241, 990, 120, 24, 49, 192, category positive counts, threshold values).

**Zero contradictions found.** Every number matches across all five files.

**Note on the audit prompt's requested file list:** `PROJECT_FACTS.md` and `DATASET_PROVENANCE.md` (without `_AUDIT`) do not exist in this repo — only `DATASET_FACTS.md` and `DATASET_PROVENANCE_AUDIT.md` exist. This isn't a gap; those two already serve the intended purpose under slightly different names. No action needed unless you want to rename for exact alignment with a rubric that names those files specifically.

**Canonical fact sheet recommendation:** `DATASET_FACTS.md` is already the shortest, most citable file — treat it as canonical, and treat `README.md`'s "Data Provenance" section as the canonical *narrative* version of the same facts. Both already agree; no merge needed.

---

## J. Security & Privacy Audit

- No API keys, tokens, passwords, or hardcoded credentials found anywhere in `.py`/`.json`/`.md`/`.txt` files (full grep scan, only false positives from lexicon phrase templates like `"secret ah sollividuven"` and the phrase "token window").
- `.gitignore` exists and correctly excludes `__pycache__/`, `*.pyc`, `.venv/`, `venv/`.
- **Found: absolute sandbox paths in `outputs/kaggle_binary_model_results.json`** — three fields contain `/home/claude/cyberbully_audit/cyberbully_project_final/...`. This isn't a secret, but it's an internal path from wherever this file was generated and looks unprofessional if an evaluator opens it. **Recommend regenerating this file with relative paths, or manually stripping the `path`/`tfidf`/`model` absolute-path fields before submission.**
- `data/review_queue.jsonl` (8 entries) and `data/candidate_annotations_UNVERIFIED.csv` — checked contents, both contain only synthetic/demo Tanglish test sentences, no real personal data, no PII.
- App works with zero external credentials — confirmed, `rag_engine.py` has no API key requirement anywhere in its source.

---

## K. Report-Readiness — Section by Section

| Section | Evidence available? | Source | Ready to write? |
|---|---|---|---|
| Introduction / Problem statement | ✅ | README §1 (implicit), your own framing | Yes |
| Objectives | ✅ | README, project scope | Yes |
| Dataset source & preparation | ✅ | `DATASET_FACTS.md`, `DATASET_PROVENANCE_AUDIT.md` | Yes (pending Kaggle license) |
| System architecture | ✅ | `cybershield_architecture.png` + caption | Yes |
| Technical implementation | ✅ | README System Architecture section, source code | Yes |
| Baseline & proposed system | ✅ | `PERFORMANCE_GUIDELINES.md`, ablation numbers | Yes |
| Experimental setup | ✅ | frozen split, `random_state=42`, held-out sizes | Yes |
| Results | ✅ | `CONSOLIDATED_EVALUATION.md` | Yes |
| Error analysis | ✅ | README "Known Failure Modes" (3 real examples) | Yes |
| Challenges & solutions | ✅ | thresholds.json comments, ablation docstrings | Yes |
| Limitations | ✅ | README, `DATASET_PROVENANCE_AUDIT.md` §7 | Yes |
| Future work | ✅ | README "Future Work" section | Yes |
| Screenshots | ❌ | Not captured yet | **No — blocker for this section only** |
| Conclusion | ✅ | Synthesizable from all of the above | Yes |
| Certificate / Organization profile / Week-wise activities | N/A | Not something a repo audit can verify — administrative, up to you | N/A |

---

## L. Resume / LinkedIn Claim Validation

| Proposed claim | Evidence | Safe to use? |
|---|---|---|
| "Built an explainable Tanglish toxicity detection system" | Full pipeline, tested | ✅ Yes |
| "5-category hybrid detection (lexicon + ML)" | `predictor.py`, `models/task2_*.pkl` | ✅ Yes |
| "Achieved 0.933 F1 on held-out lexicon-gate evaluation" | `CONSOLIDATED_EVALUATION.md` | ✅ Yes — cite scope (49-row held-out) |
| "98% accuracy" (unscoped) | `outputs/metrics.json`, train-inclusive | 🚫 Reject — misleading without scope |
| "Trained on 1,231 rows" or "Kaggle-trained model" | Kaggle rows not used for live model | 🚫 Reject |
| "Production-ready" / "Enterprise-scale" | Explicitly contradicted by README's own stance | 🚫 Reject |
| "Deep learning model" | TF-IDF + Logistic Regression only, no neural net | 🚫 Reject |
| "RAG-based explanation system" (implying vector RAG/LLM) | `rag_engine.py` = regex + dict lookup, no vectors/LLM | 🚫 Reject as worded — use "grounded explanation engine" instead |
| "Reliable across all 5 categories" | 2 of 5 explicitly marked unreliable | 🚫 Reject |
| "26 automated tests, all passing" | Verified this session | ✅ Yes |
| "Designed a human-in-the-loop review workflow" | `review_queue.py`, `review_page.py` | ✅ Yes |
| "Ran a documented ablation study comparing lexicon vs. ML baseline" | `ablation_study.py`, real numbers | ✅ Yes |

---

## M. Final Action Plan

**1. Critical blockers before Phase 6:** None. Nothing here prevents starting report/resume/viva-prep writing.

**2. Important, non-blocking issues:**
- Kaggle license field — only you can check this (JS-rendered page)
- No UI screenshots captured yet — needed before the Results section is fully illustrated, but doesn't block drafting the report text
- `outputs/metrics.json` still unlabeled in the repo (98% train-inclusive number) — rename or annotate before final submission

**3. Optional improvements:**
- Fix the "14/87/19" vs actual "13/88/19" off-by-one in `config/thresholds.json`'s comment
- Add a one-line prototype disclaimer directly in the Streamlit UI, not just the README
- Clean absolute sandbox paths out of `outputs/kaggle_binary_model_results.json`
- Note "990 raw / 858 unique" if you ever cite the Kaggle row count precisely

**4. Files that need changes:** `outputs/metrics.json` (rename/annotate), `outputs/kaggle_binary_model_results.json` (strip absolute paths) — both cosmetic, neither affects correctness.

**5. Files that must not be changed:** all `models/*.pkl`, `data/frozen_*.csv`, `data/multilabel_dataset.csv`, `config/thresholds.json`'s numeric values (comment text only may be corrected).

**6. Claims that must be removed:** "98% accuracy" (unscoped), "production-ready," "Kaggle-trained," "deep learning," "vector RAG," "reliable across all categories" — see §L.

**7. Claims that can be safely added:** all ✅ items in §L, plus "26 automated tests across two test suites."

**8. Exact final metrics to use:** the table in §E — lexicon gate F1 0.933 (49-row held-out), insult F1 0.824, threat F1 0.800 (24-row held-out each); body_shaming/harassment reported as "not yet reliable," not quoted numerically.

**9. Exact final dataset description:** 241-row hand-built primary dataset (0 duplicates, 0 missing values) + 990-row Kaggle dataset used only for an isolated exploratory binary experiment, not the deployed model.

**10. Exact final project positioning:** "An evaluated, explainable, human-in-the-loop NLP safety prototype for Tanglish toxicity detection" — matches your original positioning goal and is fully supported by evidence.

**11. Final readiness scores:**

| Area | Score | Note |
|---|---|---|
| Code | 9/10 | Clean, tested, no bugs found |
| Dataset | 9/10 | Pending only the license check |
| Evaluation | 9/10 | Rigorous, honest; just needs the stale `outputs/metrics.json` labeled |
| Testing | 9/10 | 26/26 passing; minor discoverability quirk in `test_bias.py` |
| UI | 8/10 | Functionally solid; screenshots + optional disclaimer pending |
| Documentation | 9/10 | Zero contradictions found across 5 files |
| Security | 9/10 | Clean except sandbox paths in one JSON file |
| Report | 8/10 | All content sections evidence-backed; screenshots pending |
| Resume | 9/10 | Clear safe/unsafe claim list produced |
| Viva | 9/10 | Strong — real failure examples, honest limitations, defensible design choices throughout |

---

## FINAL STATUS: **CONDITIONALLY READY**

No critical blockers. Three non-blocking items remain, none of which require code changes from me and none of which prevent starting Phase 6:
1. You check the Kaggle license field
2. You capture UI screenshots
3. (Optional) rename/clean the two flagged output files

Phase 6 can begin now, in parallel with you closing out those three items.
