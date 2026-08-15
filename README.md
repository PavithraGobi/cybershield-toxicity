# 🛡️ CyberShield Tanglish — Policy & Category Reference
### (RAG Knowledge Base — Policy Layer)

This document is the **"what and why"** layer of CyberShield's documentation.
It defines each detection category in plain language and states the
project's safety stance. It is written in a consistent header format so
it can be split into retrievable chunks (one chunk per category) for the
RAG explanation engine — each chunk is delimited by `---` and starts with
a `### CATEGORY:` heading so a retriever can match on category name
without needing the whole file as context.

---

### CATEGORY: INSULT
**Definition:** Demeaning, derogatory, or offensive language directed at a
person's character, intelligence, abilities, or worth (e.g. calling
someone "stupid," "useless," "mokka"). Distinct from criticism of an idea
or action — insult targets the *person*.
**Lexicon basis:** Single-token and fuzzy-matched terms from
`lexicons/insults.json`, including common Tanglish spelling variants
(e.g. "mokka" / "mokkai" / "mocka").
**Educational note:** Disagreement and criticism are healthy. The line
this category tries to draw is between *"this argument is weak"* and
*"you are stupid"* — the first is debate, the second is an insult.

---

### CATEGORY: THREAT
**Definition:** A statement expressing intent to cause physical harm,
property damage, or stalking/coercive behavior toward a person
(e.g. "naan unna kollividuven," "I will hurt you," "I know where you
live").
**Lexicon basis:** Phrase-template matching from `lexicons/threats.json`,
including Tanglish phrase variants, matched within a token window rather
than as single keywords (so "kill" alone in an unrelated sentence is not
auto-flagged — the full phrase pattern must match).
**Educational note:** This is the highest-severity category in the
system. Even a single matched threat phrase sets a high severity score,
because the real-world cost of missing a genuine threat is much higher
than the cost of a false positive here.

---

### CATEGORY: HATE_SPEECH
**Definition:** Hostile language directed at a person *because of* their
religion, caste, gender identity, sexual orientation, or race — not
because of anything they personally said or did.
**Lexicon basis:** `lexicons/hate_patterns.json` — a hostility term
(e.g. "terrorists," "vidanum") and a group-reference term (e.g.
"muslims," "andha community") must both appear within a configured token
window (`co_occurrence_window_tokens`). Mentioning a group/identity term
*alone* — e.g. "I am Muslim" — never triggers this category by itself.
**Educational note:** This category exists specifically to distinguish
identity *mention* (neutral) from identity *attack* (hostile language
aimed at that identity). See `lexicons/identity_terms.json` and the
`identity_without_attack_flag` feature for how this distinction is made
at the architecture level, not just patched afterward.

---

### CATEGORY: BODY_SHAMING
**Definition:** Negative or mocking commentary about a person's physical
appearance — weight, height, skin colour, face, voice, or dress.
**Lexicon basis:** `lexicons/body_shaming.json` — an appearance term
(e.g. "weight," "mugam") and a negative descriptor (e.g. "ugly,"
"kevalam") must co-occur within a token window.
**Reliability note:** This category currently has very few labeled
training examples (10 positive rows). See `PERFORMANCE_GUIDELINES.md`
for the exact numbers — this category's ML classifier is **not yet
reliable** and predictions should be treated as provisional. The
lexicon-matching layer (used for the toxic/clean gate) is independent of
this and still functions even when the category classifier doesn't.

---

### CATEGORY: HARASSMENT
**Definition:** Repeated, targeted intimidation tactics — threats to
expose private information, leak personal details, organize group
harassment ("ellarum troll pannanga"), or impersonate someone.
**Lexicon basis:** Phrase-template matching from `lexicons/harassment.json`
(exposure threats, doxxing, exclusion/blocking, impersonation sub-types).
**Reliability note:** This category has the fewest labeled examples in
the dataset (8 positive rows) and its ML classifier currently does not
detect harassment correctly — see `PERFORMANCE_GUIDELINES.md`. This is
reported here transparently rather than hidden: the lexicon layer alone
still flags known harassment *phrases*, but the learned classifier on
top of it cannot yet be trusted for this category.

---

### SUPPORTING CONCEPT: IDENTITY MENTION (not a toxicity category)
**Definition:** A term referring to someone's religion, race, gender, or
sexuality (`lexicons/identity_terms.json`), surfaced separately from all
five categories above. Mentioning an identity is never, by itself,
evidence of toxicity — it is only relevant if a hostile/attacking term
also appears nearby (see HATE_SPEECH above).
**Why this exists:** Earlier iterations of toxicity classifiers
(including the English-only Jigsaw-based model in CyberShield v1) showed
a known bias pattern: neutral identity statements like "I am Muslim"
were sometimes misclassified as toxic purely because the word "Muslim"
co-occurred with toxic examples in training data. This project corrects
for that at the architecture level by requiring co-occurrence with a
hostility term, not flagging identity mentions alone.

---

### SUPPORTING CONCEPT: SUPPORTIVE LANGUAGE (dampening factor)
**Definition:** Positive/encouraging terms (`lexicons/supportive_words.json`)
that reduce the overall toxicity score when present, since real comments
can mix criticism with encouragement (e.g. "play konjam mokka aana, semma
try pannita" — partly critical, partly supportive).
**Why this matters:** Without this dampening, a comment that is mostly
supportive but contains one mild negative word could be over-flagged.

---

## Project Safety Stance

CyberShield is built as a **detection and explanation aid**, not an
automatic moderation/punishment system. Every flagged comment shows:
1. Which specific lexicon terms/phrases matched, and why.
2. Which category model(s) fired, and their actual reliability (see
   `PERFORMANCE_GUIDELINES.md`).
3. A clear note when a category's prediction should not yet be trusted
   due to insufficient training data.

A human should always review a flagged comment before any action is
taken — this system surfaces evidence, it does not make final decisions.

---

## Data Provenance

This project's training data (`data/multilabel_dataset.csv`,
`data/toxic_comments.csv`, `data/category_labels.csv` — 241 rows) is
**hand-built**: seed comments were collected/written, then
auto-prelabeled by `LexiconEngine` and verified by a human reviewer
(`core/module13_annotation.py`). The 7 lexicon files (`lexicons/*.json`)
are hand-curated term and phrase lists with hand-written severity
scores and variant spellings — not derived from an external corpus.

A separate public Tanglish dataset (`archive.zip` / `merged.csv`, 990
rows, binary `bully`/`non bully` labeled) was also collected during
this project but is **not integrated into model training**. Source:
["Cyberbullying Dataset Tanglish"](https://www.kaggle.com/datasets/mrchamp/cyberbullying-dataset-tanglish)
by Kaggle user mrchamp. (License terms should be re-checked on the
Kaggle page before any redistribution of this file.) Confirmed by inspection: nothing in `core/` reads this
file, and `module13_annotation.py`'s own input path points elsewhere.
An exploratory merge script (`scripts/merge_kaggle_data.py`) exists to
let you inspect what a combined dataset would actually contain — it
writes to `data/exploratory_merged_kaggle.csv`, a name deliberately
different from anything resembling "training data," and nothing in
`core/` reads that file either.

**Why this dataset isn't simply merged in, even though it would
quadruple the row count:** the hand-built dataset has 6 label columns
(`is_toxic` + the 5 categories); the Kaggle source has exactly one
binary label. There is no honest way to derive 5 category labels from
a binary one — the merge script leaves all 5 category columns
unlabeled (`NaN`, not defaulted to 0) for every Kaggle row, rather than
guessing. Concretely, this means simply merging the files would **not**
fix `harassment` (8 positives) or `body_shaming` (10 positives) — the
two categories this project's own `models/metrics.json` already flags
as too small to trust — since none of the 990 new rows carry a label
for either. Growing those two categories specifically would need either
manual re-annotation of a Kaggle subset, or running it through
`LexiconEngine` to auto-derive category labels the same way Module 13
did for the hand-built set — which means trusting the same lexicon
engine whose recall gaps this project's own ablation work
(`core/ablation_normalizer.py`) has been actively characterizing, to
label 990 new examples with zero human review. Neither is implemented;
this is a real, open gap, not a solved one.

---

## Known Failure Modes

Picked from real, reproducible evidence already in this repo — not
generic "ML struggles with sarcasm" boilerplate, which is true of
nearly every text classifier and says nothing about *this* one
specifically. Each example below was actually run through
`core.inference_pipeline.analyze()`; the output shown is real, not
illustrative.

**Sarcasm and tone the lexicon engine can't see.** The engine has no
concept of tone — it matches terms/phrases, not delivery. A sarcastic
"semma intelligent ah irukka nee" (lit. "you're so intelligent",
meant mockingly) registers `semma` as a positive intensifier and
contributes nothing toward a toxic score, regardless of the speaker's
actual intent. There is no architectural fix for this short of a
model that understands context/tone, which is a different (and much
harder) problem than lexicon or even TF-IDF matching can solve.

**Indirect or implicit toxicity with no matching phrase template.**
`phrase_match()` only catches exact phrase templates plus their listed
variants (`core/lexicon_engine.py`). 19 of the 120 real toxic rows in
`data/multilabel_dataset.csv` score exactly `0.0` on the lexicon gate
and are misclassified as clean for this reason — for example, *"Yarum
un value ah recognize pannamatanga ipdi irundha"* (lit. "nobody will
recognize your worth if you're like this") is hostile in context but
contains no token or phrase any lexicon file lists. This is the
single largest known accuracy gap in the system and is NOT fixed by
the normalization work in `core/normalizer.py` (confirmed directly:
re-running the full dataset through the normalized predictor produces
the exact same 19 misses — elongation collapsing doesn't help when
the underlying issue is a missing phrase template, not a spelling
variant).

**Very short comments give the proximity/window matching almost
nothing to work with.** `hate_speech` and `body_shaming` detection
relies on two terms co-occurring within a token window
(`calculate_scores`'s proximity logic). A 2-3 token comment has too
little room for two qualifying terms to ever land inside that window,
regardless of how the comment was meant. This is a structural
limitation of proximity-based matching on short text, not a tuning
issue — a wider window would catch more short comments but also more
false positives on longer ones.

**One confirmed false positive: supportive language using an insult-
list word.** *"Failure ah feel pannadhinga, idhu just oru step"* (lit.
"don't feel like a failure, it's just one step") — supportive,
labeled clean — is misclassified as toxic (score 0.25) because
"failure" is in `lexicons/insults.json`. The lexicon engine has no
negation or sentiment awareness, so a word's *presence* is treated the
same whether it's used to attack someone or to comfort them. Confirmed
via `tests/test_bias.py`-style direct testing, not assumed; this exact
row is the reason `config/thresholds.json`'s `toxic_lower_bound` is
set conservatively (0.45, not lower) — see `outputs/
threshold_sweep_results.json` for why a lower bound would hard-label
this specific row toxic instead of sending it to review.

---

## System Architecture (for report/viva reference)

```
Comment text
    │
    ▼
core/normalizer.py — collapse character elongation
    │  (e.g. "kevalamaaaa" → "kevalamaa", before tokenization)
    ▼
LexiconEngine (core/lexicon_engine.py)
  exact_match → fuzzy_match → phrase_match → proximity_match
  → calculate_scores → overall_lexicon_score
    │
    ▼
Predictor._compute_verdict()  ← three-state, not binary
  config/thresholds.json: clean_upper_bound / toxic_lower_bound
    │
    ├─ score ≤ clean_upper_bound        → verdict = "clean"
    ├─ score ≥ toxic_lower_bound        → verdict = "toxic"*
    └─ otherwise                        → verdict = "review_needed"
                                            → queued (core/review_queue.py)

  * downgraded to "review_needed" if every category that fired is
    marked reliable:false in metrics.json (currently body_shaming,
    harassment) — a "toxic" score with no reliable category backing it
    doesn't get asserted as a hard verdict either.
    │
    ▼  (toxic comments only, same TF-IDF/category-model step as before)
TF-IDF transform → 5x LogisticRegression (Task 2)
  insult / threat / hate_speech / body_shaming / harassment
    │
    ▼
explainability.py builds:
  - lexicon_explanation (exact matched terms, char offsets)
  - category_model_explanation (top TF-IDF × coefficient words)
  - reliability caveat per category (core.styles.reliability_caveat_text,
    same wording whether shown live or in an exported CSV)
    │
    ▼
Streamlit UI (prediction_page.py / explainability_page.py / review_page.py)
```

**Why a lexicon gate instead of a separate "Task 1" ML model:** the
lexicon engine was already built and validated while producing the
category labels for the training data itself (see
`core/module13_annotation.py`), so reusing it as the toxic/clean gate is
consistent with how the dataset was built — not a new, separately
trusted assumption. It also keeps the most important decision in the
whole pipeline fully transparent and traceable to specific matched
terms, which matters for an "explainable" system.

---

## Future Work

The items below are genuinely **not implemented yet** — listed here as
honest next steps, not features in progress. Each includes why it
would help, since "future work" sections are often just a list of
buzzwords with no reasoning attached.

### 1. Active learning from corrected predictions
Currently, if the system mislabels a comment, that misclassification
is never fed back into training — the same mistake can repeat
indefinitely. A future version could let a reviewer mark a prediction
as wrong, log that comment + the correct label to a queue, and
periodically retrain the affected category model on the accumulated
corrections. This would directly target the data-scarcity problem in
`harassment` (8 examples) and `body_shaming` (10 examples) — the
fastest realistic way to grow those categories is from real
corrected mistakes, not more manual annotation from scratch.

### 2. Tanglish spelling normalization layer — **IMPLEMENTED**
~~Tanglish has heavy phonetic spelling variation...~~ This is now
partially built: `core/normalizer.py` collapses character elongation
(e.g. "kevalamaaaa" → "kevalamaa") *before* lexicon/TF-IDF matching,
called from both `predictor.py`'s and `module13_annotation.py`'s
`simple_tokenize()` so live inference and training-data labeling
normalize identically. This was verified with a real before/after
comparison (`core/ablation_normalizer.py`, per the original plan
above), not assumed: **+0.818 recall** on a synthetic elongation test
built from the real toxic comments, 0 new false positives once a
pre-existing misclassification was controlled for. Full method and
numbers in `core/ablation_normalizer.py`'s own docstring and
`outputs/ablation_normalizer_results.json`.

**Address-term canonicalization ("dei"/"dey"/"deii"/"da" → "da") was
investigated and deliberately NOT built — here's why, since "not done"
without a reason invites someone to redo this same investigation later.**
Searched every `variants` list across all 7 lexicon files for this
pattern directly (`"da"`, `"dei"`, `"dey"`, `"deii"`, `"di"`, `"le"`)
and for any recurring cross-cutting phonetic transformation more
generally, rather than assuming it exists because it's a plausible
Tanglish phenomenon. Findings:
- **Zero matches** for any address-term variant, anywhere, as either a
  canonical term or a listed variant. The pattern this item originally
  named isn't present in this project's actual lexicon data.
- The one real recurring pattern across multiple entries (87 total
  canonical/variant pairs were checked) is English singular/plural
  (`hindu`/`hindus`, `gay`/`gays`, `christian`/`christians`, 14 such
  pairs) — not a Tanglish phonetic phenomenon, and not something
  `normalize()` should collapse anyway, since singular vs. plural
  changes what a sentence means (e.g. for `hate_speech`'s group-
  reference matching), unlike "kevalamaaaa" vs "kevalama" which is
  pure spelling noise around the same meaning.

Building a canonicalization dict here would mean inventing vocabulary
not grounded in this project's actual data, which is the opposite of
what this normalization layer is supposed to do (generalize a pattern
that's *already* repeating across multiple hand-written `variants`
lists, not introduce new terms). Common English shortform expansion
("u" → "you") remains unexplored for the same reason — it would need
its own evidence-gathering pass against real Tanglish comment data
before being worth building, not assumed useful by analogy to standard
English texting shorthand.

### 3. Confidence-based "uncertainty zone" — **IMPLEMENTED**
~~Currently, `core/predictor.py` makes a binary toxic/clean decision...~~
This is now a real three-state verdict: `clean` / `toxic` /
`review_needed`, controlled by `config/thresholds.json` (tunable
without touching code) and computed in `Predictor._compute_verdict()`.
A `review_needed` verdict additionally fires when a `toxic`-range score
is backed *only* by a category `models/metrics.json` marks
`reliable: false` (currently `body_shaming`/`harassment`) — exactly
the case this Future Work item called out. Review-needed comments are
queued (`core/review_queue.py`, append-only JSONL) and shown in a
dedicated Streamlit tab (`review_page.py`) for a human to confirm.

The threshold values themselves (`clean_upper_bound=0.05`,
`toxic_lower_bound=0.45`) are placeholders chosen by inspecting this
dataset's score distribution, not a tuned result — see
`outputs/threshold_sweep_results.json` for the band comparison they
were picked from, and the file's own `_comments` field for the
reasoning (deliberately conservative: looser bounds would let the
dataset's one known false-positive get a hard "toxic" label instead of
landing in review). Actually tuning these against a validation sweep
is the natural follow-up, not yet done.

### 4. Expanding the ablation study
The current ablation (`core/ablation_study.py`) compares the lexicon
gate against one plain ML baseline on one dataset (241 rows). A more
thorough version would test multiple ML baselines (e.g. Linear SVM,
Naive Bayes — already trained for English in CyberShield v1) and
report results across several dataset sizes, to see whether the
lexicon gate's advantage shrinks, stays flat, or grows as more
labeled data becomes available. The honest hypothesis (not yet
tested) is that the gap should shrink as training data grows, since
the ML baseline's main disadvantage right now is simply having too
little data to learn from.
