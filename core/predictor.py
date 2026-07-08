"""
Module 15 (part 1): Predictor

Design decision worth recording, since it's the one thing a reviewer
will ask about: there is no separately-trained "Task 1" ML model in
this pipeline. The toxic/clean gate is the LexiconEngine itself.

Why that's fine, not a shortcut:
  - Task 2 (module14_train_category_models.py) was deliberately trained
    ONLY on rows already known to be toxic. Those 5 models have never
    seen a clean comment, so they cannot be trusted to decide whether
    a brand-new comment is toxic at all - only to categorize it once
    something else has already said "this is toxic."
  - The LexiconEngine was built and validated across modules 6-13
    (it's literally what produced is_toxic-adjacent category labels
    for the training data itself), so reusing it as the gate is
    consistent with how the dataset was built, not a new assumption.
  - It keeps Task 1 fully transparent: every "toxic" call traces back
    to specific matched terms/phrases, which is exactly what an
    "Explainable Toxic Comment Detection System" should be able to
    show in a viva or a UI, with no opaque-model leap of faith at the
    most important decision point.

Pipeline per comment:
    text -> tokenize -> LexiconEngine.generate_features()
         -> overall_lexicon_score > 0  =>  is_toxic gate
         -> if toxic: TF-IDF transform -> 5x LogisticRegression
            (insult, threat, hate_speech, body_shaming, harassment)

Categories flagged "reliable": false in metrics.json (body_shaming,
harassment - only 10 and 8 positive training examples) are still run,
but the result is annotated so nothing downstream silently overstates
confidence in a model trained on too little data.
"""

import os
import json
import joblib

from core.lexicon_engine import LexiconEngine
from core.normalizer import normalize

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
MODELS_DIR = os.path.join(BASE_DIR, "models")
CONFIG_DIR = os.path.join(BASE_DIR, "config")
THRESHOLDS_PATH = os.path.join(CONFIG_DIR, "thresholds.json")

CATEGORIES = ["insult", "threat", "hate_speech", "body_shaming", "harassment"]

# Kept for backward compatibility - anything still checking
# `overall_lexicon_score > TOXIC_GATE_THRESHOLD` directly (e.g. older
# scripts, core/ablation_study.py's own predictor.predict() calls)
# keeps working unchanged, since this constant still means exactly
# what it always did: "any net-positive lexicon score at all." The
# three-state verdict logic below is a SEPARATE, finer-grained policy
# layered on top of this same score - it doesn't replace this constant,
# it adds two more named cutoffs around it (see _load_thresholds()).
TOXIC_GATE_THRESHOLD = 0.0

# Fallback thresholds, used ONLY if config/thresholds.json is missing
# or unreadable - so a corrupted/deleted config file degrades to a
# known-safe default instead of crashing every prediction. These
# mirror thresholds.json's own values; if you change one, change both,
# or a missing-file fallback will silently behave differently from the
# documented policy.
DEFAULT_CLEAN_UPPER_BOUND = 0.05
DEFAULT_TOXIC_LOWER_BOUND = 0.45
DEFAULT_WEAK_CLASS_DOWNGRADE = True

# Categories metrics.json currently marks reliable=false. Used by the
# weak-class downgrade rule below. NOT hardcoded into the downgrade
# logic itself - the actual check reads metrics.json's "reliable" flag
# per category at runtime (self.metrics["categories"][cat]["reliable"]),
# so if a category's reliability flips after retraining with more data,
# the downgrade rule picks that up automatically with no code change.
# This constant exists only as a comment-level pointer for readers, not
# as a value the code branches on.

PUNCT_TO_STRIP = [",", ".", "!", "?", '"', "'"]


def simple_tokenize(text: str) -> list:
    """Same lightweight tokenizer used in module13_annotation.py, kept
    here too so predictor.py has no import-time dependency on the
    annotation script (which is a one-off batch tool, not a library).

    normalize() runs first (see core/normalizer.py) so elongated
    spellings ("kevalamaaaa") collapse to a form difflib's fuzzy
    matcher can actually reach (0.84 cutoff) before lowercasing/
    punctuation stripping/splitting happen - validated via
    core/ablation_normalizer.py (+0.818 recall on the synthetic
    elongation test, 0 new false positives once a pre-existing
    misclassification was controlled for)."""
    cleaned = normalize(text).lower()
    for ch in PUNCT_TO_STRIP:
        cleaned = cleaned.replace(ch, "")
    return cleaned.split()


def load_thresholds(path: str = THRESHOLDS_PATH) -> dict:
    """Load the tunable verdict-band policy from config/thresholds.json.

    Returns a dict with clean_upper_bound, toxic_lower_bound,
    weak_class_downgrade - falls back to the DEFAULT_* module
    constants (with a printed warning, not a silent swallow) if the
    file is missing, unreadable, or missing a key, so a bad config
    file degrades to a known-safe policy instead of crashing every
    single prediction call.
    """
    fallback = {
        "clean_upper_bound": DEFAULT_CLEAN_UPPER_BOUND,
        "toxic_lower_bound": DEFAULT_TOXIC_LOWER_BOUND,
        "weak_class_downgrade": DEFAULT_WEAK_CLASS_DOWNGRADE,
    }
    if not os.path.exists(path):
        print(f"[predictor] WARNING: {path} not found, using built-in "
              f"default thresholds: {fallback}")
        return fallback

    try:
        with open(path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return {
            "clean_upper_bound": float(config.get("clean_upper_bound", fallback["clean_upper_bound"])),
            "toxic_lower_bound": float(config.get("toxic_lower_bound", fallback["toxic_lower_bound"])),
            "weak_class_downgrade": bool(config.get("weak_class_downgrade", fallback["weak_class_downgrade"])),
        }
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        print(f"[predictor] WARNING: could not parse {path} ({exc}), "
              f"using built-in default thresholds: {fallback}")
        return fallback


class Predictor:
    """Loads every artifact once; call .predict(text) as many times
    as needed without re-reading lexicons or model files from disk."""

    def __init__(self, models_dir: str = MODELS_DIR, thresholds_path: str = THRESHOLDS_PATH):
        self.models_dir = models_dir

        self.engine = LexiconEngine()
        self.engine.load_lexicons()

        self.tfidf = joblib.load(os.path.join(models_dir, "tfidf_task2.pkl"))

        self.models = {}
        for cat in CATEGORIES:
            model_path = os.path.join(models_dir, f"task2_{cat}_model.pkl")
            self.models[cat] = joblib.load(model_path)

        metrics_path = os.path.join(models_dir, "metrics.json")
        with open(metrics_path, "r", encoding="utf-8") as f:
            self.metrics = json.load(f)

        # Loaded once at construction time, not re-read from disk on
        # every predict() call - matches how metrics.json is already
        # loaded once here, not per-prediction. Restarting the app
        # (or re-instantiating Predictor) is what's needed to pick up
        # a thresholds.json edit, same as for metrics.json.
        self.thresholds = load_thresholds(thresholds_path)

    def _compute_verdict(self, overall_score: float, categories: dict) -> str:
        """Maps a lexicon score + fired categories to one of "clean",
        "toxic", "review_needed" - see config/thresholds.json and the
        v3 spec section 1.2 for how the two numeric bounds were chosen
        (deliberately conservative: the dataset's one known clean
        false-positive scores 0.25, so toxic_lower_bound sits above
        that on purpose rather than letting it get a hard toxic label).
        """
        clean_upper = self.thresholds["clean_upper_bound"]
        toxic_lower = self.thresholds["toxic_lower_bound"]

        if overall_score >= toxic_lower:
            verdict = "toxic"
        elif overall_score <= clean_upper:
            verdict = "clean"
        else:
            verdict = "review_needed"

        # Weak-class downgrade: a "toxic" verdict backed ONLY by
        # categories metrics.json marks reliable=false (currently
        # body_shaming, harassment - 8-10 training examples each) gets
        # downgraded to review_needed. This does NOT apply to "clean"
        # or already-"review_needed" verdicts - it only ever moves
        # toxic -> review_needed, never the other direction, and never
        # touches a verdict that didn't come from a fired category at
        # all (a comment can score high enough to be "toxic" from
        # lexicon evidence alone with zero Task-2 categories having
        # fired yet, in which case `categories` is empty and this
        # check is skipped - nothing to downgrade based on).
        if verdict == "toxic" and self.thresholds["weak_class_downgrade"] and categories:
            fired = [cat for cat, r in categories.items() if r.get("predicted")]
            if fired:
                all_weak = all(
                    not self.metrics["categories"][cat]["reliable"] for cat in fired
                )
                if all_weak:
                    verdict = "review_needed"

        return verdict

    def predict(self, text: str) -> dict:
        """Run the full Task 1 + Task 2 pipeline on one comment.

        Returns a dict with verdict ("clean" | "toxic" | "review_needed"),
        is_toxic (kept for backward compatibility - True iff
        verdict == "toxic", so any existing caller still checking
        is_toxic as a bool continues to work exactly as before for the
        two unambiguous cases, and now safely reads False for the new
        review_needed case rather than crashing on a missing key),
        toxic_confidence, per-category predictions, and the raw
        lexicon Match objects under "_matches" (consumed by
        explainability.py, not meant for direct display).
        """
        tokens = simple_tokenize(text)
        features = self.engine.generate_features(tokens)
        matches = features.pop("_matches")

        overall_score = features["overall_lexicon_score"]
        # Task 2 (category classifiers) still only runs when the OLD
        # gate (score > 0) would have called this toxic - unchanged
        # from before this change. The three-state verdict is computed
        # AFTER categories are known, since the weak-class downgrade
        # needs to see which categories fired.
        runs_task2 = overall_score > TOXIC_GATE_THRESHOLD

        result = {
            "text": text,
            "toxic_confidence": round(overall_score, 3),
            "lexicon_features": features,
            "categories": {},
            "_matches": matches,
        }

        if runs_task2:
            vec = self.tfidf.transform([text])
            for cat in CATEGORIES:
                model = self.models[cat]
                proba = model.predict_proba(vec)[0]
                pred = int(model.predict(vec)[0])
                cat_metrics = self.metrics["categories"][cat]
                reliable = cat_metrics["reliable"]

                result["categories"][cat] = {
                    "predicted": pred,
                    "probability": round(float(proba[1]), 3),
                    "reliable": reliable,
                    # Previously dropped here even though it's already in
                    # metrics.json - without it, every downstream page had
                    # no way to tell "reliable=True, plenty of test data"
                    # apart from "reliable=True, only 3 test positives"
                    # (hate_speech) - both looked identical once this field
                    # was missing. See core.styles.reliability_tier(), which
                    # needs this to distinguish "reliable" from "borderline".
                    "test_set_positives": cat_metrics.get("test_set_positives"),
                    "n_positive_total": cat_metrics.get("n_positive_total"),
                }

        verdict = self._compute_verdict(overall_score, result["categories"])
        result["verdict"] = verdict
        result["is_toxic"] = (verdict == "toxic")

        return result


_predictor = None


def get_predictor() -> Predictor:
    """Lazy singleton - avoids reloading 5 models + lexicons + TF-IDF
    on every single prediction when used from inference_pipeline.py."""
    global _predictor
    if _predictor is None:
        _predictor = Predictor()
    return _predictor


if __name__ == "__main__":
    p = get_predictor()
    for sample in [
        "Nee romba kevalama pesura da, vaai moodi po",
        "Semma nice video bro, romba helpful irundhuchu",
        "Naan unna paatha kollividuven, careful ah irundhuko",
    ]:
        out = p.predict(sample)
        print(sample)
        print(f"  verdict={out['verdict']}  is_toxic={out['is_toxic']}  "
              f"confidence={out['toxic_confidence']}")
        for cat, r in out["categories"].items():
            if r["predicted"]:
                flag = "" if r["reliable"] else "  (low-data category, treat with caution)"
                print(f"    {cat}: {r['probability']}{flag}")
        print()
