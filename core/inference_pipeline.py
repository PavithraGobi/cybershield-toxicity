"""
Module 15 (part 3): Inference Pipeline

The single public entry point for the rest of the project (a future
Streamlit/Flask UI, a batch scoring script, tests, anything) so no
caller needs to know about predictor.py or explainability.py
separately, or in what order to call them - matches the pattern
already used in the v1 refactor (core/predict.py as the one place
app.py and train.py both call into) so the project stays consistent
about where "the answer" comes from.

    from core.inference_pipeline import analyze
    result = analyze("Nee romba kevalama pesura da")

`result` is plain dicts/lists/numbers/strings/None throughout, so it's
already JSON-serializable for an API response.
"""

import json

from core.predictor import get_predictor
from core.explainability import build_full_explanation
from core.review_queue import enqueue


class InferencePipeline:
    def __init__(self):
        self.predictor = get_predictor()

    def analyze(self, text: str) -> dict:
        prediction = self.predictor.predict(text)
        matches = prediction.pop("_matches")

        prediction["explanation"] = build_full_explanation(
            text=text,
            matches=matches,
            fired_categories=prediction["categories"],
            tfidf=self.predictor.tfidf,
            models=self.predictor.models,
            metrics=self.predictor.metrics,
        )

        # enqueue() itself guards on verdict == "review_needed" (see
        # core/review_queue.py), so this call is always safe to make
        # unconditionally here - every analyze() call gets a chance to
        # queue itself, and non-review_needed results are silently
        # skipped (enqueue returns None) rather than this function
        # needing to duplicate that check. Note this DOES mean
        # analyzing the exact same borderline comment twice queues it
        # twice - deliberately not deduplicated here, since dedup-by-
        # text would need a decision about case/whitespace/normalization
        # equivalence that's out of scope for this change; a reviewer
        # seeing the same comment queued twice is a minor UI nuisance,
        # not a correctness problem.
        enqueue(prediction)

        return prediction


_pipeline = None


def analyze(text: str) -> dict:
    """Module-level convenience wrapper around a lazy singleton
    InferencePipeline, so repeated calls don't reload the 5 models,
    the TF-IDF vectorizer, and 7 lexicon files every time."""
    global _pipeline
    if _pipeline is None:
        _pipeline = InferencePipeline()
    return _pipeline.analyze(text)


if __name__ == "__main__":
    samples = [
        "Nee romba kevalama pesura da, vaai moodi po",
        "Semma nice video bro, romba helpful irundhuchu",
        "Naan unna paatha kollividuven, careful ah irundhuko",
        "Nee romba fat ah irukka, weight loss pannu da",
        "Naan Muslim, but ella matha matters ah ena respect pandren",
        "Unga number ah leak panniduven, idha pathi yarukkum sollatheenga",
    ]

    for text in samples:
        result = analyze(text)
        print("=" * 70)
        print(text)
        print(f"verdict: {result['verdict']}  (is_toxic: {result['is_toxic']}, "
              f"lexicon score: {result['toxic_confidence']})")
        if result["verdict"] == "review_needed":
            print("  -> added to human review queue (data/review_queue.jsonl)")

        if result["categories"]:
            for cat, cat_result in result["categories"].items():
                if cat_result["predicted"]:
                    cat_explanation = result["explanation"]["categories"].get(cat, {})
                    words = ", ".join(
                        w["word"] for w in cat_explanation.get("top_contributing_words", [])
                    )
                    print(f"  [{cat}] prob={cat_result['probability']}  top words: {words}")
                    if cat_explanation.get("caveat"):
                        print(f"     caveat: {cat_explanation['caveat']}")

            for h in result["explanation"]["lexicon"]["highlights"]:
                print(f"  matched '{h['matched_text']}' -> {h['category']} "
                      f"(severity {h['severity']})")

        for ident in result["explanation"]["lexicon"]["identity_mentions"]:
            print(f"  identity mention (not toxic by itself): {ident['term']} "
                  f"({ident['identity_type']})")
        print()

    from core.review_queue import queue_stats
    print("Review queue stats:", queue_stats())
