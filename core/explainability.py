"""
Module 15 (part 2): Explainability

Two independent explanation layers, because the two stages of the
pipeline reason differently and a single blended "importance score"
would hide that:

  1. Lexicon explanation (explains the Task 1 gate): which exact
     terms/phrases matched, where in the original text, which
     category and severity each carries. This is exact - no
     approximation, since the gate itself is rule-based.

  2. Model explanation (explains each fired Task 2 category): for a
     Logistic Regression model over TF-IDF features, the contribution
     of word w to the positive-class decision is approximately
     tfidf_weight(w) * coefficient(w). Summing/ranking that over the
     words actually present in the comment gives the words that most
     pushed that specific category toward "yes" - a standard linear-
     model explanation, not a separate black-box explainer, which
     keeps it honest about what the model is actually doing.

Both layers report in terms of the original text's characters/words,
so a UI can highlight directly without re-deriving anything.
"""

from core.styles import reliability_caveat_text

PUNCT_TO_STRIP = set(",.!?\"'")


def tokenize_with_offsets(text: str):
    """Same splitting rule as predictor.simple_tokenize (lowercase,
    strip the same punctuation, split on whitespace) but keeps each
    token's (char_start, char_end) span in the ORIGINAL text, so
    lexicon matches - found via the lowercased token list - can be
    mapped back to highlightable spans in what the user actually typed.
    """
    tokens, offsets = [], []
    current_chars = []
    start = None

    for i, ch in enumerate(text):
        if ch.isspace() or ch in PUNCT_TO_STRIP:
            if current_chars:
                tokens.append("".join(current_chars))
                offsets.append((start, i))
                current_chars = []
                start = None
            continue
        if start is None:
            start = i
        current_chars.append(ch)

    if current_chars:
        tokens.append("".join(current_chars))
        offsets.append((start, len(text)))

    return tokens, offsets


def lexicon_explanation(text: str, matches: list) -> dict:
    """Convert raw Match objects (token-index based) into character-
    offset highlight spans plus a separate identity-mention list.

    Identity terms are reported separately and never as a "highlight"
    on their own - mentioning a religion/identity is not evidence of
    toxicity by itself (this mirrors identity_without_attack_flag in
    LexiconEngine, which exists specifically to avoid treating
    identity mentions as inherently toxic).
    """
    tokens, offsets = tokenize_with_offsets(text)
    highlights = []
    identity_mentions = []

    for m in matches:
        if m.category == "identity_terms":
            identity_mentions.append({
                "term": m.term,
                "identity_type": m.extra.get("identity_type"),
            })
            continue

        valid_positions = [p for p in m.positions if p < len(offsets)]
        if not valid_positions:
            continue

        char_start = min(offsets[p][0] for p in valid_positions)
        char_end = max(offsets[p][1] for p in valid_positions)

        highlights.append({
            "matched_text": text[char_start:char_end],
            "char_start": char_start,
            "char_end": char_end,
            "category": m.category,
            "term": m.term,
            "severity": m.severity,
            "detail": m.extra,
        })

    highlights.sort(key=lambda h: h["char_start"])

    return {
        "highlights": highlights,
        "identity_mentions": identity_mentions,
    }


def category_model_explanation(text: str, tfidf, model, top_k: int = 5) -> list:
    """Top_k words actually present in `text` that contributed most
    toward this category's positive prediction, ranked by
    tfidf_weight * logistic_regression_coefficient (descending).

    Only positive contributions are returned - words pushing AWAY
    from this category aren't "why it fired" and would be confusing
    to show alongside the reasons it did.
    """
    vec = tfidf.transform([text])
    feature_names = tfidf.get_feature_names_out()
    coefs = model.coef_[0]

    contributions = []
    for idx in vec.indices:
        tfidf_weight = vec[0, idx]
        contribution = float(tfidf_weight * coefs[idx])
        if contribution > 0:
            contributions.append({
                "word": feature_names[idx],
                "contribution": round(contribution, 4),
            })

    contributions.sort(key=lambda c: c["contribution"], reverse=True)
    return contributions[:top_k]


def build_full_explanation(text: str, matches: list, fired_categories: dict,
                            tfidf, models: dict, metrics: dict) -> dict:
    """Assemble both layers into the explanation block that
    inference_pipeline.py attaches to its final response.

    `fired_categories` is the {category: {"predicted": 0/1, ...}}
    dict from Predictor.predict()'s "categories" key.
    """
    explanation = {
        "lexicon": lexicon_explanation(text, matches),
        "categories": {},
    }

    for cat, cat_result in fired_categories.items():
        if cat_result["predicted"] != 1:
            continue

        reliable = metrics["categories"][cat]["reliable"]
        n_positive = metrics["categories"][cat]["n_positive_total"]
        test_set_positives = metrics["categories"][cat].get("test_set_positives")

        explanation["categories"][cat] = {
            "top_contributing_words": category_model_explanation(
                text, tfidf, models[cat]
            ),
            # reliable/test_set_positives passed through as their own
            # fields (not just folded into the caveat string) so
            # explainability_page.py can compute a reliability_tier()
            # color without importing metrics.json itself - it still
            # only ever touches this plain dict, same separation the
            # module docstring commits to.
            "reliable": reliable,
            "test_set_positives": test_set_positives,
            # Previously: `None if reliable else <caveat>` - this only
            # ever caught the "unreliable" tier (body_shaming,
            # harassment). A category like hate_speech (reliable=True,
            # but only 3 test positives) silently got caveat=None here,
            # so explainability_page.py rendered an amber BORDERLINE tag
            # with no sentence explaining what that meant. Delegating to
            # core.styles.reliability_caveat_text() closes that gap and
            # keeps the wording identical to every other surface that
            # shows this category (prediction_page.py, exported CSVs).
            "caveat": reliability_caveat_text(reliable, n_positive, test_set_positives),
        }

    return explanation
