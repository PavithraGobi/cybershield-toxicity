"""
Module 16 (part 2): Explainability page.

Reads st.session_state.last_result (set by prediction_page.py after
an analyze click) and renders the explanation block that
inference_pipeline.py already attached to it. render() takes no
arguments and never imports the pipeline itself - it only ever needs
a plain result dict, so it can be exercised in a quick test with a
hand-built fixture dict, without Streamlit or the models loaded.

Shows three things:
    1. The original text with lexicon matches highlighted inline.
    2. Every matched term as a small card (term, category, severity) -
       including ones skipped from the inline highlight because they
       overlapped another match, so nothing found is ever hidden.
    3. For each Task 2 category that fired, the TF-IDF words that
       most pushed that specific model toward "yes", plus the honest
       low-data caveat for body_shaming / harassment when it applies.
    4. (Module 18, on-demand) An optional AI-generated natural-language
       explanation per fired category, grounded in README.md +
       PERFORMANCE_GUIDELINES.md via core.rag_engine.explain_category().
       Generated only on button click (never automatically), and cached
       in st.session_state once generated so it survives reruns instead
       of vanishing the moment the user interacts with anything else on
       the page - same persistence pattern app.py already uses for
       st.session_state.last_result.
"""

import html

import streamlit as st

from core.styles import CATEGORY_COLORS, CATEGORY_LABELS, RELIABILITY_COLORS, reliability_tier
from core.rag_engine import explain_category


def _render_highlighted_text(text: str, highlights: list) -> tuple[str, list]:
    """Build safe inline-highlighted HTML. Highlights are applied in
    char_start order; any highlight that overlaps one already placed
    is skipped here (kept in `skipped` so it still gets shown in the
    matched-terms list below, just not as an inline <mark>)."""
    spans = sorted(highlights, key=lambda h: h["char_start"])
    pieces = []
    last_end = 0
    skipped = []

    for h in spans:
        if h["char_start"] < last_end:
            skipped.append(h)
            continue
        pieces.append(html.escape(text[last_end:h["char_start"]]))
        color = CATEGORY_COLORS.get(h["category"], "#888")
        matched = html.escape(text[h["char_start"]:h["char_end"]])
        pieces.append(
            f'<mark style="background:{color}33; border-bottom:2px solid {color}; '
            f'border-radius:3px; padding:0 2px; color:#fff;">{matched}</mark>'
        )
        last_end = h["char_end"]

    pieces.append(html.escape(text[last_end:]))
    return "".join(pieces), skipped


def render() -> None:
    st.markdown('<div class="section-title">🧠 Why This Prediction?</div>', unsafe_allow_html=True)

    result = st.session_state.get("last_result")
    if not result:
        st.info("Analyze a comment on the **Predict** tab first.")
        return

    text = result["text"]
    explanation = result["explanation"]
    highlights = explanation["lexicon"]["highlights"]
    identity_mentions = explanation["lexicon"]["identity_mentions"]

    st.markdown(
        '<div class="section-title" style="font-size:0.8rem;">MATCHED TEXT</div>',
        unsafe_allow_html=True,
    )

    if highlights:
        rendered_html, skipped = _render_highlighted_text(text, highlights)
    else:
        rendered_html, skipped = html.escape(text), []

    st.markdown(
        f'<div style="background:#0a0a0a; border:1px solid #1a1a1a; border-radius:10px; '
        f'padding:16px; font-size:1.05rem; line-height:1.8;">{rendered_html}</div>',
        unsafe_allow_html=True,
    )

    if highlights:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div class="section-title" style="font-size:0.8rem;">ALL MATCHED TERMS</div>',
            unsafe_allow_html=True,
        )
        for h in sorted(highlights, key=lambda x: -x["severity"]):
            color = CATEGORY_COLORS.get(h["category"], "#888")
            label = CATEGORY_LABELS.get(h["category"], h["category"])
            overlap_note = (
                ' <span style="color:#555;">(overlaps another match, not highlighted above)</span>'
                if h in skipped else ""
            )
            st.markdown(
                f'<div class="category-card" style="border-left-color:{color};">'
                f'<strong style="color:{color};">"{html.escape(h["matched_text"])}"</strong>'
                f'<span style="color:#888; float:right;">{label} · severity {h["severity"]}</span>'
                f'{overlap_note}'
                f'</div>',
                unsafe_allow_html=True,
            )

    if identity_mentions:
        st.markdown("<br>", unsafe_allow_html=True)
        terms = ", ".join(f"{m['term']} ({m['identity_type']})" for m in identity_mentions)
        st.markdown(
            f'<div style="color:#888; font-size:0.85rem; border-left:3px solid #444; '
            f'padding:8px 14px; background:#0d0d0d; border-radius:6px;">'
            f'ℹ️ Identity mentioned: {terms} — not treated as toxic by itself, only '
            f'counted if paired with hostile language nearby.</div>',
            unsafe_allow_html=True,
        )

    category_explanations = explanation.get("categories", {})
    if category_explanations:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">📌 Category Model Reasoning</div>', unsafe_allow_html=True)

        for cat, cat_info in category_explanations.items():
            tier = reliability_tier(
                cat_info.get("reliable", False),
                cat_info.get("test_set_positives"),
            )
            color = RELIABILITY_COLORS[tier]
            label = CATEGORY_LABELS.get(cat, cat)
            words = cat_info.get("top_contributing_words", [])

            tier_tag = "" if tier == "reliable" else f' <span style="font-size:0.65rem; color:{color}; letter-spacing:1px;">· {tier.upper()}</span>'
            st.markdown(f'<strong style="color:#e0e0e0;">{label}</strong>{tier_tag}', unsafe_allow_html=True)

            if words:
                chips = " ".join(
                    f'<span class="tech-badge" style="border-color:{color}55; color:{color};">{html.escape(w["word"])}</span>'
                    for w in words
                )
                st.markdown(chips, unsafe_allow_html=True)
            else:
                st.markdown('<span style="color:#555;">no strong TF-IDF words found</span>', unsafe_allow_html=True)

            if cat_info.get("caveat"):
                st.markdown(
                    f'<div style="color:{RELIABILITY_COLORS["unreliable"]}; font-size:0.8rem; margin:6px 0 14px;">⚠ {cat_info["caveat"]}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown('<div style="margin-bottom:14px;"></div>', unsafe_allow_html=True)

            _render_ai_explanation_expander(cat, label, text, color)
    elif result["is_toxic"]:
        st.caption("Lexicon flagged this toxic, but no Task-2 category model fired above its threshold.")


def _render_ai_explanation_expander(category: str, label: str, comment_text: str, tier_color: str) -> None:
    """One expander per fired category (not one combined button for
    every category) - if a comment trips both 'insult' and 'threat',
    each gets its own independently-generated explanation rather than
    one prompt mixing both categories' policy/evidence together, which
    would risk the LLM blending evidence across categories incorrectly.

    Generated text is cached in st.session_state["ai_explanations"],
    keyed by category, so it survives Streamlit reruns instead of
    disappearing the moment the user clicks anything else on the page -
    a button result that isn't stored in session_state would be lost
    on the very next interaction, since Streamlit reruns the whole
    script top-to-bottom on every widget event.

    explain_category() (core/rag_engine.py) is called as a single
    opaque function call here - this page does not know or care how
    the explanation string was built (chunking, retrieval, prompting),
    keeping the same separation of concerns as the rest of the
    pipeline (predictor.py / explainability.py already split that way).

    tier_color is passed in by the caller (already computed via
    reliability_tier() for the section header above) rather than
    recomputed here, so this card's border always visually matches
    the reliability tag shown just above it - one color decision per
    category per render, not two that could drift apart.
    """
    if "ai_explanations" not in st.session_state:
        st.session_state.ai_explanations = {}

    with st.expander(f"🛡️ AI Safety Explanation — {label}"):
        cached = st.session_state.ai_explanations.get(category)

        if cached:
            is_error = cached.startswith("⚠")
            border_color = RELIABILITY_COLORS["borderline"] if is_error else tier_color
            st.markdown(f"""
            <div style="background:#0d0d0d; border:1px solid {border_color}44;
                 border-left:3px solid {border_color}; border-radius:10px;
                 padding:16px 18px; line-height:1.7; color:#ddd;">
                {html.escape(cached)}
            </div>
            """, unsafe_allow_html=True)
            st.markdown(
                f'<div style="color:#555; font-size:0.7rem; letter-spacing:1px; margin-top:8px;">'
                f'⚙ GENERATED LOCALLY VIA OLLAMA · GROUNDED IN README.md + PERFORMANCE_GUIDELINES.md</div>',
                unsafe_allow_html=True,
            )
            if st.button("🔄 Regenerate", key=f"regen_{category}"):
                del st.session_state.ai_explanations[category]
                st.rerun()
        else:
            if st.button("✨ Generate Explanation", key=f"generate_{category}"):
                with st.spinner("Synthesizing policy and performance evidence..."):
                    try:
                        explanation_text = explain_category(category, comment_text)
                    except Exception as exc:
                        explanation_text = (
                            f"⚠ Could not generate an explanation right now "
                            f"({exc}). The technical evidence above is still "
                            f"accurate and does not depend on this feature."
                        )
                st.session_state.ai_explanations[category] = explanation_text
                st.rerun()
