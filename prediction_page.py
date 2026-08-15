"""
Module 16 (part 1): Prediction page.

Takes a comment, runs it through InferencePipeline.analyze(), and
shows the verdict: TOXIC/CLEAN, the Task 1 lexicon score as a gauge
(this is the only score shown as a measured "level" since it's the
only one backed by a fully transparent rule engine, not a model
confidence), and a card per Task 2 category that fired, with its
probability and an honest caution flag for the two low-data
categories (body_shaming, harassment).

render(pipeline) is the only thing app.py calls. Kept as a plain
function taking the pipeline as an argument (not importing it itself)
so this page has no hidden dependency on how app.py constructed or
cached that pipeline.
"""

import streamlit as st
import plotly.graph_objects as go

from core.styles import (
    CATEGORY_COLORS, CATEGORY_LABELS, RELIABILITY_COLORS,
    reliability_tier, reliability_caveat_text,
)

EXAMPLES = [
    ("✅", "Semma nice video bro, romba helpful irundhuchu"),
    ("🚨", "Naan unna paatha kollividuven, careful ah irundhuko"),
    ("🔎", "Unga number ah leak panniduven, idha pathi yarukkum sollatheenga"),
    ("😡", "Nee romba kevalama pesura da, vaai moodi po"),
    ("✅", "Naan Muslim, but ella matha matters ah ena respect pandren"),
]


def _gauge(value: float, label: str, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        title={"text": label, "font": {"color": "#888", "size": 12, "family": "Orbitron"}},
        number={"suffix": "%", "font": {"color": color, "size": 26, "family": "Orbitron"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#333", "tickfont": {"color": "#555"}},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "#0d0d0d",
            "bordercolor": "#1a1a1a",
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=180,
        margin=dict(l=20, r=20, t=40, b=10),
    )
    return fig


def _record_history(text: str, result: dict) -> None:
    st.session_state.total += 1
    if result["is_toxic"]:
        st.session_state.toxic_count += 1

    fired = [c for c, r in result["categories"].items() if r["predicted"]]

    # Three-way label, not just toxic/clean - showing a review_needed
    # result as "Clean" in the history list would actively mislead
    # someone scanning past results (it wasn't cleared, it's sitting in
    # the review queue); showing it as "Toxic" would overstate
    # confidence the system doesn't have for that comment.
    result_label = {
        "toxic": "🚨 Toxic",
        "clean": "✅ Clean",
        "review_needed": "🔎 Review Needed",
    }.get(result["verdict"], "✅ Clean")

    st.session_state.history.append({
        "#": st.session_state.total,
        "Comment": text[:45] + ("..." if len(text) > 45 else ""),
        "Result": result_label,
        "Categories": ", ".join(fired) if fired else "—",
    })


def render(pipeline) -> None:
    st.markdown('<div class="section-title">🔍 Analyze a Comment</div>', unsafe_allow_html=True)
    st.caption("Academic prototype — not an autonomous production moderation system.")
    left, right = st.columns([3, 2])

    with left:
        text = st.text_area(
            "", height=150,
            placeholder="Type a Tanglish comment...",
            label_visibility="collapsed",
        )
        go_clicked = st.button("⚡ ANALYZE")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">💡 Try Examples</div>', unsafe_allow_html=True)
        for icon, example in EXAMPLES:
            st.markdown(f'<div class="example-card">{icon} "{example}"</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-title">📊 Result</div>', unsafe_allow_html=True)

        if go_clicked:
            cleaned = text.strip()
            if not cleaned:
                st.warning("⚠️ Type a comment first.")
            else:
                result = pipeline.analyze(cleaned)
                _record_history(cleaned, result)
                st.session_state.last_result = result

        result = st.session_state.get("last_result")
        if not result:
            st.markdown(
                '<div style="text-align:center; padding:60px 20px; opacity:0.4;">'
                '🛡️<br><span style="letter-spacing:3px; font-size:0.8rem;">AWAITING INPUT</span></div>',
                unsafe_allow_html=True,
            )
            return

        verdict = result["verdict"]

        if verdict == "toxic":
            st.markdown("""
            <div class="toxic-box">
                <div style="font-size:2.4rem;">🚨</div>
                <div style="font-family:'Orbitron',monospace; font-size:1.5rem;
                     color:#e26d6c; font-weight:900;">TOXIC</div>
                <div style="color:#c98f8e; margin-top:5px;">Lexicon evidence found</div>
            </div>
            """, unsafe_allow_html=True)
        elif verdict == "review_needed":
            # Amber, a genuine third state - not a softened "toxic" and
            # not a qualified "clean". Per spec item 9's wording rule:
            # copy here must not sound more certain than the system
            # actually is ("uncertain - human judgement recommended,"
            # not "borderline detection," which would read as a feature
            # working correctly rather than the system declining to
            # decide).
            st.markdown("""
            <div class="review-box">
                <div style="font-size:2.4rem;">🔎</div>
                <div style="font-family:'Orbitron',monospace; font-size:1.5rem;
                     color:#e2b34a; font-weight:900;">REVIEW NEEDED</div>
                <div style="color:#cfae7a; margin-top:5px;">
                    Lexicon score is in the uncertain zone — human judgement recommended
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.info("📋 This comment has been added to the human review queue.")
        else:
            st.markdown("""
            <div class="clean-box">
                <div style="font-size:2.4rem;">✅</div>
                <div style="font-family:'Orbitron',monospace; font-size:1.5rem;
                     color:#5dcaa5; font-weight:900;">CLEAN</div>
                <div style="color:#8fcfb8; margin-top:5px;">No lexicon evidence of toxicity</div>
            </div>
            """, unsafe_allow_html=True)

        # Gauge + category evidence cards shown for BOTH toxic and
        # review_needed - a review_needed comment usually has real
        # lexicon evidence behind it too (that's exactly why it isn't
        # "clean"), and a reviewer deciding the case needs to see the
        # same evidence a "toxic" verdict would show. Only "clean"
        # skips this section.
        if verdict in ("toxic", "review_needed"):
            gauge_color = "#e24b4a" if verdict == "toxic" else "#e2b34a"
            st.plotly_chart(
                _gauge(min(result["toxic_confidence"], 1.0), "LEXICON SCORE", gauge_color),
                use_container_width=True,
            )

            fired = {c: r for c, r in result["categories"].items() if r["predicted"]}
            if fired:
                st.markdown('<div class="section-title">⚠️ Categories</div>', unsafe_allow_html=True)
                for cat, cat_result in fired.items():
                    # Border color reflects how much to TRUST this category's
                    # prediction (reliability_tier), not which category it is -
                    # the category name/identity is still shown via CATEGORY_LABELS,
                    # but a low-data category like body_shaming should visually
                    # warn before the user even reads the caution text below.
                    #
                    # test_set_positives now comes from the real per-category
                    # result (predictor.py passes it through from metrics.json)
                    # instead of always being None - previously this meant
                    # hate_speech (reliable=True, only 3 test positives) could
                    # never reach the "borderline" tier here, even though
                    # explainability_page.py correctly tagged it borderline -
                    # the two pages disagreed about the same category.
                    tier = reliability_tier(
                        cat_result["reliable"], cat_result.get("test_set_positives")
                    )
                    color = RELIABILITY_COLORS[tier]
                    label = CATEGORY_LABELS.get(cat, cat)
                    # Same shared helper explainability_page.py and
                    # export_reports.py use, so the wording can't drift
                    # into sounding more or less certain on one page than
                    # another for the same category.
                    caveat_text = reliability_caveat_text(
                        cat_result["reliable"],
                        cat_result.get("n_positive_total"),
                        cat_result.get("test_set_positives"),
                    )
                    caution = (
                        f'<div style="color:{color}; font-size:0.75rem; margin-top:4px;">'
                        f'⚠ {caveat_text}</div>'
                        if caveat_text else ""
                    )
                    st.markdown(f"""
                    <div class="category-card" style="border-left-color:{color};">
                        <strong style="color:#e0e0e0;">{label}</strong>
                        <span style="color:#888; float:right;">{cat_result['probability']*100:.1f}%</span>
                        {caution}
                    </div>
                    """, unsafe_allow_html=True)
            elif verdict == "toxic":
                st.info(
                    "Lexicon flagged this toxic, but none of the 5 category models "
                    "fired above their threshold — check the Explainability tab."
                )

            st.caption("Open the **Explainability** tab to see exactly which words triggered this.")
