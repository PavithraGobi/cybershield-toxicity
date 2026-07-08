"""
Module 16 (part 4): Review Queue page.

Pure display + action layer over core/review_queue.py's JSONL file -
no prediction logic lives here, same separation prediction_page.py
keeps from predictor.py. This page only reads/writes the queue file
through review_queue.py's functions (load_queue, mark_reviewed,
queue_stats), never touching data/review_queue.jsonl directly.

render() takes no arguments, matching evaluation_page.py's and
explainability_page.py's convention - app.py just calls
review_page.render(). Safe to call even with an empty/missing queue
file (load_queue() already returns [] in that case, not an error).

Each pending row shows the comment text, the lexicon score, and which
categories fired (same evidence the prediction page already showed
when this was first analyzed) plus two buttons - Confirm Toxic /
Confirm Clean - that call core.review_queue.mark_reviewed() and then
st.rerun() so the row disappears from the pending list immediately.
"""

import streamlit as st

from core.review_queue import load_queue, mark_reviewed, queue_stats
from core.styles import CATEGORY_LABELS, RELIABILITY_COLORS, reliability_tier


def _render_pending_row(entry: dict) -> None:
    score = entry.get("toxic_confidence", 0.0)
    categories = entry.get("categories", {}) or {}
    fired = {c: r for c, r in categories.items() if r.get("predicted")}

    with st.container():
        st.markdown(f"""
        <div class="category-card" style="border-left-color:#e2b34a;">
            <div style="color:#e0e0e0; margin-bottom:6px;">{entry.get('text', '')}</div>
            <div style="color:#888; font-size:0.78rem;">
                Lexicon score: <strong style="color:#e2b34a;">{score:.3f}</strong>
                &nbsp;·&nbsp; Queued: {entry.get('queued_at', '—')[:19].replace('T', ' ')}
            </div>
        </div>
        """, unsafe_allow_html=True)

        if fired:
            chips = []
            for cat, cat_result in fired.items():
                tier = reliability_tier(
                    cat_result.get("reliable", False), cat_result.get("test_set_positives")
                )
                color = RELIABILITY_COLORS[tier]
                label = CATEGORY_LABELS.get(cat, cat)
                prob = cat_result.get("probability", 0.0)
                chips.append(
                    f'<span class="tech-badge" style="border-color:{color}55; '
                    f'color:{color}; margin-right:6px;">{label} {prob*100:.0f}%</span>'
                )
            st.markdown(
                f'<div style="margin:6px 0 10px 4px;">{"".join(chips)}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("No category model fired above its threshold for this comment.")

        col1, col2, col3 = st.columns([1, 1, 3])
        with col1:
            if st.button("🚨 Confirm Toxic", key=f"toxic_{entry['id']}"):
                mark_reviewed(entry["id"], "toxic")
                st.rerun()
        with col2:
            if st.button("✅ Confirm Clean", key=f"clean_{entry['id']}"):
                mark_reviewed(entry["id"], "clean")
                st.rerun()
        with col3:
            # Both buttons above call mark_reviewed() - there's no
            # generic unlabeled "Mark as Reviewed" action, by design.
            # A reviewer always records which way they're deciding;
            # this caption exists so that's clear from the page itself,
            # not just from reading review_queue.py's source.
            st.caption("Either button records your decision and marks this reviewed.")

        st.markdown('<div class="cyber-divider"></div>', unsafe_allow_html=True)


def render() -> None:
    st.markdown('<div class="section-title">📋 Human Review Queue</div>', unsafe_allow_html=True)

    stats = queue_stats()
    c1, c2, c3 = st.columns(3)
    for col, (number, label) in zip(
        [c1, c2, c3],
        [
            (str(stats["pending"]), "PENDING REVIEW"),
            (str(stats["reviewed"]), "REVIEWED"),
            (str(stats["total"]), "TOTAL QUEUED"),
        ],
    ):
        with col:
            st.markdown(
                f'<div class="stat-card"><div class="stat-number">{number}</div>'
                f'<div class="stat-label">{label}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="cyber-divider"></div>', unsafe_allow_html=True)

    st.caption(
        "Comments land here when the lexicon score falls between the clean and "
        "toxic thresholds (config/thresholds.json), or when a toxic-range score "
        "was backed only by a low-data category (body_shaming/harassment) with "
        "nothing more reliable confirming it. Confirming a label here records "
        "your decision — it does not yet retrain the model."
    )

    pending = load_queue(include_reviewed=False)

    if not pending:
        st.markdown(
            '<div style="text-align:center; padding:60px 20px; opacity:0.4;">'
            '📭<br><span style="letter-spacing:3px; font-size:0.8rem;">QUEUE IS EMPTY</span></div>',
            unsafe_allow_html=True,
        )
        return

    st.markdown(f'<div class="section-title">🔎 {len(pending)} Awaiting Review</div>', unsafe_allow_html=True)
    for entry in reversed(pending):  # most recently queued first
        _render_pending_row(entry)
