"""
Module 16 (part 3): App entry point - CyberShield Tanglish.

Mirrors the separation the v1 refactor settled on: this file only
does page config, CSS injection, the cached pipeline load,
session_state init, the hero header/stats, and tab routing. Each
tab's actual content lives in its own file (prediction_page.py /
explainability_page.py) so either can be called and tested on its
own, same reasoning as core/predict.py being pulled out of app.py
in the v1 project.

First-load screen: shown once per browser session (gated on
st.session_state.loaded), matching the pattern v1's app.py used -
not a generic Streamlit spinner, but a styled progress screen that
fires once on first load, then sets the flag and reruns into the
normal page. get_pipeline() is already cached via
@st.cache_resource, so this is purely a UX flourish for first
impressions - every rerun after the first is effectively free
either way, with or without this screen.

Run with:
    streamlit run app.py
(from inside the cybershield_v2/ folder, so the core/ imports resolve)
"""

import streamlit as st

from core.inference_pipeline import InferencePipeline
from core.styles import CUSTOM_CSS
import prediction_page
import explainability_page
import evaluation_page
import review_page

APP_TITLE = "CyberShield Tanglish"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_pipeline() -> InferencePipeline:
    """Cached so the 5 category models, the shared TF-IDF vectorizer,
    and the 7 lexicon files are only ever read from disk once per
    server process, not once per button click.

    show_spinner=False deliberately - the custom loading screen below
    (gradient title + st.progress + status text) already communicates
    loading state. Leaving Streamlit's own spinner/status box enabled
    on top of that would show a second, differently-styled "running
    get_pipeline()..." indicator that doesn't match the dark theme -
    same problem v1 had with its load_models() box showing through."""
    return InferencePipeline()


def init_session_state() -> None:
    defaults = {
        "history": [], "total": 0, "toxic_count": 0,
        "last_result": None, "loaded": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()

# ── First-load screen ──────────────────────────────────────────
# Gated on st.session_state.loaded so this only ever shows once per
# browser session (first run), not on every button-click rerun -
# get_pipeline() is already @st.cache_resource'd, so reruns after the
# first load are near-instant and don't need this screen again.
if not st.session_state.loaded:
    st.markdown("""
    <div style="display:flex; flex-direction:column; align-items:center;
         justify-content:center; min-height:50vh; text-align:center;">
        <div style="font-family:'Orbitron',monospace; font-size:2.6rem;
             color:#ff2222; text-shadow:0 0 30px #ff000088;
             letter-spacing:6px; margin-bottom:20px;">
            ⚡ CYBERSHIELD TANGLISH ⚡
        </div>
        <div style="color:#333; letter-spacing:4px; font-size:0.85rem;
             margin-bottom:30px;">INITIALIZING AI ENGINE</div>
    </div>
    """, unsafe_allow_html=True)

    progress = st.progress(0)
    status = st.empty()

    status.markdown(
        '<p style="text-align:center;color:#333;letter-spacing:3px;">LOADING LEXICONS...</p>',
        unsafe_allow_html=True,
    )
    progress.progress(30)

    pipeline = get_pipeline()  # first call: actually loads models + lexicons

    progress.progress(75)
    status.markdown(
        '<p style="text-align:center;color:#333;letter-spacing:3px;">CALIBRATING CATEGORY MODELS...</p>',
        unsafe_allow_html=True,
    )
    progress.progress(100)

    st.session_state.loaded = True
    progress.empty()
    status.empty()
    st.rerun()
else:
    pipeline = get_pipeline()  # cached - instant on every later rerun

st.markdown(f'<div class="hero-title">⚡ {APP_TITLE.upper()} ⚡</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Explainable Tanglish Toxic Comment Detection</div>',
    unsafe_allow_html=True,
)

category_metrics = pipeline.predictor.metrics["categories"]
reliable_count = sum(1 for m in category_metrics.values() if m["reliable"])
total_categories = len(category_metrics)

c1, c2, c3, c4 = st.columns(4)
stats = [
    (str(st.session_state.total), "ANALYZED"),
    (str(st.session_state.toxic_count), "TOXIC FOUND"),
    (f"{reliable_count}/{total_categories}", "RELIABLE CATEGORIES"),
    (str(total_categories), "CATEGORIES TRACKED"),
]
for col, (number, label) in zip([c1, c2, c3, c4], stats):
    with col:
        st.markdown(
            f'<div class="stat-card"><div class="stat-number">{number}</div>'
            f'<div class="stat-label">{label}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown('<div class="cyber-divider"></div>', unsafe_allow_html=True)

predict_tab, explain_tab, eval_tab, review_tab = st.tabs(
    ["🔍 PREDICT", "🧠 EXPLAINABILITY", "📐 EVALUATION", "📋 REVIEW QUEUE"]
)
with predict_tab:
    prediction_page.render(pipeline)
with explain_tab:
    explainability_page.render()
with eval_tab:
    evaluation_page.render()
with review_tab:
    review_page.render()

if st.session_state.history:
    with st.expander(f"📜 Session History ({len(st.session_state.history)} analyzed)"):
        for row in reversed(st.session_state.history):  # most recent first
            is_toxic = row["Result"].startswith("🚨")
            border_color = "#ff3333" if is_toxic else "#00ff44"
            cats = row.get("Categories", "—")
            cat_chips = ""
            if cats and cats != "—":
                cat_chips = "".join(
                    f'<span class="tech-badge" style="border-color:{border_color}55; color:{border_color}; margin-right:4px;">{c.strip()}</span>'
                    for c in cats.split(",")
                )
            st.markdown(f"""
            <div class="category-card" style="border-left-color:{border_color};
                 display:flex; align-items:center; justify-content:space-between; gap:12px;">
                <div style="flex:1; min-width:0;">
                    <span style="color:#555; font-family:'Orbitron',monospace; font-size:0.7rem;">#{row['#']}</span>
                    <span style="color:#ddd; margin-left:8px;">{row['Comment']}</span>
                    <div style="margin-top:6px;">{cat_chips}</div>
                </div>
                <div style="color:{border_color}; font-family:'Orbitron',monospace;
                     font-size:0.85rem; white-space:nowrap; padding-left:10px;">{row['Result']}</div>
            </div>
            """, unsafe_allow_html=True)
