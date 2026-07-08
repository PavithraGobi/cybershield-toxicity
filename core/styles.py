"""
Module 16 support file: shared CSS + category color/label lookups.

Not one of the three files Shine listed for Module 16, but kept
separate for the same reason v1's core/styles.py exists: CSS sitting
inline at the top of app.py would mean scrolling past ~150 lines of
styling before reaching any actual app logic, and prediction_page.py
/ explainability_page.py both need the same category colors - one
shared source avoids two drifting copies.

Worth flagging honestly: Task 1 (LexiconEngine) and Task 2 (the 5
category models) were built in different modules and ended up with
different names for the same idea - "insults" vs "insult",
"hate_speech_indicators" vs "hate_speech". Rather than rename either
module right now (risk of breaking Module 13/14/15), CATEGORY_COLORS
and CATEGORY_LABELS below just accept both spellings. Worth unifying
properly in a later cleanup pass, not urgent for the demo.
"""

CATEGORY_COLORS = {
    "insult": "#d98c4a", "insults": "#d98c4a",
    "threat": "#d9534f", "threats": "#d9534f",
    "hate_speech": "#9b6bc9", "hate_speech_indicators": "#9b6bc9",
    "body_shaming": "#d96b9b",
    "harassment": "#d9a23b",
    "supportive_words": "#5dcaa5",
}

CATEGORY_LABELS = {
    "insult": "Insult", "insults": "Insult",
    "threat": "Threat", "threats": "Threat",
    "hate_speech": "Hate Speech", "hate_speech_indicators": "Hate Speech",
    "body_shaming": "Body Shaming",
    "harassment": "Harassment",
    "supportive_words": "Supportive",
}

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@700;900&family=Rajdhani:wght@300;400;500;600&display=swap');

* { font-family: 'Rajdhani', sans-serif; }

.stApp {
    background: #0a0a0a;
    color: #e8e8e8;
}

/* Orbitron is reserved for the hero title only - one signature
   moment, not the everyday UI font. Buttons, tabs, and labels below
   now use Rajdhani at a heavier weight instead, so the page doesn't
   read as "everything is shouting in the same robotic font". */
.hero-title {
    font-family: 'Orbitron', monospace;
    font-size: 3rem;
    font-weight: 900;
    text-align: center;
    color: #f0f0f0;
    letter-spacing: 4px;
    margin-bottom: 5px;
}

.hero-sub {
    text-align: center;
    color: #777;
    font-size: 0.95rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 30px;
}

/* Stat cards are neutral by default - they show counts, not
   verdicts. Color only enters when a specific number IS the
   verdict (e.g. a toxic-count card could still go red if wanted,
   but the container itself stays structural/gray). */
.stat-card {
    background: #141414;
    border: 1px solid #262626;
    border-radius: 10px;
    padding: 18px 12px;
    text-align: center;
    transition: border-color 0.2s;
}

.stat-card:hover {
    border-color: #3a3a3a;
}

.stat-number {
    font-family: 'Rajdhani', sans-serif;
    font-size: 1.8rem;
    font-weight: 600;
    color: #f0f0f0;
}

.stat-label {
    color: #777;
    font-size: 0.7rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 5px;
}

.section-title {
    font-family: 'Rajdhani', sans-serif;
    font-weight: 600;
    font-size: 1rem;
    color: #d0d0d0;
    letter-spacing: 2px;
    text-transform: uppercase;
    padding-bottom: 10px;
    border-bottom: 1px solid #262626;
    margin-bottom: 20px;
}

/* Buttons: neutral outline by default. Only the primary "Analyze"
   action gets a solid fill, via .btn-primary-wrapper below applied
   selectively - not every button on the page needs to look urgent. */
div[data-testid="stButton"] button {
    background: #1a1a1a !important;
    color: #e0e0e0 !important;
    border-radius: 8px !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    letter-spacing: 1px !important;
    border: 1px solid #333 !important;
    width: 100% !important;
    padding: 11px !important;
    transition: all 0.2s !important;
}

div[data-testid="stButton"] button:hover {
    border-color: #555 !important;
    background: #202020 !important;
}

div[data-testid="stTextArea"] textarea {
    background: #111 !important;
    color: #e8e8e8 !important;
    border: 1px solid #262626 !important;
    border-radius: 8px !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-size: 1rem !important;
}

div[data-testid="stTextArea"] textarea:focus {
    border-color: #555 !important;
    box-shadow: none !important;
}

/* Verdict boxes - this is where red/green actually mean something.
   No glow, no pulse animation - the color itself is the signal,
   it doesn't need to flash to get attention. */
.toxic-box {
    background: #1a0d0d;
    border: 1px solid #a32d2d;
    border-radius: 12px;
    padding: 24px;
    text-align: center;
}

.clean-box {
    background: #0d1a10;
    border: 1px solid #3b6d11;
    border-radius: 12px;
    padding: 24px;
    text-align: center;
}

/* Third verdict state - amber, deliberately the same color family as
   RELIABILITY_COLORS["borderline"] below, not a fourth unrelated color.
   Both represent the same underlying idea: "the system isn't confident
   enough to assert this outright, a human should look." */
.review-box {
    background: #1a1408;
    border: 1px solid #a3782d;
    border-radius: 12px;
    padding: 24px;
    text-align: center;
}

/* Category cards default to neutral gray. The left-border color is
   set inline per-instance from CATEGORY_RELIABILITY_COLORS (reliable
   = green, borderline = amber, unreliable = red) rather than every
   category defaulting to red regardless of how trustworthy it is. */
.category-card {
    background: #141414;
    border: 1px solid #262626;
    border-left: 3px solid #555;
    border-radius: 8px;
    padding: 10px 16px;
    margin: 8px 0;
    color: #ccc;
    overflow: hidden;
}

.example-card {
    background: #111;
    border: 1px solid #222;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
    color: #888;
    font-size: 0.9rem;
    transition: all 0.2s;
}

.example-card:hover {
    border-color: #333;
    color: #aaa;
}

.tech-badge {
    display: inline-block;
    background: #161616;
    border: 1px solid #2a2a2a;
    color: #aaa;
    border-radius: 20px;
    padding: 5px 14px;
    font-size: 0.8rem;
    margin: 3px;
    letter-spacing: 0.5px;
}

.cyber-divider {
    border: none;
    height: 1px;
    background: #222;
    margin: 30px 0;
}

div[data-testid="stTabs"] button {
    color: #777 !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    letter-spacing: 1px !important;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #e8e8e8 !important;
    border-bottom: 2px solid #888 !important;
}

/* Tab panel content area - default Streamlit leaves this white/transparent
   in some versions, which shows through as a white block under the dark
   hero/stat-card section above the tabs. */
div[data-testid="stTabs"] div[data-baseweb="tab-panel"] {
    background-color: #0a0a0a !important;
}

div[data-testid="stTabs"] {
    background-color: #0a0a0a !important;
}

/* The "running function name" status widget (e.g. "load_models()")
   shown by default during any script rerun, or by a non-False
   show_spinner value on @st.cache_resource / @st.cache_data. Hiding
   this everywhere - the custom progress bar / hero title already
   communicate loading state, so this internal widget is redundant
   and visually inconsistent (white background, default font) with
   the dark theme. Multiple selectors here since Streamlit has
   renamed/restructured this element's testid/class across versions
   (1.3x vs 1.5x+) - belt-and-suspenders rather than relying on one
   selector matching every installed version. */
div[data-testid="stStatusWidget"],
div[data-testid="stStatusWidget"] *,
div[class*="StatusWidget"],
div[data-testid="stToolbarActions"] + div[data-testid="stStatusWidget"] {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
}

/* Default Streamlit dataframe/table containers - in case any default
   st.dataframe call elsewhere renders with a white background instead
   of inheriting the dark theme. */
div[data-testid="stDataFrame"] {
    background-color: #111 !important;
}

div[data-testid="stDataFrame"] > div {
    background-color: #111 !important;
}
</style>
"""

# Reliability-based color coding for category cards/badges - this is
# the actual signal the UI should foreground, since "how trustworthy
# is this category's prediction" matters more than "which category is
# it" for an explainability-focused project. Pulled from the same
# precision/recall/reliable values already in models/metrics.json -
# not a separate judgment call, just a visual mapping of numbers that
# already exist.
RELIABILITY_COLORS = {
    "reliable": "#5dcaa5",     # calm green - precision/recall both solid
    "borderline": "#ef9f27",   # amber - reliable=True but thin test data
    "unreliable": "#e24b4a",   # red - reliable=False, too few examples
}

# Cutoff for "borderline" - reliable=True per metrics.json's own
# 15-positive training threshold, but the TEST set itself had so few
# positive examples that the precision/recall number is still shaky
# (e.g. hate_speech: reliable=True, but only 3 test positives means
# one flipped prediction swings recall by 33 points). 5 is a judgment
# call, not a value from metrics.json - chosen because hate_speech (3
# test positives) should read as borderline while insult (9) and
# threat (6) should read as fully reliable, given the team's own
# discussion of which numbers felt shaky vs solid.
BORDERLINE_TEST_POSITIVES_CUTOFF = 5


def reliability_tier(reliable: bool, test_set_positives) -> str:
    """Maps a category's metrics.json fields to one of "reliable",
    "borderline", or "unreliable" - the single source of truth for
    this judgment, used by both evaluation_page.py (confusion matrix
    color) and explainability_page.py (category card border color),
    so the two pages can never silently disagree on what counts as
    trustworthy for the same category."""
    if not reliable:
        return "unreliable"
    if test_set_positives is not None and test_set_positives < BORDERLINE_TEST_POSITIVES_CUTOFF:
        return "borderline"
    return "reliable"


def reliability_caveat_text(reliable: bool, n_positive_total, test_set_positives) -> str | None:
    """Single source of truth for the WORDING of the weak-class
    warning, not just its color. reliability_tier() above answers
    "how trustworthy is this" as a tier; this function answers "what
    sentence should a human read about it" - kept separate so a UI
    that only shows a colored border (no caveat sentence) can't pass
    as having warned the user, the way explainability_page.py's
    "unreliable" cases and prediction_page.py's hardcoded caution text
    did before this existed (each spelled the warning differently,
    and neither one covered the "borderline" tier at all - a category
    like hate_speech, reliable=True but only 3 test positives, showed
    an amber BORDERLINE tag with no sentence explaining what that meant).

    Returns None only for the fully "reliable" tier - every other tier
    always returns a caveat string, never just a color/tag with no
    accompanying explanation.
    """
    tier = reliability_tier(reliable, test_set_positives)

    if tier == "reliable":
        return None

    if tier == "unreliable":
        return (
            f"Only {n_positive_total} positive training examples for this "
            f"category - this prediction is not yet statistically reliable, "
            f"treat it as a hint for human review, not a verdict."
        )

    # tier == "borderline"
    return (
        f"This category passed the {n_positive_total}-example training "
        f"threshold, but only {test_set_positives} positive examples were "
        f"in the test set - the precision/recall numbers for it are still "
        f"thin enough that one or two different predictions would swing "
        f"them noticeably. Treat this prediction with some caution, not "
        f"full confidence."
    )
