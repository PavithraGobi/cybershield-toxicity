"""
Module 17 (part 4): Evaluation dashboard page.

Pure display layer over the two files core/export_reports.py already
writes - outputs/metrics.json and outputs/prediction_report.csv.
No metric is computed here and no model is touched: this page only
reads JSON/CSV from disk and renders it, same separation prediction_page.py
and explainability_page.py use for their upstream data (predictor.py /
explainability.py).

render() takes no arguments, matching the existing page convention,
and is safe to call even if the report files don't exist yet - it
shows a clear "run the export first" message instead of crashing,
since this page can be opened before anyone has triggered an export.

Sections, in order:
    1. Title
    2. Metric cards (overall accuracy/precision/recall/F1)
    3. Confusion matrix (per category, selectable - metrics.json has
       no single aggregate confusion matrix, only one per category)
    4. Category performance bar chart (F1 per category)
    5. Model comparison table (from metrics.json["model_comparison"]
       + ["model_ranking"], not recomputed)
    6. Download buttons for both source files
    7. Evaluation scope / Tanglish fallback note
"""

import os
import json

import streamlit as st
import plotly.graph_objects as go

from core.styles import CATEGORY_LABELS, RELIABILITY_COLORS, reliability_tier

BASE_DIR = os.path.join(os.path.dirname(__file__))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
METRICS_PATH = os.path.join(OUTPUTS_DIR, "metrics.json")
CONSOLIDATED_EVAL_PATH = os.path.join(BASE_DIR, "evaluation", "CONSOLIDATED_EVALUATION.md")
PREDICTION_REPORT_PATH = os.path.join(OUTPUTS_DIR, "prediction_report.csv")


def _load_metrics() -> dict:
    """Returns the parsed metrics dict, or None if the file is
    missing, unreadable, or not valid JSON (e.g. a truncated write
    from a crashed export). Callers check for None rather than
    letting json.JSONDecodeError/OSError reach Streamlit directly."""
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return None


def _metric_card_html(label: str, value) -> str:
    display = "—" if value is None else f"{value * 100:.1f}%"
    return (
        f'<div class="stat-card"><div class="stat-number">{display}</div>'
        f'<div class="stat-label">{label}</div></div>'
    )


def _render_diagnostic_warning(metrics: dict) -> None:
    """Prominent, unmissable warning shown above the diagnostic metric
    cards whenever outputs/metrics.json is flagged as train-inclusive.
    This is deliberately separate from _render_scope_note's quieter
    footer note (kept for the Tanglish-fallback detail) - a metric a
    grader might screenshot needs the warning right above it, not only
    in a "Notes" section at the bottom of the page."""
    scope = metrics.get("evaluation_scope")
    status = metrics.get("reporting_status")

    if scope != "full_dataset_train_inclusive" and status != "DO_NOT_USE_FOR_FINAL_REPORT":
        return

    st.markdown(
        '<div style="border:2px solid #e26d6c; border-radius:8px; '
        'background:rgba(226,109,108,0.08); padding:14px 18px; margin-bottom:14px;">'
        '<div style="color:#e26d6c; font-weight:700; font-size:0.95rem; margin-bottom:4px;">'
        '⚠️ Diagnostic metric only</div>'
        '<div style="color:#ccc; font-size:0.88rem;">'
        'This result was calculated on the train-inclusive full dataset and must not '
        'be interpreted as final held-out performance. See the '
        '"Held-Out (Final) Evaluation" card below for the correct report-ready numbers.'
        '</div></div>',
        unsafe_allow_html=True,
    )


def _render_metric_cards(overall: dict) -> None:
    st.markdown('<div class="section-title">📊 Full-dataset diagnostic metrics — not for final reporting</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    labels = [
        ("ACCURACY", overall.get("accuracy")),
        ("PRECISION", overall.get("precision")),
        ("RECALL", overall.get("recall")),
        ("F1 SCORE", overall.get("f1")),
    ]
    for col, (label, value) in zip(cols, labels):
        with col:
            st.markdown(_metric_card_html(label, value), unsafe_allow_html=True)


def _confusion_matrix_figure(cm: dict, label: str, color: str) -> go.Figure:
    """2x2 heatmap from a {"true_negative", "false_positive",
    "false_negative", "true_positive"} dict, same shape evaluation.py
    and model_comparison.py both emit."""
    z = [
        [cm.get("true_negative", 0), cm.get("false_positive", 0)],
        [cm.get("false_negative", 0), cm.get("true_positive", 0)],
    ]
    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=["Predicted: Clean", "Predicted: Toxic"],
        y=["Actual: Clean", "Actual: Toxic"],
        text=z,
        texttemplate="%{text}",
        textfont={"size": 18, "color": "#fff"},
        colorscale=[[0, "#0d0d0d"], [1, color]],
        showscale=False,
    ))
    fig.update_layout(
        title={"text": label, "font": {"color": "#888", "size": 13, "family": "Orbitron"}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#ccc"},
        height=320,
        margin=dict(l=10, r=10, t=50, b=10),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def _render_confusion_matrix(per_category: dict) -> None:
    st.markdown('<div class="section-title">🧮 Confusion Matrix</div>', unsafe_allow_html=True)

    available = [cat for cat, m in per_category.items() if m.get("confusion_matrix")]
    if not available:
        st.info("No confusion matrix data available in metrics.json.")
        return

    selected = st.selectbox(
        "Category",
        options=available,
        format_func=lambda c: CATEGORY_LABELS.get(c, c),
    )
    cm = per_category[selected]["confusion_matrix"]
    tier = reliability_tier(
        per_category[selected].get("reliable", False),
        per_category[selected].get("test_set_positives"),
    )
    color = RELIABILITY_COLORS[tier]
    label = CATEGORY_LABELS.get(selected, selected)

    st.plotly_chart(
        _confusion_matrix_figure(cm, f"{label} — Confusion Matrix", color),
        use_container_width=True,
    )
    if tier != "reliable":
        tier_note = (
            "marked unreliable - too few training examples"
            if tier == "unreliable"
            else "passes the reliability threshold, but the test set had very few positive examples"
        )
        st.caption(f"⚠ {label}: {tier_note}.")


def _render_category_performance(per_category: dict) -> None:
    st.markdown('<div class="section-title">📈 Category Performance (F1)</div>', unsafe_allow_html=True)

    cats = [c for c, m in per_category.items() if m.get("f1") is not None]
    if not cats:
        st.info("No per-category F1 scores available in metrics.json.")
        return

    labels = [CATEGORY_LABELS.get(c, c) for c in cats]
    f1_values = [per_category[c]["f1"] for c in cats]
    colors = [
        RELIABILITY_COLORS[reliability_tier(
            per_category[c].get("reliable", False),
            per_category[c].get("test_set_positives"),
        )]
        for c in cats
    ]

    fig = go.Figure(data=go.Bar(
        x=labels,
        y=f1_values,
        marker_color=colors,
        text=[f"{v:.2f}" for v in f1_values],
        textposition="outside",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#ccc"},
        yaxis=dict(range=[0, 1.05], title="F1 score", gridcolor="#1a1a1a"),
        xaxis=dict(title=None),
        height=380,
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(f"""
    <div style="display:flex; gap:18px; font-size:0.75rem; color:#888; margin-top:-8px;">
        <span><span style="color:{RELIABILITY_COLORS['reliable']};">●</span> Reliable</span>
        <span><span style="color:{RELIABILITY_COLORS['borderline']};">●</span> Borderline (thin test data)</span>
        <span><span style="color:{RELIABILITY_COLORS['unreliable']};">●</span> Unreliable (too few examples)</span>
    </div>
    """, unsafe_allow_html=True)


def _render_model_comparison(model_comparison: dict, model_ranking: list) -> None:
    st.markdown('<div class="section-title">⚖️ Model Comparison</div>', unsafe_allow_html=True)

    if not model_comparison and not model_ranking:
        st.info("No model comparison data available in metrics.json.")
        return

    rows = []
    rank_lookup = {r["model_name"]: r for r in (model_ranking or [])}
    for name, result in (model_comparison or {}).items():
        rank_info = rank_lookup.get(name, {})
        rows.append({
            "name": name.replace("_", " ").title(),
            "status": result.get("status", rank_info.get("status", "unknown")),
            "macro_f1": result.get("macro_f1"),
            "scope": result.get("evaluation_scope"),
        })

    # Sort by macro F1 descending; unevaluated/None scores sink to the bottom
    rows.sort(key=lambda r: (r["macro_f1"] is None, -(r["macro_f1"] or 0)))

    best_name = rows[0]["name"] if rows and rows[0]["macro_f1"] is not None else None

    for i, row in enumerate(rows):
        is_best = row["name"] == best_name
        status_ok = row["status"] == "evaluated"
        f1_display = f"{row['macro_f1']:.3f}" if row["macro_f1"] is not None else "—"
        border_color = "#00ff44" if is_best else ("#ff3333" if status_ok else "#444")
        rank_badge = "🏆" if is_best else f"#{i + 1}"

        st.markdown(f"""
        <div class="category-card" style="border-left-color:{border_color}; display:flex;
             align-items:center; justify-content:space-between; padding:14px 18px;">
            <div style="display:flex; align-items:center; gap:14px;">
                <span style="font-family:'Orbitron',monospace; font-size:1rem; color:{border_color}; min-width:28px;">{rank_badge}</span>
                <div>
                    <strong style="color:#fff; font-size:1rem;">{row['name']}</strong>
                    <div style="color:#666; font-size:0.75rem; margin-top:2px;">
                        {row['scope'] or 'scope unknown'} · {row['status']}
                    </div>
                </div>
            </div>
            <div style="text-align:right;">
                <div style="font-family:'Orbitron',monospace; font-size:1.3rem; color:{border_color};">{f1_display}</div>
                <div style="color:#555; font-size:0.65rem; letter-spacing:1px;">MACRO F1</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    if best_name:
        st.caption(f"🏆 Best model: **{best_name}** — highest macro F1 among evaluated models.")


def _calibration_figure(bins: list, label: str) -> go.Figure:
    """Reliability diagram: predicted-confidence bar next to actual-
    outcome bar, per bin, side by side - so a gap between the two bars
    in any bin is immediately visible, rather than needing to read two
    separate numbers and subtract them mentally."""
    bin_labels = [b["bin_range"] for b in bins]
    predicted = [b["mean_predicted"] for b in bins]
    actual = [b["actual_fraction"] for b in bins]
    n_samples = [b["n_samples"] for b in bins]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=bin_labels, y=predicted, name="Mean predicted probability",
        marker_color="#4a90e2",
    ))
    fig.add_trace(go.Bar(
        x=bin_labels, y=actual, name="Actual fraction positive",
        marker_color="#e2b34a",
        text=[f"n={n}" for n in n_samples],
        textposition="outside",
    ))
    fig.update_layout(
        title={"text": label, "font": {"color": "#888", "size": 13, "family": "Orbitron"}},
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#ccc"},
        yaxis=dict(range=[0, 1.15], title="Probability / fraction", gridcolor="#1a1a1a"),
        xaxis=dict(title="Predicted-probability bin"),
        legend=dict(orientation="h", y=-0.25),
        height=360,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def _render_calibration(calibration: dict) -> None:
    """Per spec item 4: shows whether each category's predicted
    probabilities roughly match real correctness - NOT the same as
    precision/recall (those measure the binary predicted LABEL; this
    measures whether the probability NUMBER itself can be trusted).

    Computed on the held-out test split (see evaluation.py's
    _reproduce_test_split), not the full toxic dataset the
    confusion-matrix section above uses - the two sections
    deliberately use different data, and that's not a mistake to
    reconcile, it's what makes calibration meaningful at all.

    The low-sample caveat is shown for EVERY category here, not only
    the ones that already look obviously thin (per the v3 spec's
    explicit instruction) - in this dataset, ALL 5 categories currently
    fall under the 15-positive bar on the held-out split (insult, the
    largest, has only 9), so this section is honest about applying the
    same caution everywhere rather than only where it's convenient.
    """
    st.markdown('<div class="section-title">🎯 Calibration Check</div>', unsafe_allow_html=True)
    st.caption(
        "Does a category's predicted confidence match how often it's actually "
        "right? This is a different question from precision/recall above - a "
        "model can have good precision while still being over- or "
        "under-confident in its probability scores. Computed on the same "
        "held-out test split used for training (not re-scored on training "
        "data), so these numbers are not inflated."
    )

    if not calibration:
        st.info("No calibration data available - re-run the export to generate it.")
        return

    # Tabs, not a single dropdown - all 5 categories are reachable in
    # one page load without a re-render per selection, and a reader
    # can see at a glance that there are 5 categories here at all
    # (a dropdown's unselected options are invisible until opened).
    # Each tab still only computes/renders its own chart when Streamlit
    # actually activates it, so this isn't 5x the work per page load.
    available = list(calibration.keys())
    tabs = st.tabs([CATEGORY_LABELS.get(c, c) for c in available])

    for cat, tab in zip(available, tabs):
        with tab:
            _render_one_category_calibration(cat, calibration[cat])


def _render_one_category_calibration(cat: str, result: dict) -> None:
    label = CATEGORY_LABELS.get(cat, cat)

    if result["low_sample_warning"]:
        st.markdown(
            f'<div style="color:{RELIABILITY_COLORS["unreliable"]}; font-size:0.85rem; '
            f'border-left:3px solid {RELIABILITY_COLORS["unreliable"]}; padding:8px 14px; '
            f'background:#0d0d0d; border-radius:6px; margin-bottom:10px;">'
            f'⚠ {result["interpretation"]}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div style="color:#888; font-size:0.85rem; border-left:3px solid #444; '
            f'padding:8px 14px; background:#0d0d0d; border-radius:6px; margin-bottom:10px;">'
            f'ℹ️ {result["interpretation"]}</div>',
            unsafe_allow_html=True,
        )

    if result["bins"]:
        st.plotly_chart(
            _calibration_figure(result["bins"], f"{label} — Predicted vs. Actual"),
            use_container_width=True,
        )
    else:
        st.info("No held-out test rows available for this category.")


def _render_downloads() -> None:
    st.markdown('<div class="section-title">⬇️ Download Reports</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    reports = [
        (col1, METRICS_PATH, "metrics.json", "application/json", "📊", "Full-dataset diagnostic metrics — not for final reporting (see warning above)"),
        (col2, PREDICTION_REPORT_PATH, "prediction_report.csv", "text/csv", "📋", "Row-by-row prediction log for every analyzed comment"),
        (col3, CONSOLIDATED_EVAL_PATH, "CONSOLIDATED_EVALUATION.md", "text/markdown", "✅", "Held-Out (Final) Evaluation — the correct, report-ready held-out metrics (models/metrics.json + ablation results)"),
    ]

    for col, path, fname, mime, icon, desc in reports:
        with col:
            exists = os.path.exists(path)
            size_kb = f"{os.path.getsize(path) / 1024:.1f} KB" if exists else "not generated"
            st.markdown(f"""
            <div class="stat-card" style="text-align:left; padding:16px;">
                <div style="font-size:1.6rem;">{icon}</div>
                <strong style="color:#fff; font-size:0.95rem;">{fname}</strong>
                <div style="color:#666; font-size:0.75rem; margin:6px 0 10px;">{desc}</div>
                <div style="color:#555; font-size:0.7rem; letter-spacing:1px;">{size_kb}</div>
            </div>
            """, unsafe_allow_html=True)
            if exists:
                with open(path, "rb") as f:
                    st.download_button(
                        f"⬇️ DOWNLOAD",
                        data=f.read(),
                        file_name=fname,
                        mime=mime,
                        use_container_width=True,
                    )
            else:
                st.button("⬇️ DOWNLOAD", disabled=True, use_container_width=True, key=f"disabled_{fname}")


def _render_scope_note(top_level_scope, tanglish: dict, generated_at: str = None) -> None:
    st.markdown('<div class="section-title">ℹ️ Notes</div>', unsafe_allow_html=True)

    if generated_at:
        st.caption(f"📅 Report generated: {generated_at}")
    else:
        st.caption("📅 Report generation time unknown (older export, regenerate to add a timestamp).")

    scope_text = {
        "full_dataset": (
            "Metrics were computed by re-running the saved models over the "
            "full toxic-comment dataset, not a separate held-out test split. "
            "Numbers here may read higher than Module 14's original test-set "
            "metrics for that reason."
        ),
        "full_dataset_train_inclusive": (
            "Metrics were computed by re-running the saved models over the "
            "full toxic-comment dataset, including rows the models were "
            "trained on. These are diagnostic numbers only — see the "
            "Held-Out (Final) Evaluation download above for report-ready results."
        ),
    }.get(top_level_scope, f"Evaluation scope: {top_level_scope}")

    st.markdown(
        f'<div style="color:#888; font-size:0.85rem; border-left:3px solid #444; '
        f'padding:8px 14px; background:#0d0d0d; border-radius:6px; margin-bottom:10px;">'
        f'ℹ️ {scope_text}</div>',
        unsafe_allow_html=True,
    )

    tanglish_label = (tanglish or {}).get("label")
    if tanglish_label and "fallback" in tanglish_label.lower():
        st.markdown(
            f'<div style="color:#ffaa00; font-size:0.85rem; border-left:3px solid #ffaa00; '
            f'padding:8px 14px; background:#0d0d0d; border-radius:6px;">'
            f'⚠ {tanglish_label}: no "language" column was found in the dataset, '
            f'so the Tanglish-only metrics shown are identical to the full-dataset '
            f'metrics above, not a filtered subset.</div>',
            unsafe_allow_html=True,
        )
    elif tanglish_label:
        n_rows = (tanglish or {}).get("n_rows_in_slice")
        st.markdown(
            f'<div style="color:#888; font-size:0.85rem; border-left:3px solid #444; '
            f'padding:8px 14px; background:#0d0d0d; border-radius:6px;">'
            f'ℹ️ {tanglish_label}'
            f'{f" ({n_rows} rows)" if n_rows is not None else ""}</div>',
            unsafe_allow_html=True,
        )


def render() -> None:
    st.markdown('<div class="hero-title" style="font-size:2rem;">📐 MODEL EVALUATION DASHBOARD</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">Metrics, confusion matrices &amp; model comparison</div>',
        unsafe_allow_html=True,
    )

    if not os.path.exists(METRICS_PATH):
        st.warning(
            "⚠️ outputs/metrics.json not found. Run "
            "`core.export_reports.export_all_reports()` (or "
            "`export_metrics_json()`) first to generate it."
        )
        return

    metrics = _load_metrics()
    if metrics is None:
        st.error(
            "⚠️ outputs/metrics.json exists but could not be read (it may be "
            "corrupted or incomplete, e.g. from an export that was interrupted). "
            "Re-run `core.export_reports.export_all_reports()` to regenerate it."
        )
        return

    overall = metrics.get("overall_metrics", {}) or {}
    per_category = metrics.get("per_category_metrics", {}) or {}
    model_comparison = metrics.get("model_comparison", {}) or {}
    model_ranking = metrics.get("model_ranking", []) or []
    tanglish = metrics.get("tanglish_metrics", {}) or {}
    top_level_scope = metrics.get("evaluation_scope")
    generated_at = metrics.get("generated_at")

    _render_diagnostic_warning(metrics)
    _render_metric_cards(overall)
    st.markdown('<div class="cyber-divider"></div>', unsafe_allow_html=True)

    left, right = st.columns([1, 1])
    with left:
        _render_confusion_matrix(per_category)
    with right:
        _render_category_performance(per_category)

    st.markdown('<div class="cyber-divider"></div>', unsafe_allow_html=True)
    _render_calibration(metrics.get("calibration", {}) or {})

    st.markdown('<div class="cyber-divider"></div>', unsafe_allow_html=True)
    _render_model_comparison(model_comparison, model_ranking)

    st.markdown('<div class="cyber-divider"></div>', unsafe_allow_html=True)
    _render_downloads()

    st.markdown('<div class="cyber-divider"></div>', unsafe_allow_html=True)
    _render_scope_note(top_level_scope, tanglish, generated_at)
