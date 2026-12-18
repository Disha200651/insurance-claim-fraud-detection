"""Model Comparison & Fairness view: PR curves, calibration, confusion, fairness, Rep ID audit."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.theme import PALETTE
from app.components.shap import render_shap_drivers  # noqa: F401  (re-export for convenience)
from src.data_loader import build_rep_audit, load_raw_data
from src.evaluate import (
    compute_calibration,
    compute_fairness_audit,
    compute_fairness_summary,
    compute_pr_curve,
    evaluate_model_at_threshold,
    get_model_scores,
    load_saved_splits,
    load_trained_models,
    select_capacity_threshold,
)
from src.labels import model_label

MODEL_COLORS = [
    "#0D9488", "#D97706", "#DC2626", "#7C3AED", "#0F766E",
    "#B45309", "#BE123C", "#475569", "#0369A1",
]


@st.cache_data(show_spinner="Computing PR curves, calibration, confusion matrices and fairness metrics…")
def compute_evaluation_bundle(capacity_pct: float, stamp: float) -> dict[str, Any]:
    """Compute full test-set evaluation bundle for all models at a review capacity."""
    splits = load_saved_splits()
    models = load_trained_models()
    X_val: pd.DataFrame = splits["X_val"]  # type: ignore[assignment]
    y_val = np.asarray(splits["y_val"]).astype(int)
    X_test: pd.DataFrame = splits["X_test"]  # type: ignore[assignment]
    y_test = np.asarray(splits["y_test"]).astype(int)

    test_rows: list[dict[str, Any]] = []
    thresholds: dict[str, float] = {}
    pr_curves: dict[str, dict[str, Any]] = {}
    calibration: dict[str, dict[str, Any]] = {}
    brier: dict[str, float] = {}
    fairness: dict[str, dict[str, pd.DataFrame]] = {}

    for name, model in models.items():
        val_scores = get_model_scores(model, name, X_val)
        test_scores = get_model_scores(model, name, X_test)
        thresh, _ = select_capacity_threshold(y_val, val_scores, review_capacity_pct=capacity_pct / 100.0)
        thresholds[name] = thresh

        test_rows.append(evaluate_model_at_threshold(name, y_test, test_scores, thresh))
        pr_curves[name] = compute_pr_curve(y_test, test_scores)
        if name != "isolation_forest":
            cal = compute_calibration(y_test, test_scores)
            calibration[name] = cal
            brier[name] = cal["brier_score"]

        audit = compute_fairness_audit(X_test, y_test, test_scores, thresh)
        fairness[name] = {"audit": audit, "summary": compute_fairness_summary(audit)}

    test_df = pd.DataFrame(test_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    prevalence = float(y_test.mean())
    return {
        "test_df": test_df,
        "thresholds": thresholds,
        "pr_curves": pr_curves,
        "calibration": calibration,
        "brier": brier,
        "fairness": fairness,
        "prevalence": prevalence,
        "n_test": int(len(y_test)),
        "n_test_fraud": int(y_test.sum()),
    }


@st.cache_data(show_spinner=False)
def _rep_audit_cached(stamp: float) -> pd.DataFrame:
    return build_rep_audit(load_raw_data())


def _white_layout(fig: go.Figure, height: int = 420, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor=PALETTE["card"],
        plot_bgcolor=PALETTE["card"],
        margin=dict(l=10, r=10, t=44 if title else 16, b=10),
        font=dict(family="Inter, Segoe UI, sans-serif", color="#334155", size=12),
        title=dict(text=title, font=dict(size=14, color="#0F172A")) if title else None,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11)),
        xaxis=dict(gridcolor="#F1F5F9", linecolor="#E2E8F0", zeroline=False),
        yaxis=dict(gridcolor="#F1F5F9", linecolor="#E2E8F0", zeroline=False),
    )
    return fig


def _pr_figure(bundle: dict[str, Any]) -> go.Figure:
    fig = go.Figure()
    for idx, (name, curve) in enumerate(bundle["pr_curves"].items()):
        color = MODEL_COLORS[idx % len(MODEL_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=curve["recall"],
                y=curve["precision"],
                mode="lines",
                name=f"{model_label(name)} (AP={curve['pr_auc']:.3f})",
                line=dict(color=color, width=2.2),
                hovertemplate="Recall %{x:.2f}<br>Precision %{y:.2f}<extra></extra>",
            )
        )
    prevalence = bundle["prevalence"]
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[prevalence, prevalence],
            mode="lines",
            name=f"Random baseline (fraud rate {prevalence:.1%})",
            line=dict(color="#94A3B8", width=1.4, dash="dash"),
            hoverinfo="skip",
        )
    )
    _white_layout(fig, 430)
    fig.update_layout(xaxis_title="Recall (fraud caught)", yaxis_title="Precision (flagged claims that are fraud)")
    return fig


def _calibration_figure(bundle: dict[str, Any]) -> go.Figure:
    fig = go.Figure()
    for idx, (name, cal) in enumerate(bundle["calibration"].items()):
        bins = cal["bins"]
        if not bins:
            continue
        color = MODEL_COLORS[idx % len(MODEL_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=[b["mean_predicted"] for b in bins],
                y=[b["fraction_positive"] for b in bins],
                mode="lines+markers",
                name=f"{model_label(name)} (Brier {cal['brier_score']:.4f})",
                line=dict(color=color, width=2),
                marker=dict(size=6),
                customdata=[[b["count"]] for b in bins],
                hovertemplate="Predicted %{x:.3f}<br>Observed %{y:.3f}<br>n=%{customdata[0]}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect calibration",
            line=dict(color="#94A3B8", width=1.4, dash="dash"),
            hoverinfo="skip",
        )
    )
    _white_layout(fig, 430)
    fig.update_layout(
        xaxis_title="Mean predicted fraud probability",
        yaxis_title="Observed fraud fraction",
        xaxis=dict(range=[0, 1], gridcolor="#F1F5F9", linecolor="#E2E8F0"),
        yaxis=dict(range=[0, 1], gridcolor="#F1F5F9", linecolor="#E2E8F0"),
    )
    return fig


def _confusion_figure(row: pd.Series) -> go.Figure:
    z = [[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]]
    text = [[f"{z[0][0]:,}", f"{z[0][1]:,}"], [f"{z[1][0]:,}", f"{z[1][1]:,}"]]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Predicted Legit", "Predicted Fraud"],
            y=["Actual Legit", "Actual Fraud"],
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=16, color="#0F172A"),
            colorscale=[[0.0, "#F8FAFC"], [0.35, "#CCFBF1"], [0.7, "#FDE68A"], [1.0, "#FCA5A5"]],
            showscale=False,
            hovertemplate="%{y} → %{x}: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        height=320,
        paper_bgcolor=PALETTE["card"],
        plot_bgcolor=PALETTE["card"],
        margin=dict(l=10, r=10, t=30, b=10),
        font=dict(color="#334155", size=12),
        title=dict(text=f"Confusion Matrix · threshold {float(row['threshold']):.3f}", font=dict(size=14, color="#0F172A")),
    )
    return fig


def _fairness_figure(audit_df: pd.DataFrame, attribute: str) -> go.Figure:
    part = audit_df[audit_df["attribute"] == attribute].copy()
    fig = go.Figure()
    series = [
        ("false_positive_rate", "False Positive Rate", "#DC2626"),
        ("false_negative_rate", "False Negative Rate", "#D97706"),
        ("flagged_rate", "Flag Rate", "#0D9488"),
    ]
    for col, label, color in series:
        vals = part[col].fillna(0).tolist()
        fig.add_trace(
            go.Bar(
                x=part["group"].astype(str).tolist(),
                y=[round(v, 3) for v in vals],
                name=label,
                marker_color=color,
                hovertemplate="%{x}<br>" + label + " %{y:.3f}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group")
    _white_layout(fig, 380)
    fig.update_layout(xaxis_title=attribute, yaxis_title="Rate", xaxis=dict(tickangle=-25))
    return fig


def _render_rep_audit(stamp: float) -> None:
    st.markdown("### Operational / Rep ID Audit")
    st.caption(
        "RepNumber is an internal representative identifier. It is excluded from default fraud modeling "
        "(see MODEL_DROP_COLS) to avoid ID leakage and misleading SHAP drivers. This view summarizes "
        "claim outcomes per representative for operational review only — not as a fraud risk factor."
    )
    try:
        audit = _rep_audit_cached(stamp)
    except Exception as exc:
        st.warning(f"Rep ID audit unavailable: {exc}")
        return
    if audit.empty:
        st.info("RepNumber not found in the raw dataset.")
        return
    display = audit.copy()
    display["fraud_rate"] = (display["fraud_rate"] * 100).round(1)
    display["avg_deductible"] = pd.to_numeric(display["avg_deductible"], errors="coerce").round(0)
    display = display.rename(
        columns={
            "RepNumber": "Representative ID",
            "total_claims": "Total Claims",
            "fraud_claims": "Fraud Claims",
            "fraud_rate": "Fraud Rate (%)",
            "avg_deductible": "Avg Deductible (INR)",
        }
    )
    cols = st.columns(3)
    cols[0].metric("Representatives Audited", f"{len(audit):,}")
    top = audit.iloc[0]
    cols[1].metric("Highest Rep Fraud Rate", f"{top['fraud_rate'] * 100:.1f}%")
    cols[2].metric("Overall Fraud Rate", f"{audit['fraud_claims'].sum() / max(audit['total_claims'].sum(), 1) * 100:.1f}%")
    st.dataframe(display, width="stretch", hide_index=True, height=320)


def render_evaluation_tab(
    selected_model_name: str,
    capacity_pct: float,
    stamp: float,
) -> None:
    """Render Model Comparison & Fairness."""
    st.caption(
        "All metrics use the unseen test set. Thresholds are set on validation data for the chosen review capacity."
    )

    with st.spinner("Running evaluation…"):
        bundle = compute_evaluation_bundle(capacity_pct, stamp)

    test_df: pd.DataFrame = bundle["test_df"]
    thresholds: dict[str, float] = bundle["thresholds"]
    brier: dict[str, float] = bundle["brier"]
    fairness: dict[str, dict[str, pd.DataFrame]] = bundle["fairness"]

    # ---- Metrics table ----
    table = test_df.copy()
    table.insert(0, "Model", table["model"].map(model_label))
    table["Brier"] = table["model"].map(brier)
    table = table.rename(
        columns={
            "threshold": "Threshold",
            "pr_auc": "PR-AUC",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "false_positive_rate": "FPR",
            "flagged_rate": "Flag Rate",
            "tp": "TP",
            "fp": "FP",
            "tn": "TN",
            "fn": "FN",
        }
    )
    table = table[
        ["Model", "PR-AUC", "Precision", "Recall", "F1", "FPR", "Flag Rate", "Brier", "Threshold", "TP", "FP", "FN", "TN"]
    ].round(4)
    st.markdown("#### Test-Set Model Comparison")
    st.dataframe(table, width="stretch", hide_index=True)

    best_name = test_df.iloc[0]["model"]
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Best PR-AUC", f"{test_df.iloc[0]['pr_auc']:.3f}", model_label(str(best_name)), delta_color="off")
    best_brier_name = min(brier, key=brier.get) if brier else None
    b2.metric(
        "Best Calibration (Brier)",
        f"{brier[best_brier_name]:.4f}" if best_brier_name else "N/A",
        model_label(best_brier_name) if best_brier_name else None,
        delta_color="off",
    )
    b3.metric("Test Fraud Rate", f"{bundle['prevalence'] * 100:.1f}%")
    b4.metric("Test Claims / Frauds", f"{bundle['n_test']:,} / {bundle['n_test_fraud']:,}")

    # ---- Curves ----
    curve_left, curve_right = st.columns(2, gap="large")
    with curve_left:
        st.markdown("#### Precision–Recall Curves")
        st.plotly_chart(_pr_figure(bundle), width="stretch", config={"displayModeBar": False})
        st.caption("PR-AUC (average precision) is the main ranking metric for imbalanced fraud data.")
    with curve_right:
        st.markdown("#### Probability Calibration Curves")
        st.plotly_chart(_calibration_figure(bundle), width="stretch", config={"displayModeBar": False})
        st.caption(
            "Bottom = Brier score per supervised model (lower is better). Anomaly scores from Isolation "
            "Forest are not probabilities and are excluded from calibration."
        )

    # ---- Confusion + Fairness ----
    st.markdown("#### Confusion Matrix & Subgroup Fairness")
    model_options = test_df["model"].tolist()
    default_idx = model_options.index(selected_model_name) if selected_model_name in model_options else 0
    focus_model = st.selectbox(
        "Model for confusion matrix & fairness audit",
        options=model_options,
        index=default_idx,
        format_func=model_label,
    )
    focus_row = test_df[test_df["model"] == focus_model].iloc[0]
    focus_audit = fairness[focus_model]["audit"]
    focus_summary = fairness[focus_model]["summary"]

    left, right = st.columns([1.0, 1.35], gap="large")
    with left:
        st.plotly_chart(_confusion_figure(focus_row), width="stretch", config={"displayModeBar": False})
        tp, fp, fn, tn = int(focus_row["tp"]), int(focus_row["fp"]), int(focus_row["fn"]), int(focus_row["tn"])
        st.caption(
            f"At threshold {focus_row['threshold']:.3f}: {tp} frauds caught, {fn} missed, "
            f"{fp} legitimate claims flagged, {tn} legitimate claims cleared."
        )
    with right:
        attr_options = focus_audit["attribute"].unique().tolist() if not focus_audit.empty else []
        if attr_options:
            attr = st.selectbox("Fairness attribute", options=attr_options, index=0, key="fairness_attr")
            st.plotly_chart(
                _fairness_figure(focus_audit, attr),
                width="stretch",
                config={"displayModeBar": False},
            )
        else:
            st.info("Fairness attributes not available in the test split (re-run the training pipeline).")

    if not focus_audit.empty:
        audit_display = focus_audit.copy()
        for col in ["flagged_rate", "false_positive_rate", "false_negative_rate", "precision", "recall"]:
            audit_display[col] = pd.to_numeric(audit_display[col], errors="coerce").round(4)
        audit_display = audit_display.rename(
            columns={
                "attribute": "Attribute",
                "group": "Group",
                "n_claims": "Claims",
                "n_actual_fraud": "Actual Fraud",
                "n_flagged": "Flagged",
                "flagged_rate": "Flag Rate",
                "false_positive_rate": "FPR",
                "false_negative_rate": "FNR",
                "precision": "Precision",
                "recall": "Recall",
            }
        )
        with st.expander("Full subgroup fairness table (FPR, FNR, Precision, Recall, Flag Rate)", expanded=False):
            st.dataframe(audit_display, width="stretch", hide_index=True)

    if not focus_summary.empty:
        summary_display = focus_summary.copy()
        for col in ["max_fpr", "min_fpr", "fpr_gap", "max_fnr", "min_fnr", "fnr_gap", "flag_rate_gap"]:
            summary_display[col] = pd.to_numeric(summary_display[col], errors="coerce").round(4)
        summary_display = summary_display.rename(
            columns={
                "attribute": "Attribute",
                "groups": "Groups",
                "max_fpr": "Max FPR",
                "min_fpr": "Min FPR",
                "fpr_gap": "Max FPR Gap",
                "highest_fpr_group": "Highest-FPR Group",
                "max_fnr": "Max FNR",
                "min_fnr": "Min FNR",
                "fnr_gap": "Max FNR Gap",
                "flag_rate_gap": "Flag-Rate Gap",
            }
        )
        st.markdown("##### Fairness Disparity Gaps")
        st.dataframe(summary_display, width="stretch", hide_index=True)
        st.caption(
            "Largest FPR gap across groups is shown per attribute. Smaller gaps mean the model's false "
            "alarms are distributed more evenly. Use this to guide human review, never to auto-decide."
        )

    # ---- Rep ID audit ----
    st.divider()
    _render_rep_audit(stamp)
