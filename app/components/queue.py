"""Prioritized Claim Queue tab: color-coded claim cards with plain-language reasons."""
from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from app.theme import band_badge
from src.config import DOMAIN_FEATURE_COLS
from src.explain import explain_batch_risk_factors
from src.labels import format_inr_band, label_for

QUEUE_COLUMNS = [
    "claim_id",
    "fraud_risk_score",
    "priority_band",
    "anomaly_index",
    "flagged_for_review",
    "historical_label_actual",
    "VehiclePrice",
    "Make",
    "PastNumberOfClaims",
    "Days_Policy_Accident",
    "Fault",
    "BasePolicy",
    "PoliceReportFiled",
    "WitnessPresent",
    "Deductible",
]

BAND_OPTIONS = [
    "High + Moderate",
    "High priority only",
    "Moderate only",
    "Routine only",
    "All claims",
]

BAND_CLASS = {
    "High Priority Review": "high",
    "Moderate": "moderate",
    "Routine": "routine",
}

FACT_FIELDS = [
    ("Make", "Vehicle"),
    ("VehiclePrice", "Price band"),
    ("Fault", "Fault"),
    ("PastNumberOfClaims", "Past claims"),
    ("PoliceReportFiled", "Police report"),
    ("WitnessPresent", "Witness"),
]

META_COLS = {
    "claim_id",
    "fraud_risk_score",
    "priority_band",
    "flagged_for_review",
    "anomaly_index",
    "historical_label_actual",
}


@st.cache_data(show_spinner=False)
def _queue_reasons_cached(
    model_name: str,
    dataset_key: str,
    stamp: float,
    claim_ids: tuple[str, ...],
    _model: Any,
    claims_features: pd.DataFrame,
    _background_df: pd.DataFrame | None,
    top_k: int = 3,
) -> list[list[dict[str, object]]]:
    return explain_batch_risk_factors(
        _model, claims_features, background_df=_background_df, top_k=top_k
    )


def _reason_phrase(driver: dict[str, Any]) -> str:
    """Turn a SHAP driver into a short, plain-English phrase."""
    feature = str(driver.get("display_feature", ""))
    column = str(driver.get("column", ""))
    value = str(driver.get("claim_value", ""))
    active = str(driver.get("is_active", ""))
    if active == "Yes":
        return feature
    if column in DOMAIN_FEATURE_COLS:
        return feature if value == "1" else f"{feature}: {value}"
    if active == "—" and value and value != "Missing":
        return f"{feature}: {value}"
    return feature


def _safe_value(value: Any) -> str:
    if value is None:
        return "Missing"
    try:
        if pd.isna(value):
            return "Missing"
    except (TypeError, ValueError):
        pass
    return str(value)


def _risk_block_html(rank: int, claim_id: str, score: float, threshold: float, band_cls: str) -> str:
    score_pct = max(0.0, min(1.0, score)) * 100.0
    thresh_pct = max(0.0, min(1.0, threshold)) * 100.0
    return (
        f'<div class="cs-qhead"><span class="cs-qrank">#{rank}</span>'
        f'<span class="cs-qid">{html.escape(claim_id)}</span></div>'
        f'<div class="cs-qscore-row"><span class="cs-qscore">{score:.3f}</span>'
        f'<span class="cs-qscore-den">fraud risk score</span></div>'
        f'<div class="cs-meter">'
        f'<div class="cs-meter-fill {band_cls}" style="width:{score_pct:.1f}%"></div>'
        f'<div class="cs-meter-thresh" style="left:{thresh_pct:.1f}%"></div>'
        f"</div>"
        f'<div class="cs-meter-note">Review cut-off {threshold:.2f} · flagged above the line</div>'
    )


def render_queue_tab(
    queue_sorted: pd.DataFrame,
    threshold: float,
    selected_model: Any = None,
    selected_model_name: str = "",
    dataset_key: str = "test",
    stamp: float = 0.0,
    background_df: pd.DataFrame | None = None,
) -> None:
    """Render the prioritized claim queue as visual cards with risk reasons."""
    st.caption(
        "Claims are ranked from highest to lowest fraud risk. "
        "Each card shows a color-coded risk meter and the main reasons behind the score."
    )

    legend_items = [
        ("High Priority Review", "high", "At or above the cut-off. Review first."),
        ("Moderate", "moderate", "Just below the cut-off. Review if time allows."),
        ("Routine", "routine", "Well below the cut-off. Low priority."),
    ]
    legend_html = '<div class="cs-legend">'
    for band, cls, desc in legend_items:
        count = int((queue_sorted["priority_band"] == band).sum())
        legend_html += (
            f'<div class="cs-legend-item {cls}">'
            f'<div class="cs-legend-head"><span class="cs-dot {cls}"></span>'
            f'<span class="cs-legend-name">{band}</span>'
            f'<span class="cs-legend-count">{count:,}</span></div>'
            f'<div class="cs-legend-desc">{desc}</div>'
            f"</div>"
        )
    legend_html += "</div>"
    st.markdown(legend_html, unsafe_allow_html=True)

    f1, f2 = st.columns([1.7, 1.3])
    band_choice = f1.segmented_control(
        "Show claims",
        options=BAND_OPTIONS,
        default="High + Moderate",
        key="queue_band_choice",
        width="stretch",
    ) or "High + Moderate"
    search = f2.text_input(
        "Search Claim ID, make, fault, or policy type",
        placeholder="e.g., CLM-12, Toyota, Sedan",
        key="queue_search",
    )

    display_df = queue_sorted.copy()
    if band_choice == "High + Moderate":
        display_df = display_df[display_df["priority_band"].isin(["High Priority Review", "Moderate"])]
    elif band_choice == "High priority only":
        display_df = display_df[display_df["priority_band"] == "High Priority Review"]
    elif band_choice == "Moderate only":
        display_df = display_df[display_df["priority_band"] == "Moderate"]
    elif band_choice == "Routine only":
        display_df = display_df[display_df["priority_band"] == "Routine"]

    if search.strip():
        needle = search.strip().lower()
        mask = display_df["claim_id"].astype(str).str.lower().str.contains(needle)
        for col in ("Make", "PolicyType", "BasePolicy", "Fault"):
            if col in display_df.columns:
                mask = mask | display_df[col].astype(str).str.lower().str.contains(needle)
        display_df = display_df[mask]

    f3, f4, f5 = st.columns([1.2, 0.8, 0.9], vertical_alignment="bottom")
    min_risk = f3.slider(
        "Minimum risk score",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.05,
        key="queue_min_risk",
    )
    cards_shown = f4.selectbox(
        "Cards to show",
        options=[10, 25, 50, 100],
        index=0,
        key="queue_cards_shown",
    )
    display_df = display_df[display_df["fraud_risk_score"] >= min_risk]

    cols_to_show = [c for c in QUEUE_COLUMNS if c in display_df.columns]
    f5.download_button(
        "Download CSV",
        data=display_df[cols_to_show].to_csv(index=False).encode("utf-8"),
        file_name="claim_queue_filtered.csv",
        mime="text/csv",
        key="download_queue_csv",
        width="stretch",
    )

    shown = display_df.head(int(cards_shown)).reset_index(drop=True)
    st.markdown(
        f'<span class="cs-muted">Showing <b>{len(shown):,}</b> of <b>{len(display_df):,}</b> claims · '
        f"cut-off <b>{threshold:.3f}</b></span>",
        unsafe_allow_html=True,
    )
    if shown.empty:
        st.info("No claims match these filters. Try 'All claims' or clear the search.")
        return

    if background_df is not None:
        feature_cols = [c for c in background_df.columns if c in shown.columns]
    else:
        feature_cols = [c for c in shown.columns if c not in META_COLS]
    claims_features = shown[feature_cols].reset_index(drop=True)

    reasons: list[list[dict[str, Any]]] = []
    reason_error = False
    if selected_model is not None:
        try:
            reasons = _queue_reasons_cached(
                selected_model_name,
                dataset_key,
                stamp,
                tuple(shown["claim_id"].astype(str)),
                selected_model,
                claims_features,
                background_df,
                top_k=3,
            )
        except Exception:
            reasons = []
            reason_error = True

    for idx, row in shown.iterrows():
        claim_id = str(row["claim_id"])
        score = float(row["fraud_risk_score"])
        band = str(row["priority_band"])
        band_cls = BAND_CLASS.get(band, "routine")
        flagged = int(row.get("flagged_for_review", 0)) == 1

        with st.container(key=f"qcard_{idx}_{claim_id}"):
            c_score, c_why, c_action = st.columns(
                [1.15, 3.2, 0.75], vertical_alignment="center"
            )
            with c_score:
                st.markdown(
                    _risk_block_html(idx + 1, claim_id, score, threshold, band_cls),
                    unsafe_allow_html=True,
                )
            with c_why:
                state_note = "Flagged for review" if flagged else "Below the review cut-off"
                title = "Why the model flagged this claim" if flagged else "Main risk signals"
                drivers = reasons[idx] if idx < len(reasons) else []
                if reason_error:
                    body = (
                        '<div class="cs-qnone">Reason details are not available for this model.</div>'
                    )
                elif drivers:
                    max_imp = max(float(d["shap_value"]) for d in drivers) or 1.0
                    rows_html = ""
                    for driver in drivers:
                        pct = 100.0 * float(driver["shap_value"]) / max_imp
                        text = html.escape(_reason_phrase(driver))
                        rows_html += (
                            f'<div class="cs-reason">'
                            f'<div class="cs-reason-text">{text}</div>'
                            f'<div class="cs-reason-bar"><span style="width:{max(8.0, pct):.0f}%"></span></div>'
                            f"</div>"
                        )
                    body = f'<div class="cs-qwhy-title">{title}</div>{rows_html}'
                else:
                    body = (
                        f'<div class="cs-qwhy-title">{title}</div>'
                        '<div class="cs-qnone">No strong risk-increasing signals found. '
                        "This claim looks typical.</div>"
                    )

                facts_html = ""
                for col, short_label in FACT_FIELDS:
                    if col in row.index:
                        raw_value = row[col]
                        shown_value = (
                            format_inr_band(raw_value)
                            if col == "VehiclePrice"
                            else _safe_value(raw_value)
                        )
                        value = html.escape(shown_value)
                        facts_html += (
                            f'<span class="cs-fact"><b>{short_label}</b>{value}</span>'
                        )
                why_html = (
                    f'<div class="cs-qwhy-top">{band_badge(band)}'
                    f'<span class="cs-qstate">{state_note}</span></div>'
                    f"{body}"
                    f'<div class="cs-facts">{facts_html}</div>'
                )
                st.markdown(why_html, unsafe_allow_html=True)
            with c_action:
                if st.button(
                    "Inspect",
                    key=f"queue_btn_{idx}_{claim_id}",
                    width="stretch",
                    help="Open this claim in the Claim Inspector.",
                ):
                    st.session_state["inspector_claim_id"] = claim_id
                    st.session_state["_nav_goto"] = "inspector"
                    st.rerun()

    # Optional raw table for users who prefer the classic grid.
    with st.expander("View as a plain table", expanded=False):
        table = shown[cols_to_show].copy()
        table = table.rename(columns={c: label_for(c) for c in table.columns})
        if "Vehicle Price Band" in table.columns:
            table["Vehicle Price Band"] = table["Vehicle Price Band"].map(format_inr_band)
        if "Fraud Risk Score" in table.columns:
            table["Fraud Risk Score"] = table["Fraud Risk Score"].round(3)
        if "Anomaly Index" in table.columns:
            table["Anomaly Index"] = table["Anomaly Index"].round(3)
        if "Flagged for Review" in table.columns:
            table["Flagged for Review"] = table["Flagged for Review"].map({1: "Yes", 0: "No"})
        if "Historical Label (Actual)" in table.columns:
            table["Historical Label (Actual)"] = table["Historical Label (Actual)"].map(
                {1: "Fraud", 0: "Legit"}
            )
        st.dataframe(table, width="stretch", hide_index=True, height=360)
