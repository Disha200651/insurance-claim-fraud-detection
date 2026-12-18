"""Live Claim Intake & What-If Simulator component."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from app.components.shap import render_shap_drivers
from app.theme import band_badge
from src.config import DOMAIN_FEATURE_COLS
from src.database import save_submitted_claim
from src.explain import explain_single_claim
from src.features import add_domain_features
from src.intake import (
    build_claim_frame,
    build_default_claim,
    build_sample_presets,
    generate_claim_ref,
    score_claim,
)
from src.labels import format_inr_band, label_for, model_label

MISSING = "— Missing —"

TAG_FIELDS: list[tuple[str, str, str]] = [
    ("claimant_tag", "Claimant / Policyholder Tag", "e.g., R. Sharma / PH-014"),
    ("garage_tag", "Repair Garage / Shop", "e.g., Metro Auto Care"),
    ("witness_tag", "Witness / Contact", "e.g., R. Iyer (witness)"),
    ("policy_ref", "Policy Reference", "e.g., POL-2024-0193"),
    ("incident_date", "Incident Date", "e.g., 2024-03-14"),
]

FIELD_ORDER = [
    "AccidentArea", "Fault", "PoliceReportFiled", "WitnessPresent",
    "PolicyType", "BasePolicy", "VehicleCategory", "Make", "VehiclePrice",
    "Deductible", "Age", "AgeOfPolicyHolder", "Sex", "MaritalStatus",
    "DriverRating", "Days_Policy_Accident", "Days_Policy_Claim",
    "PastNumberOfClaims", "NumberOfSuppliments", "AddressChange_Claim",
    "AgeOfVehicle", "NumberOfCars", "Month", "DayOfWeek", "WeekOfMonth",
    "MonthClaimed", "DayOfWeekClaimed", "WeekOfMonthClaimed", "AgentType", "Year",
]

NUMERIC_STEPS = {"Deductible": 50.0, "Age": 1.0, "Year": 1.0, "DriverRating": 1.0}


@st.cache_data(show_spinner=False)
def _presets_cached(
    model_name: str,
    stamp: float,
    _model: Any,
    _iso_model: Any,
    _X_test: pd.DataFrame,
    _y_test: pd.Series,
) -> dict[str, dict[str, Any]]:
    return build_sample_presets(_X_test, _y_test, _model, _iso_model)


@st.cache_data(show_spinner=False)
def _default_claim_cached(stamp: float, _X_train: pd.DataFrame) -> dict[str, Any]:
    return build_default_claim(_X_train)


def _widget_value(value: Any, kind: str) -> Any:
    if kind == "numeric":
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            return None
        return float(value)
    if value is None:
        return MISSING
    try:
        if pd.isna(value):
            return MISSING
    except (TypeError, ValueError):
        return MISSING
    return str(value)


def _apply_preset(
    preset_claim: dict[str, Any],
    form_cols: list[str],
    kinds: dict[str, str],
    options: dict[str, list[str]],
) -> None:
    for col in form_cols:
        val = _widget_value(preset_claim.get(col, np.nan), kinds[col])
        if kinds[col] == "category" and val not in options[col]:
            val = MISSING
        st.session_state[f"intake_{col}"] = val
    for tag_key, _, _ in TAG_FIELDS:
        st.session_state[f"intake_{tag_key}"] = ""


def _render_band_card(score: dict[str, Any], threshold: float) -> None:
    risk = score["risk_score"]
    band = score["priority_band"]
    kind = {
        "High Priority Review": "high",
        "Moderate": "moderate",
        "Routine": "routine",
    }.get(band, "neutral")
    st.markdown(
        f"""
        <div class="cs-card" style="border-left:4px solid {'#DC2626' if kind == 'high' else '#D97706' if kind == 'moderate' else '#0D9488'};">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
            <div>
              <div class="cs-dossier-label">Fraud Risk Score</div>
              <div style="font-size:2.0rem;font-weight:800;color:#0F172A;line-height:1.1;">{risk:.3f}</div>
            </div>
            <div style="text-align:right;">
              <div style="margin-bottom:6px;">{band_badge(band)}</div>
              <div class="cs-muted">Decision threshold: {threshold:.3f}</div>
              <div class="cs-muted">{'Flagged for review' if score['flagged'] else 'Below threshold'}</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(float(min(max(risk, 0.0), 1.0)))
    cols = st.columns(3)
    cols[0].metric("Risk Score", f"{risk:.3f}")
    anom = score.get("anomaly_index")
    cols[1].metric("Anomaly Index", f"{anom:.3f}" if anom is not None else "N/A")
    cols[2].metric("Flagged", "Yes" if score["flagged"] else "No")


def render_intake_tab(ctx: dict[str, Any]) -> None:
    """Render the live claim intake and what-if simulator."""
    model = ctx["model"]
    model_name = ctx["model_name"]
    iso_model = ctx.get("iso_model")
    threshold = float(ctx["threshold"])
    X_train: pd.DataFrame = ctx["X_train"]
    X_test: pd.DataFrame = ctx["X_test"]
    y_test = ctx["y_test"]
    iso_range = ctx.get("iso_range")
    feature_columns: list[str] = ctx["feature_columns"]
    stamp = float(ctx.get("stamp", 0.0))

    form_cols = [c for c in feature_columns if c not in DOMAIN_FEATURE_COLS and c in X_train.columns]
    ordered_cols = [c for c in FIELD_ORDER if c in form_cols] + [c for c in form_cols if c not in FIELD_ORDER]

    kinds: dict[str, str] = {}
    options: dict[str, list[str]] = {}
    for col in ordered_cols:
        if pd.api.types.is_numeric_dtype(X_train[col]):
            kinds[col] = "numeric"
        else:
            kinds[col] = "category"
            vals = sorted({str(v) for v in X_train[col].dropna().unique()})
            options[col] = vals + [MISSING]

    default_claim = _default_claim_cached(stamp, X_train)
    presets = _presets_cached(model_name, stamp, model, iso_model, X_test, y_test)
    preset_names = [*presets.keys(), "Blank / Default"]

    st.caption(
        "Load a sample claim or enter your own. Change any field to see the fraud risk score, "
        f"priority band, and top reasons update at once. Model: **{model_label(model_name)}**."
    )

    preset_name = st.radio(
        "Load a realistic sample preset",
        options=preset_names,
        horizontal=True,
        key="intake_preset",
    )
    token = f"{model_name}::{preset_name}"
    if st.session_state.get("_intake_applied") != token:
        chosen = presets.get(preset_name, default_claim)
        _apply_preset(chosen, ordered_cols, kinds, options)
        st.session_state["_intake_applied"] = token

    left, right = st.columns([1.15, 1.0], gap="large")

    with left:
        with st.expander("Claim details (edit to run what-if scenarios)", expanded=True):
            grid_cols = st.columns(2)
            for idx, col in enumerate(ordered_cols):
                target = grid_cols[idx % 2]
                widget_key = f"intake_{col}"
                label = label_for(col)
                if kinds[col] == "numeric":
                    step = NUMERIC_STEPS.get(col, 1.0)
                    fmt = "%.0f" if col in ("Age", "Year", "DriverRating", "Deductible") else "%.2f"
                    if widget_key in st.session_state:
                        target.number_input(
                            label, min_value=0.0, step=step, key=widget_key, format=fmt
                        )
                    else:
                        target.number_input(
                            label,
                            min_value=0.0,
                            value=_widget_value(default_claim.get(col), "numeric"),
                            step=step,
                            key=widget_key,
                            format=fmt,
                        )
                else:
                    select_display = (
                        {"format_func": format_inr_band} if col == "VehiclePrice" else {}
                    )
                    if widget_key in st.session_state:
                        if st.session_state[widget_key] not in options[col]:
                            st.session_state[widget_key] = MISSING
                        target.selectbox(
                            label, options=options[col], key=widget_key, **select_display
                        )
                    else:
                        default_val = _widget_value(default_claim.get(col), "category")
                        if default_val not in options[col]:
                            default_val = MISSING
                        target.selectbox(
                            label,
                            options=options[col],
                            index=options[col].index(default_val),
                            key=widget_key,
                            **select_display,
                        )

            st.markdown('<div class="cs-dossier-group">Entity tags for collusion analysis (optional)</div>', unsafe_allow_html=True)
            tag_cols = st.columns(2)
            for idx, (tag_key, tag_label, placeholder) in enumerate(TAG_FIELDS):
                widget_key = f"intake_{tag_key}"
                if widget_key not in st.session_state:
                    st.session_state[widget_key] = ""
                tag_cols[idx % 2].text_input(tag_label, key=widget_key, placeholder=placeholder)

    # Build claim dictionary from widget state
    claim: dict[str, Any] = {}
    for col in ordered_cols:
        val = st.session_state.get(f"intake_{col}")
        if kinds[col] == "numeric":
            claim[col] = np.nan if val is None else float(val)
        else:
            claim[col] = np.nan if val == MISSING else val

    tags = {tag_key: str(st.session_state.get(f"intake_{tag_key}", "") or "").strip() for tag_key, _, _ in TAG_FIELDS}

    # Auto-derive engineered flags (no manual editing)
    claim_df = build_claim_frame(claim, feature_columns)
    claim_df = add_domain_features(claim_df)
    claim_df = claim_df.reindex(columns=feature_columns)

    score = score_claim(model, iso_model, claim_df, threshold, iso_range)

    with right:
        _render_band_card(score, threshold)
        st.markdown("#### Why this score? (SHAP drivers)")
        try:
            exp = explain_single_claim(model, claim_df, background_df=X_train, top_k=8)
            drivers_df = pd.DataFrame(exp["top_drivers"])
            render_shap_drivers(drivers_df)
        except Exception as exc:  # pragma: no cover - defensive
            st.warning(f"SHAP explanation unavailable for this estimator: {exc}")

        with st.form("submit_claim_form"):
            reviewer = st.text_input("Submitted by (Investigator Name)", value="SIU Analyst")
            submitted = st.form_submit_button("Submit Claim & Save to Registry", type="primary")
        if submitted:
            claim_ref = generate_claim_ref()
            payload = {**claim_df.iloc[0].to_dict(), **tags}
            payload = {
                k: (None if isinstance(v, float) and np.isnan(v) else v)
                for k, v in payload.items()
            }
            try:
                rec_id = save_submitted_claim(
                    claim_ref=claim_ref,
                    payload=payload,
                    model_name=model_name,
                    risk_score=score["risk_score"],
                    threshold_used=threshold,
                    priority_band=score["priority_band"],
                    predicted_flag=score["flagged"],
                    anomaly_index=score.get("anomaly_index"),
                    source_preset=preset_name,
                )
                st.success(
                    f"Saved submission #{rec_id} with reference **{claim_ref}** — review it in the "
                    "**Submitted Claims** tab (decision log, evidence, collusion network)."
                )
                st.session_state["last_submitted_ref"] = claim_ref
            except Exception as exc:
                st.error(f"Could not save the submitted claim: {exc}")

    with st.expander("Current claim snapshot (model-ready values incl. derived flags)"):
        snapshot = claim_df.T.reset_index()
        snapshot.columns = ["Feature", "Value"]
        snapshot["Feature"] = snapshot["Feature"].map(label_for)
        snapshot["Value"] = snapshot["Value"].map(
            lambda v: "Missing" if pd.isna(v) else str(v)
        )
        band_label = label_for("VehiclePrice")
        snapshot["Value"] = [
            format_inr_band(v) if f == band_label else v
            for f, v in zip(snapshot["Feature"], snapshot["Value"])
        ]
        st.dataframe(snapshot, width="stretch", hide_index=True)
