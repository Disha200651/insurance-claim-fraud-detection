"""Submitted claims registry, investigator decision form and decisions audit log."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from app.components.dossier import render_claim_dossier
from app.components.shap import render_shap_drivers
from app.theme import band_badge
from src.database import ALLOWED_DECISIONS, fetch_decisions, fetch_submitted_claims, save_decision
from src.explain import explain_single_claim
from src.labels import model_label

BAND_KIND = {"High Priority Review": "high", "Moderate": "moderate", "Routine": "routine"}


def render_decision_form(
    claim_id: str,
    model_name: str,
    risk_score: float,
    threshold: float,
    predicted_flag: int,
    anomaly_score: float | None,
    key_prefix: str,
) -> None:
    """Human-in-the-loop decision form persisted to SQLite."""
    st.markdown("#### Log Investigator Decision")
    st.caption(
        "Human-in-the-loop: decide from claim facts and verified evidence — never from the risk score alone."
    )
    form_key = f"decision_form_{key_prefix}"
    with st.form(form_key):
        reviewer = st.text_input(
            "Investigator Name", value="SIU Analyst", key=f"reviewer_{key_prefix}"
        )
        decision = st.radio(
            "Decision",
            options=list(ALLOWED_DECISIONS),
            index=2,
            key=f"decision_{key_prefix}",
        )
        notes = st.text_area(
            "Investigation Notes / Evidence Checked",
            placeholder="E.g., verified police report status, checked photos and repair estimate, reviewed prior claim history…",
            height=100,
            key=f"notes_{key_prefix}",
        )
        submitted = st.form_submit_button("Save Decision to Audit Log", type="primary")

    if submitted:
        try:
            rec_id = save_decision(
                claim_id=str(claim_id),
                model_name=model_name,
                risk_score=float(risk_score),
                threshold_used=float(threshold),
                predicted_flag=int(predicted_flag),
                decision=decision,
                investigator_name=reviewer,
                notes=notes,
                anomaly_score=anomaly_score,
            )
            st.success(f"Saved decision #{rec_id} for **{claim_id}**: **{decision}**.")
        except Exception as exc:
            st.error(f"Could not save the decision: {exc}")


def _submitted_features(payload: dict[str, Any], feature_columns: list[str]) -> pd.DataFrame:
    row = {col: payload.get(col, np.nan) for col in feature_columns}
    return pd.DataFrame([row])


def render_submissions_tab(
    models: dict[str, Any],
    feature_columns: list[str],
    X_train: pd.DataFrame,
) -> None:
    """Render the Submitted Claims registry with review + decisions."""
    st.caption(
        "Claims submitted from the Live Intake & What-If Simulator. Stored in SQLite (`fraud_audit.db`), "
        "they survive refreshes and restarts. Review each claim, run SHAP, and log a human decision."
    )

    sub_df = fetch_submitted_claims()
    if sub_df.empty:
        st.info(
            "No submitted claims yet. Open **New Claim Simulator** in the sidebar, "
            "pick a sample or edit a claim, and click **Submit Claim & Save to Registry**."
        )
        return

    exploded = sub_df.copy()
    for col in ["claimant_tag", "garage_tag", "witness_tag"]:
        exploded[col] = exploded["payload"].apply(
            lambda p, c=col: (p or {}).get(c, "") if isinstance(p, dict) else ""
        )

    f1, f2, f3 = st.columns([1.2, 1.5, 1.0])
    bands = f1.multiselect(
        "Filter by priority band",
        options=["High Priority Review", "Moderate", "Routine"],
        default=["High Priority Review", "Moderate", "Routine"],
        key="sub_band_filter",
    )
    search = f2.text_input(
        "Search claim reference / claimant / garage",
        placeholder="e.g., SUB- or Metro Auto",
        key="sub_search",
    )
    filtered = exploded[exploded["priority_band"].isin(bands)] if bands else exploded
    if search.strip():
        needle = search.strip().lower()
        mask = (
            filtered["claim_ref"].astype(str).str.lower().str.contains(needle)
            | filtered["claimant_tag"].astype(str).str.lower().str.contains(needle)
            | filtered["garage_tag"].astype(str).str.lower().str.contains(needle)
        )
        filtered = filtered[mask]
    f3.metric("Submissions", f"{len(filtered)} / {len(exploded)}")

    if filtered.empty:
        st.info("No submitted claims match the current filters.")
        return

    table = pd.DataFrame(
        {
            "Claim Ref": filtered["claim_ref"],
            "Submitted (UTC)": filtered["created_at"],
            "Preset": filtered["source_preset"].fillna("Custom"),
            "Model": filtered["model_name"].map(model_label),
            "Risk Score": filtered["risk_score"].round(3),
            "Priority Band": filtered["priority_band"],
            "Anomaly Index": pd.to_numeric(filtered["anomaly_index"], errors="coerce").round(3),
            "Flagged": filtered["predicted_flag"].map({1: "Yes", 0: "No"}),
            "Claimant Tag": filtered["claimant_tag"],
            "Garage": filtered["garage_tag"],
            "Witness": filtered["witness_tag"],
        }
    )
    st.dataframe(table, width="stretch", hide_index=True, height=260)
    st.download_button(
        "⬇Download Submitted Claims CSV",
        data=filtered.drop(columns=["payload"], errors="ignore").to_csv(index=False).encode("utf-8"),
        file_name="submitted_claims.csv",
        mime="text/csv",
        key="download_submitted_csv",
    )

    claim_refs = filtered["claim_ref"].astype(str).tolist()
    default_ref = st.session_state.get("last_submitted_ref")
    default_idx = claim_refs.index(default_ref) if default_ref in claim_refs else 0
    chosen_ref = st.selectbox("Select a submitted claim to review", options=claim_refs, index=default_idx, key="sub_selected_ref")
    record = filtered[filtered["claim_ref"].astype(str) == str(chosen_ref)].iloc[0]
    payload = record["payload"] if isinstance(record["payload"], dict) else {}

    risk = float(record["risk_score"])
    band = str(record["priority_band"])
    anomaly = (
        float(record["anomaly_index"])
        if pd.notna(record.get("anomaly_index"))
        else None
    )
    record_model_name = str(record["model_name"])
    model_obj = models.get(record_model_name)

    m = st.columns(4)
    m[0].metric("Fraud Risk Score", f"{risk:.3f}")
    m[1].metric("Anomaly Index", f"{anomaly:.3f}" if anomaly is not None else "N/A")
    m[2].metric("Model Used", model_label(record_model_name))
    m[3].metric("Threshold", f"{float(record['threshold_used']):.3f}")
    st.markdown(
        f'{band_badge(band)} &nbsp; <span class="cs-muted">Claim ref: <b>{chosen_ref}</b> · '
        f"submitted {record['created_at']} · preset: {record.get('source_preset') or 'Custom'}</span>",
        unsafe_allow_html=True,
    )

    st.markdown("#### Claim Dossier")
    dossier_record = {"claim_ref": chosen_ref, **payload}
    render_claim_dossier(dossier_record)

    left, right = st.columns([1.35, 1.0], gap="large")
    with left:
        st.markdown("#### SHAP Risk Drivers")
        if model_obj is not None:
            try:
                claim_df = _submitted_features(payload, feature_columns)
                exp = explain_single_claim(model_obj, claim_df, background_df=X_train, top_k=8)
                render_shap_drivers(pd.DataFrame(exp["top_drivers"]))
            except Exception as exc:
                st.warning(f"SHAP explanation unavailable: {exc}")
        else:
            st.info("The model that scored this claim is not available. Re-run training.")
    with right:
        render_decision_form(
            claim_id=chosen_ref,
            model_name=record_model_name,
            risk_score=risk,
            threshold=float(record["threshold_used"]),
            predicted_flag=int(record["predicted_flag"]),
            anomaly_score=anomaly,
            key_prefix=f"sub_{chosen_ref}",
        )


def render_decisions_tab() -> None:
    """Render the Investigator Decisions Log persisted in SQLite."""
    st.caption(
        "Human-in-the-loop audit trail persisted in SQLite (`fraud_audit.db`). Every decision is made "
        "and recorded by a human investigator — the model only ranks claims for review."
    )

    filter_col, search_col = st.columns([1.1, 1.6])
    decision_filter = filter_col.selectbox(
        "Filter by decision",
        options=["All", *ALLOWED_DECISIONS],
        index=0,
        key="dec_decision_filter",
    )
    claim_search = search_col.text_input(
        "Search claim ID", placeholder="e.g., CLM- or SUB-", key="dec_claim_search"
    )
    decisions_df = fetch_decisions(
        decision_filter=decision_filter,
        claim_id_contains=claim_search.strip() or None,
    )

    if decisions_df.empty:
        st.info("No investigator decisions recorded yet for this filter.")
        return

    counts = decisions_df["decision"].value_counts().to_dict()
    m = st.columns(4)
    m[0].metric("Decisions Shown", f"{len(decisions_df):,}")
    m[1].metric("Confirm Fraud", f"{counts.get('Confirm Fraud', 0):,}")
    m[2].metric("Clear Claim", f"{counts.get('Clear Claim', 0):,}")
    m[3].metric("Need More Information", f"{counts.get('Need More Information', 0):,}")

    display = decisions_df.copy()
    display["model_name"] = display["model_name"].map(model_label)
    display["risk_score"] = pd.to_numeric(display["risk_score"], errors="coerce").round(3)
    display["anomaly_score"] = pd.to_numeric(display["anomaly_score"], errors="coerce").round(3)
    display["threshold_used"] = pd.to_numeric(display["threshold_used"], errors="coerce").round(3)
    display["predicted_flag"] = display["predicted_flag"].map({1: "Flagged", 0: "Not flagged"})
    display = display.rename(
        columns={
            "id": "ID",
            "claim_id": "Claim ID",
            "model_name": "Model",
            "risk_score": "Risk Score",
            "anomaly_score": "Anomaly Score",
            "threshold_used": "Threshold",
            "predicted_flag": "Model Flag",
            "decision": "Decision",
            "investigator_name": "Investigator",
            "notes": "Notes",
            "created_at": "Timestamp (UTC)",
        }
    )
    st.dataframe(display, width="stretch", hide_index=True, height=360)
    st.download_button(
        "⬇Download Decisions CSV",
        data=decisions_df.to_csv(index=False).encode("utf-8"),
        file_name="investigator_decisions.csv",
        mime="text/csv",
        key="download_decisions_csv",
    )
