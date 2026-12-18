"""Claim Inspector & SHAP tab component."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.components.dossier import render_claim_dossier
from app.components.shap import render_global_importance, render_shap_drivers
from app.components.submissions import render_decision_form
from app.theme import band_badge
from src.explain import explain_single_claim, get_global_feature_importance
from src.labels import model_label


@st.cache_data(show_spinner=False)
def _global_importance_cached(
    model_name: str,
    dataset_key: str,
    stamp: float,
    _model: Any,
    _X_queue: pd.DataFrame,
) -> pd.DataFrame:
    return get_global_feature_importance(_model, _X_queue, max_rows=200, top_n=8)


def render_inspector_tab(
    queue_sorted: pd.DataFrame,
    X_queue: pd.DataFrame,
    selected_model: Any,
    selected_model_name: str,
    threshold: float,
    dataset_key: str = "test",
    stamp: float = 0.0,
    feature_columns: list[str] | None = None,
) -> None:
    """Render an individual claim with clean SHAP drivers, dossier, and decision form."""
    st.caption(
        "Pick a claim below. Read its facts, check the top reasons for its risk score, "
        "then log your decision in the form on the right."
    )

    claim_ids = queue_sorted["claim_id"].astype(str).tolist()
    if not claim_ids:
        st.info("No claims in queue.")
        return
    if st.session_state.get("inspector_claim_id") not in claim_ids:
        st.session_state["inspector_claim_id"] = claim_ids[0]
    chosen = st.selectbox("Select Claim ID to inspect", options=claim_ids, key="inspector_claim_id")

    selected_row = queue_sorted[queue_sorted["claim_id"].astype(str) == str(chosen)].iloc[0]
    raw_feature_cols = feature_columns or list(X_queue.columns)
    single_claim_df = pd.DataFrame([{c: selected_row[c] for c in raw_feature_cols}])

    score_val = float(selected_row["fraud_risk_score"])
    band_val = str(selected_row["priority_band"])
    flagged_val = int(selected_row["flagged_for_review"])
    anom_val = float(selected_row["anomaly_index"]) if "anomaly_index" in selected_row.index and pd.notna(selected_row.get("anomaly_index")) else None
    actual = selected_row.get("historical_label_actual")

    m = st.columns(4)
    m[0].metric("Fraud Risk Score", f"{score_val:.3f}")
    m[1].metric("Anomaly Index", f"{anom_val:.3f}" if anom_val is not None else "N/A")
    m[2].metric("Decision Threshold", f"{threshold:.3f}")
    m[3].metric(
        "Historical Label (eval only)",
        "Fraud" if int(actual) == 1 else "Legit" if actual is not None else "N/A",
    )
    st.markdown(
        f'{band_badge(band_val)} &nbsp; <span class="cs-muted">Claim <b>{chosen}</b> · '
        f"{'Flagged for review' if flagged_val else 'Below threshold'} · model {model_label(selected_model_name)}</span>",
        unsafe_allow_html=True,
    )

    st.markdown("#### Claim Dossier")
    dossier_cols = ["claim_id", *raw_feature_cols]
    render_claim_dossier(selected_row[dossier_cols].to_dict())

    left, right = st.columns([1.35, 1.0], gap="large")
    with left:
        st.markdown("#### Key Fraud Risk Drivers (SHAP)")
        try:
            exp = explain_single_claim(
                selected_model, single_claim_df, background_df=X_queue, top_k=8
            )
            drivers_df = pd.DataFrame(exp["top_drivers"])
            render_shap_drivers(drivers_df)
        except Exception as exc:
            st.warning(f"SHAP explanation unavailable for this estimator: {exc}")

        with st.expander("Global Fraud Indicators (sampled queue)", expanded=False):
            try:
                glob_df = _global_importance_cached(
                    selected_model_name, dataset_key, stamp, selected_model, X_queue
                )
                render_global_importance(glob_df)
            except Exception as exc:
                st.info(f"Global feature importance unavailable: {exc}")

    with right:
        render_decision_form(
            claim_id=str(chosen),
            model_name=selected_model_name,
            risk_score=score_val,
            threshold=threshold,
            predicted_flag=flagged_val,
            anomaly_score=anom_val,
            key_prefix=f"insp_{str(chosen).replace('-', '_')}",
        )
