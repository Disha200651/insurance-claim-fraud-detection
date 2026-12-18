"""Structured Claim Dossier grid rendered as clean cards."""
from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from src.labels import COLUMN_LABELS, format_inr_band, label_for

DOSSIER_GROUPS: list[tuple[str, list[str]]] = [
    (
        "Policyholder & Driver",
        ["Age", "AgeOfPolicyHolder", "Sex", "MaritalStatus", "DriverRating", "AddressChange_Claim"],
    ),
    (
        "Vehicle",
        ["Make", "VehicleCategory", "VehiclePrice", "AgeOfVehicle", "NumberOfCars", "Deductible"],
    ),
    (
        "Policy",
        ["PolicyType", "BasePolicy", "AgentType", "Days_Policy_Accident", "Days_Policy_Claim", "Year"],
    ),
    (
        "Incident & Claim",
        ["AccidentArea", "Month", "DayOfWeek", "WeekOfMonth", "MonthClaimed", "DayOfWeekClaimed",
         "WeekOfMonthClaimed", "Fault", "PoliceReportFiled", "WitnessPresent",
         "PastNumberOfClaims", "NumberOfSuppliments"],
    ),
    (
        "Engineered Risk Flags",
        ["no_police_or_witness", "recent_address_change", "repeat_claimant_flag"],
    ),
    (
        "Intake Tags",
        ["claimant_tag", "garage_tag", "witness_tag", "policy_ref", "incident_date"],
    ),
]


def _fmt(value: Any, column: str | None = None) -> str:
    if column == "VehiclePrice":
        return format_inr_band(value)
    if value is None:
        return "—"
    try:
        if pd.isna(value):
            return "Missing"
    except (TypeError, ValueError):
        pass
    if isinstance(value, float):
        if value.is_integer():
            return f"{int(value):,}"
        return f"{value:,.3f}".rstrip("0").rstrip(".")
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    text = str(value)
    return text if text.strip() else "—"


def render_claim_dossier(record: dict[str, Any] | pd.Series) -> None:
    """Render a claim record as grouped, readable dossier cards (no raw JSON)."""
    data = record.to_dict() if isinstance(record, pd.Series) else dict(record)
    used: set[str] = set()

    for group_title, columns in DOSSIER_GROUPS:
        present = [c for c in columns if c in data]
        if not present:
            continue
        used.update(present)
        st.markdown(f'<div class="cs-dossier-group">{group_title}</div>', unsafe_allow_html=True)
        items_html = ""
        for col in present:
            label = html.escape(COLUMN_LABELS.get(col, label_for(col)))
            value = html.escape(_fmt(data.get(col), col))
            items_html += (
                f'<div class="cs-dossier-item">'
                f'<div class="cs-dossier-label">{label}</div>'
                f'<div class="cs-dossier-value">{value}</div>'
                f"</div>"
            )
        st.markdown(f'<div class="cs-dossier-grid">{items_html}</div>', unsafe_allow_html=True)

    # Any remaining non-internal fields
    skip = {
        "claim_id", "fraud_risk_score", "anomaly_index", "priority_band",
        "flagged_for_review", "historical_label_actual", "payload_json", "payload",
        "id", "created_at", "claim_ref", "source_preset", "model_name",
        "risk_score", "threshold_used", "predicted_flag",
    }
    extras = [
        c for c in data
        if c not in used and c not in skip and not str(c).startswith("_")
    ]
    if extras:
        st.markdown('<div class="cs-dossier-group">Other Fields</div>', unsafe_allow_html=True)
        items_html = ""
        for col in extras[:24]:
            label = html.escape(COLUMN_LABELS.get(col, label_for(col)))
            value = html.escape(_fmt(data.get(col), col))
            items_html += (
                f'<div class="cs-dossier-item">'
                f'<div class="cs-dossier-label">{label}</div>'
                f'<div class="cs-dossier-value">{value}</div>'
                f"</div>"
            )
        st.markdown(f'<div class="cs-dossier-grid">{items_html}</div>', unsafe_allow_html=True)
