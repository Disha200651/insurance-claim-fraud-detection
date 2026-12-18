"""Overview dashboard: plain-language orientation for the insurance fraud app."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.labels import format_inr_band, label_for

PAGE_GUIDE: list[tuple[str, str, str]] = [
    ("", "Triage Queue", "See all claims ranked by fraud risk. Filter by priority and export."),
    ("", "Claim Inspector", "Open one claim. Read its facts, fraud reasons, and log a decision."),
    ("", "New Claim Simulator", "Enter a new claim or change fields. See the risk score change live."),
    ("", "Evidence Check", "Upload damage photos and documents. Find duplicate or weak evidence."),
    ("", "Collusion Network", "See which claims share people, garages, or witnesses."),
    ("", "Model Performance", "Check model quality, fairness gaps, and the Rep ID audit."),
    ("", "Submitted Claims", "Review claims you saved from the simulator."),
    ("", "Decisions Log", "Read and export every investigator decision."),
]

WORKFLOW_STEPS: list[tuple[str, str, str]] = [
    ("1", "Review the queue", "Start with the highest-risk claims flagged for SIU review."),
    ("2", "Inspect the claim", "Read the claim facts and the top reasons for its risk score."),
    ("3", "Check evidence & links", "Verify photos, documents, and shared entities with other claims."),
    ("4", "Log your decision", "Confirm fraud, clear the claim, or ask for more information."),
]

RISK_BANDS = [
    ("High Priority Review", "#DC2626", ""),
    ("Moderate", "#D97706", ""),
    ("Routine", "#0D9488", ""),
]


def _goto(page_key: str) -> None:
    st.session_state["_nav_goto"] = page_key
    st.rerun()


def _band_bars(queue: pd.DataFrame) -> str:
    total = max(len(queue), 1)
    rows = []
    for band, color, icon in RISK_BANDS:
        count = int((queue["priority_band"] == band).sum())
        pct = count / total * 100
        rows.append(
            f'<div class="cs-band-row">'
            f'<span class="cs-band-name">{icon} {band}</span>'
            f'<div class="cs-band-track"><div class="cs-band-fill" '
            f'style="width:{max(pct, 1.5):.1f}%;background:{color};"></div></div>'
            f'<span class="cs-band-count">{count:,} · {pct:.0f}%</span>'
            f"</div>"
        )
    return f'<div class="cs-card"><div class="cs-card-title">Risk band mix in current queue</div>{"".join(rows)}</div>'


def render_overview_page(
    queue_sorted: pd.DataFrame,
    threshold: float,
    val_recall: float,
    dataset_choice: str,
    model_display: str,
    capacity_pct: int,
) -> None:
    """Render the landing dashboard with workflow, KPIs, and quick links."""
    steps_html = "".join(
        f'<div class="cs-step"><div class="cs-step-num">{num}</div>'
        f'<div><div class="cs-step-title">{title}</div>'
        f'<div class="cs-step-desc">{desc}</div></div></div>'
        for num, title, desc in WORKFLOW_STEPS
    )
    st.markdown(
        f"""
        <div class="cs-hero">
          <div class="cs-hero-kicker">Insurance claim fraud detection</div>
          <div class="cs-hero-title">Find suspicious insurance claims before payout.</div>
          <p class="cs-hero-text">
            ClaimGuard SIU scores each claim for fraud risk and puts the riskiest claims first
            for your Special Investigation Unit (SIU). The model only ranks and explains claims.
            A human investigator checks the facts and makes every final decision.
          </p>
          <div class="cs-steps">{steps_html}</div>
          <div class="cs-menu-hint">Pages are in the left panel. If the panel is hidden, click the arrow at the top-left of the page to open it.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    flagged = int(queue_sorted["flagged_for_review"].sum())
    high = int((queue_sorted["priority_band"] == "High Priority Review").sum())
    fraud_rate = float(queue_sorted["historical_label_actual"].mean()) * 100 if len(queue_sorted) else 0.0

    k = st.columns(5)
    k[0].metric("Claims in Queue", f"{len(queue_sorted):,}")
    k[1].metric("Flagged for Review", f"{flagged:,}")
    k[2].metric("High Priority Band", f"{high:,}")
    k[3].metric("Risk Threshold", f"{threshold:.3f}")
    k[4].metric("Fraud Caught (Val)", f"{val_recall * 100:.1f}%")

    left, right = st.columns([1.0, 1.25], gap="large")
    with left:
        st.markdown(_band_bars(queue_sorted), unsafe_allow_html=True)
        st.markdown(
            '<div class="cs-card"><div class="cs-card-title">Current setup</div>'
            f'<div class="cs-muted" style="line-height:1.8;">'
            f"Scoring model: <b>{model_display}</b><br>"
            f"Queue data: <b>{dataset_choice}</b><br>"
            f"Review capacity: <b>top {capacity_pct}%</b> of claims<br>"
            f"Fraud rate in this queue: <b>{fraud_rate:.1f}%</b>"
            f"</div></div>",
            unsafe_allow_html=True,
        )

    with right:
        st.markdown('<div class="cs-card-title">Highest-risk claims to review first</div>', unsafe_allow_html=True)
        top_cols = ["claim_id", "fraud_risk_score", "priority_band"]
        for extra in ("Make", "VehiclePrice", "Fault"):
            if extra in queue_sorted.columns:
                top_cols.append(extra)
        top = queue_sorted.head(6)[top_cols].copy()
        top = top.rename(columns={c: label_for(c) for c in top.columns})
        if "Vehicle Price Band" in top.columns:
            top["Vehicle Price Band"] = top["Vehicle Price Band"].map(format_inr_band)
        if "Fraud Risk Score" in top.columns:
            top["Fraud Risk Score"] = top["Fraud Risk Score"].round(3)
        st.dataframe(top, width="stretch", hide_index=True)
        if st.button("Open Triage Queue →", type="primary", key="ov_goto_queue"):
            _goto("queue")
        st.caption("Tip: pick a claim in Triage Queue, then open Claim Inspector to see why it is risky.")

    st.markdown("#### What each page does")
    guide_html = "".join(
        f'<div class="cs-guide-card"><div class="cs-guide-head"><span>{icon}</span>{name}</div>'
        f'<div class="cs-guide-desc">{desc}</div></div>'
        for icon, name, desc in PAGE_GUIDE
    )
    st.markdown(f'<div class="cs-guide-grid">{guide_html}</div>', unsafe_allow_html=True)

    st.markdown("")
    q1, q2, q3 = st.columns(3)
    if q1.button("Score a new claim", width="stretch", key="ov_goto_intake"):
        _goto("intake")
    if q2.button("Check evidence", width="stretch", key="ov_goto_evidence"):
        _goto("evidence")
    if q3.button("View decisions log", width="stretch", key="ov_goto_decisions"):
        _goto("decisions")
