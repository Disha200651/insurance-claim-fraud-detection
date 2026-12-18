"""ClaimGuard SIU — Insurance Claim Fraud Review (Streamlit web app)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.evaluation import render_evaluation_tab
from app.components.evidence import render_evidence_tab
from app.components.inspector import render_inspector_tab
from app.components.intake import render_intake_tab
from app.components.network import render_network_tab
from app.components.overview import render_overview_page
from app.components.queue import render_queue_tab
from app.components.submissions import render_decisions_tab, render_submissions_tab
from app.theme import (
    APP_NAME,
    APP_TAGLINE,
    advisory_banner,
    inject_theme,
    page_header,
    sidebar_brand,
)
from src.config import DB_PATH, MODELS_DIR
from src.database import fetch_submitted_claims, init_db
from src.evaluate import load_saved_splits, load_trained_models, select_capacity_threshold
from src.intake import classify_risk_band, compute_iso_range
from src.labels import model_label
from src.train import get_anomaly_scores

st.set_page_config(
    page_title=f"{APP_NAME} | {APP_TAGLINE}",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_ITEMS: list[tuple[str, str, str]] = [
    ("overview", "Overview", "Dashboard, guide, and quick actions."),
    ("queue", "Triage Queue", "All claims ranked by fraud risk score."),
    ("inspector", "Claim Inspector", "One claim in detail, with reasons and decision form."),
    ("intake", "New Claim Simulator", "Enter or edit a claim and see the risk score live."),
    ("evidence", "Evidence Check", "Analyze damage photos and claim documents."),
    ("network", "Collusion Network", "Find claims that share people, garages, or witnesses."),
    ("evaluation", "Model Performance", "Accuracy, fairness gaps, and Rep ID audit."),
    ("submissions", "Submitted Claims", "Review claims saved from the simulator."),
    ("decisions", "Decisions Log", "Human decisions saved in the audit database."),
]
NAV_KEYS = [item[0] for item in NAV_ITEMS]
NAV_LABELS = {key: label for key, label, _ in NAV_ITEMS}
NAV_TITLES = {
    "overview": ("Overview", "Understand the app at a glance and jump to the right page."),
    "queue": ("Triage Queue", "Prioritized list of insurance claims for SIU review."),
    "inspector": ("Claim Inspector", "Read one claim, see why it scored high or low, and log your decision."),
    "intake": ("New Claim Simulator", "Score a new claim or test what-if changes in real time."),
    "evidence": ("Evidence Check", "Verify damage photos and claim documents for fraud signals."),
    "network": ("Collusion Network", "Explore shared entities and linked claim clusters."),
    "evaluation": ("Model Performance", "Compare models, check calibration, fairness, and Rep ID audit."),
    "submissions": ("Submitted Claims", "Review claims saved from the simulator and log decisions."),
    "decisions": ("Decisions Log", "Audit trail of all investigator decisions."),
}


@st.cache_resource
def get_cached_resources():
    """Load splits + trained models once per process and ensure SQLite tables exist."""
    splits = load_saved_splits()
    models = load_trained_models()
    init_db(DB_PATH)
    return splits, models


def artifact_stamp() -> float:
    """Timestamp of the newest model/report artifact (cache invalidation key)."""
    paths = list(MODELS_DIR.glob("*.joblib")) + [MODELS_DIR / "evaluation_report.json"]
    stamps = [p.stat().st_mtime for p in paths if p.exists()]
    return max(stamps) if stamps else 0.0


def get_scores_for_split(model, model_name: str, X_df: pd.DataFrame) -> np.ndarray:
    """Probabilities for supervised models; anomaly scores for Isolation Forest."""
    if model_name == "isolation_forest":
        scores = get_anomaly_scores(model, X_df)
        s_min, s_max = float(np.min(scores)), float(np.max(scores))
        if s_max > s_min:
            return (scores - s_min) / (s_max - s_min)
        return np.zeros_like(scores, dtype=float)
    return np.asarray(model.predict_proba(X_df)[:, 1], dtype=float)


def get_iso_range(models, X_train: pd.DataFrame, stamp: float) -> tuple[float, float] | None:
    """Min/max Isolation Forest anomaly score on the training split (cached in session)."""
    if st.session_state.get("_iso_range_stamp") != stamp:
        st.session_state["_iso_range"] = compute_iso_range(models.get("isolation_forest"), X_train)
        st.session_state["_iso_range_stamp"] = stamp
    return st.session_state.get("_iso_range")


def build_queue(
    X_queue: pd.DataFrame,
    y_queue: np.ndarray,
    scores: np.ndarray,
    iso_scores: np.ndarray | None,
    threshold: float,
) -> pd.DataFrame:
    """Assemble the prioritized claim queue DataFrame."""
    queue_df = X_queue.copy()
    queue_df.insert(0, "claim_id", [f"CLM-{idx}" for idx in X_queue.index])
    queue_df.insert(1, "fraud_risk_score", np.round(scores, 4))
    queue_df.insert(2, "priority_band", [classify_risk_band(float(s), threshold) for s in scores])
    queue_df.insert(3, "flagged_for_review", (scores >= threshold).astype(int))
    if iso_scores is not None:
        queue_df.insert(4, "anomaly_index", np.round(iso_scores, 4))
    queue_df["historical_label_actual"] = y_queue
    return queue_df.sort_values("fraud_risk_score", ascending=False).reset_index(drop=True)


def render_sidebar(models, supervised_keys: list[str], stamp: float) -> tuple[str, str, int, str]:
    """Render brand, page navigation, and scoring settings in the sidebar."""
    sidebar_brand()
    pending = st.session_state.pop("_nav_goto", None)
    if pending in NAV_KEYS:
        st.session_state["nav_page"] = pending
    if st.session_state.get("nav_page") not in NAV_KEYS:
        st.session_state["nav_page"] = "overview"

    with st.sidebar.container(key="cs_nav"):
        st.markdown('<div class="cs-nav-label">Navigation</div>', unsafe_allow_html=True)
        page = st.radio(
            "Navigation",
            options=NAV_KEYS,
            format_func=lambda key: NAV_LABELS[key],
            key="nav_page",
            label_visibility="collapsed",
        )

    st.sidebar.markdown('<div class="cs-nav-label">Scoring settings</div>', unsafe_allow_html=True)
    default_idx = (
        supervised_keys.index("xgb_pos_weight") if "xgb_pos_weight" in supervised_keys else 0
    )
    selected_model_name = st.sidebar.selectbox(
        "Primary scoring model",
        options=supervised_keys,
        index=default_idx,
        format_func=model_label,
        key="setting_model",
    )
    dataset_choice = st.sidebar.radio(
        "Claim queue dataset",
        options=["Test Set (Unseen)", "Validation Set"],
        index=0,
        key="setting_dataset",
    )
    capacity_pct = st.sidebar.slider(
        "Investigators can review top (% of claims)",
        min_value=5,
        max_value=40,
        value=15,
        step=5,
        key="setting_capacity",
        help="The threshold is calibrated on validation data so about this share of claims gets flagged.",
    )
    st.sidebar.divider()
    st.sidebar.markdown(
        '<div class="cs-side-foot"><b>Human-in-the-loop.</b> Scores only rank claims for review. '
        "The system never approves, rejects, or pays a claim. An investigator makes every decision.</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        f'<div class="cs-side-meta">Audit database: {DB_PATH.name}<br>'
        f"Models updated: {pd.Timestamp(stamp, unit='s').strftime('%Y-%m-%d %H:%M')}</div>",
        unsafe_allow_html=True,
    )
    return page, selected_model_name, capacity_pct, dataset_choice


def main() -> None:
    inject_theme()

    try:
        splits, models = get_cached_resources()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.caption("Run `python -m src.train` and `python -m src.evaluate` to generate model artifacts.")
        st.stop()

    supervised_keys = [k for k in models.keys() if k != "isolation_forest"]
    if not supervised_keys:
        st.error("No supervised models found in models/. Run `python -m src.train`.")
        st.stop()

    stamp = artifact_stamp()
    page, selected_model_name, capacity_pct, dataset_choice = render_sidebar(
        models, supervised_keys, stamp
    )

    X_train: pd.DataFrame = splits["X_train"]  # type: ignore[assignment]
    X_val: pd.DataFrame = splits["X_val"]  # type: ignore[assignment]
    y_val: np.ndarray = np.asarray(splits["y_val"]).astype(int)
    X_test: pd.DataFrame = splits["X_test"]  # type: ignore[assignment]
    y_test = splits["y_test"]

    selected_model = models[selected_model_name]
    iso_model = models.get("isolation_forest")

    val_scores = get_scores_for_split(selected_model, selected_model_name, X_val)
    threshold, val_thresh_stats = select_capacity_threshold(
        y_val, val_scores, review_capacity_pct=capacity_pct / 100.0
    )

    if dataset_choice == "Test Set (Unseen)":
        X_queue, y_queue, dataset_key = X_test.copy(), np.asarray(y_test).astype(int), "test"
    else:
        X_queue, y_queue, dataset_key = X_val.copy(), y_val, "val"

    queue_scores = get_scores_for_split(selected_model, selected_model_name, X_queue)
    iso_queue_scores = None
    if iso_model is not None:
        iso_queue_scores = get_scores_for_split(iso_model, "isolation_forest", X_queue)

    queue_sorted = build_queue(X_queue, y_queue, queue_scores, iso_queue_scores, threshold)

    title, subtitle = NAV_TITLES[page]
    page_header(
        title,
        subtitle,
        pills=[
            (model_label(selected_model_name), "teal"),
            (dataset_choice, ""),
            ("Decision support only", "amber"),
        ],
    )
    if page in ("queue", "inspector", "intake", "network", "submissions"):
        advisory_banner(
            "<strong>Decision support only:</strong> Fraud scores rank claims for SIU review. "
            "The system never rejects or approves a claim automatically. Investigators make and log all decisions."
        )

    ctx = {
        "model": selected_model,
        "model_name": selected_model_name,
        "iso_model": iso_model,
        "threshold": threshold,
        "X_train": X_train,
        "X_test": X_test,
        "y_test": y_test,
        "iso_range": get_iso_range(models, X_train, stamp),
        "feature_columns": list(X_train.columns),
        "stamp": stamp,
    }

    if page == "overview":
        render_overview_page(
            queue_sorted=queue_sorted,
            threshold=threshold,
            val_recall=float(val_thresh_stats["recall"]),
            dataset_choice=dataset_choice,
            model_display=model_label(selected_model_name),
            capacity_pct=int(capacity_pct),
        )
    elif page == "queue":
        render_queue_tab(
            queue_sorted,
            threshold,
            selected_model=selected_model,
            selected_model_name=selected_model_name,
            dataset_key=dataset_key,
            stamp=stamp,
            background_df=X_queue,
        )
    elif page == "inspector":
        render_inspector_tab(
            queue_sorted=queue_sorted,
            X_queue=X_queue,
            selected_model=selected_model,
            selected_model_name=selected_model_name,
            threshold=threshold,
            dataset_key=dataset_key,
            stamp=stamp,
            feature_columns=list(X_queue.columns),
        )
    elif page == "intake":
        render_intake_tab(ctx)
    elif page == "evidence":
        render_evidence_tab()
    elif page == "network":
        try:
            submitted_df = fetch_submitted_claims()
        except Exception:
            submitted_df = pd.DataFrame()
        render_network_tab(queue_sorted, submitted_df, stamp=stamp)
    elif page == "evaluation":
        render_evaluation_tab(
            selected_model_name=selected_model_name,
            capacity_pct=float(capacity_pct),
            stamp=stamp,
        )
    elif page == "submissions":
        render_submissions_tab(
            models=models,
            feature_columns=list(X_train.columns),
            X_train=X_train,
        )
    elif page == "decisions":
        render_decisions_tab()


if __name__ == "__main__":
    main()
