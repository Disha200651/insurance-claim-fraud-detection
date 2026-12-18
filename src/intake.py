"""Live claim intake: presets, scoring, priority bands and what-if helpers."""
from __future__ import annotations

from datetime import datetime
import secrets
from typing import Any

import numpy as np
import pandas as pd

from src.config import MODEL_DROP_COLS
from src.train import get_anomaly_scores

CLAIM_FORM_COLUMNS = None  # Form columns are derived from the training split.


def claim_feature_columns(df: pd.DataFrame) -> list[str]:
    """Feature columns used by the model (IDs already excluded from splits)."""
    return [c for c in df.columns if c not in MODEL_DROP_COLS]


def generate_claim_ref() -> str:
    """Create a short unique reference for a submitted claim."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"SUB-{stamp}-{secrets.token_hex(2).upper()}"


def classify_risk_band(score: float, threshold: float) -> str:
    """Map a risk score to a triage band relative to the decision threshold."""
    if score >= threshold:
        return "High Priority Review"
    if score >= max(0.15, threshold * 0.65):
        return "Moderate"
    return "Routine"


def score_claim(
    model: object,
    iso_model: object | None,
    claim_df: pd.DataFrame,
    threshold: float,
    iso_range: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Score one claim with the supervised model and Isolation Forest."""
    risk_score = float(model.predict_proba(claim_df)[:, 1][0])  # type: ignore[attr-defined]

    anomaly_index: float | None = None
    if iso_model is not None:
        raw = float(get_anomaly_scores(iso_model, claim_df)[0])  # type: ignore[arg-type]
        lo, hi = iso_range if iso_range else (raw, raw)
        if hi > lo:
            anomaly_index = float(np.clip((raw - lo) / (hi - lo), 0.0, 1.0))
        else:
            anomaly_index = 0.5

    band = classify_risk_band(risk_score, threshold)
    return {
        "risk_score": risk_score,
        "anomaly_index": anomaly_index,
        "priority_band": band,
        "flagged": int(risk_score >= threshold),
    }


def compute_iso_range(iso_model: object | None, X_reference: pd.DataFrame) -> tuple[float, float] | None:
    """Min/max anomaly score on the reference split for stable normalization."""
    if iso_model is None or len(X_reference) == 0:
        return None
    raw = get_anomaly_scores(iso_model, X_reference)  # type: ignore[arg-type]
    return float(np.min(raw)), float(np.max(raw))


def build_default_claim(X_reference: pd.DataFrame) -> dict[str, Any]:
    """Build a neutral claim from the most common / median values."""
    claim: dict[str, Any] = {}
    for col in claim_feature_columns(X_reference):
        series = X_reference[col]
        if pd.api.types.is_numeric_dtype(series):
            median = series.median()
            claim[col] = float(median) if pd.notna(median) else np.nan
        else:
            mode = series.mode(dropna=True)
            claim[col] = mode.iloc[0] if not mode.empty else ""
    return claim


def _row_to_claim(row: pd.Series, columns: list[str]) -> dict[str, Any]:
    return {col: row[col] for col in columns if col in row.index}


def build_sample_presets(
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    model: object,
    iso_model: object | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Build realistic presets from the hold-out test set:
      - High-Risk Pattern: a confirmed fraud claim the model scores highest.
      - Routine Claim: a legitimate claim with the lowest risk score.
      - Edge Case: a claim with a missing driver age and high anomaly score.
    """
    columns = claim_feature_columns(X_test)
    default = build_default_claim(X_test)
    y_arr = np.asarray(y_test).astype(int)
    scores = np.asarray(model.predict_proba(X_test)[:, 1], dtype=float)  # type: ignore[attr-defined]

    presets: dict[str, dict[str, Any]] = {}

    fraud_idx = np.where(y_arr == 1)[0]
    if len(fraud_idx) > 0:
        best = fraud_idx[int(np.argmax(scores[fraud_idx]))]
        presets["High-Risk Pattern"] = _row_to_claim(X_test.iloc[best], columns)
    else:
        presets["High-Risk Pattern"] = default.copy()

    legit_idx = np.where(y_arr == 0)[0]
    if len(legit_idx) > 0:
        calm = legit_idx[int(np.argmin(scores[legit_idx]))]
        presets["Routine Claim"] = _row_to_claim(X_test.iloc[calm], columns)
    else:
        presets["Routine Claim"] = default.copy()

    edge_claim = default.copy()
    if "Age" in X_test.columns:
        missing_age = X_test[X_test["Age"].isna()]
        if len(missing_age) > 0:
            if iso_model is not None:
                try:
                    iso_scores = get_anomaly_scores(iso_model, missing_age)  # type: ignore[arg-type]
                    pick = missing_age.index[int(np.argmax(iso_scores))]
                    edge_claim = _row_to_claim(X_test.loc[pick], columns)
                except Exception:
                    edge_claim = _row_to_claim(missing_age.iloc[0], columns)
            else:
                edge_claim = _row_to_claim(missing_age.iloc[0], columns)
        else:
            edge_claim["Age"] = np.nan
    presets["Edge Case"] = edge_claim

    return presets


def build_claim_frame(
    claim: dict[str, Any],
    feature_columns: list[str],
) -> pd.DataFrame:
    """Align a claim dictionary to the exact model feature order."""
    return pd.DataFrame([{col: claim.get(col, np.nan) for col in feature_columns}])
