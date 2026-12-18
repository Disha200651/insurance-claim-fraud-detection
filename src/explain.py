"""SHAP explanations with clean, one-hot-aware feature descriptions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.labels import describe_feature_value, format_feature_label, parse_feature_name


def get_raw_feature_names(preprocessor, input_df: pd.DataFrame) -> list[str]:
    """Return transformed feature names (with transformer prefix when available)."""
    try:
        return [str(n) for n in preprocessor.get_feature_names_out()]
    except Exception:
        n_cols = preprocessor.transform(input_df.iloc[:1]).shape[1]
        return [f"feature_{i}" for i in range(n_cols)]


def get_feature_names_safe(preprocessor, input_df: pd.DataFrame) -> list[str]:
    """Return readable feature names without ColumnTransformer prefixes."""
    names = get_raw_feature_names(preprocessor, input_df)
    cleaned: list[str] = []
    for name in names:
        parts = name.split("__", 1)
        cleaned.append(parts[1] if len(parts) == 2 else name)
    return cleaned


def _positive_class_shap(shap_values, n_features: int) -> tuple[np.ndarray, float]:
    """
    Normalize SHAP output across SHAP versions and binary/multiclass estimators
    into a 2D array (n_samples, n_features) for the Fraud class and a base value.
    """
    if hasattr(shap_values, "values"):
        vals = np.asarray(shap_values.values)
        base = getattr(shap_values, "base_values", 0.0)
    else:
        vals = np.asarray(shap_values)
        base = 0.0

    if vals.ndim == 3:
        vals = vals[:, :, 1] if vals.shape[2] > 1 else vals[:, :, 0]
    elif vals.ndim == 1:
        vals = vals.reshape(1, -1)

    base_arr = np.asarray(base, dtype=float)
    if base_arr.ndim == 0:
        base_val = float(base_arr)
    else:
        flat = base_arr.reshape(-1)
        base_val = float(flat[1] if flat.size > 1 else flat[0])

    return np.asarray(vals[:, :n_features], dtype=float), base_val


def build_explainer(pipeline: Pipeline, background_proc: np.ndarray | None = None):
    """Create a SHAP explainer suited to the pipeline's final estimator."""
    estimator = pipeline.named_steps["model"]
    estimator_name = estimator.__class__.__name__.lower()
    if any(k in estimator_name for k in ("xgb", "forest", "tree", "gbm", "boost", "hist")):
        return shap.TreeExplainer(estimator), estimator
    masker = background_proc
    return shap.LinearExplainer(estimator, masker), estimator


def _shap_matrix(
    pipeline: Pipeline,
    X_proc: np.ndarray,
    background_proc: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Return positive-class SHAP matrix for already-preprocessed rows."""
    if background_proc is None:
        background_proc = np.zeros((1, X_proc.shape[1]))
    explainer, _ = build_explainer(pipeline, background_proc)
    raw = explainer(X_proc)
    return _positive_class_shap(raw, X_proc.shape[1])


def explain_single_claim(
    pipeline: Pipeline,
    claim_row: pd.DataFrame,
    background_df: pd.DataFrame | None = None,
    top_k: int = 8,
) -> dict[str, object]:
    """
    Compute top positive (risk-increasing) and negative (risk-reducing) SHAP
    drivers for a single claim row (1-row DataFrame).

    One-hot features are described with the claim's actual value and an
    explicit Active (Yes/No) flag so a category never reads from another column.
    """
    if len(claim_row) != 1:
        raise ValueError("claim_row must contain exactly one claim record.")

    preprocessor = pipeline.named_steps["preprocessor"]
    X_claim_proc = preprocessor.transform(claim_row)
    raw_names = get_raw_feature_names(preprocessor, claim_row)
    n_features = X_claim_proc.shape[1]

    background_proc = None
    if background_df is not None and len(background_df) > 0:
        bg_sample = background_df.sample(
            n=min(100, len(background_df)), random_state=42
        )
        background_proc = preprocessor.transform(bg_sample)

    shap_vals, base_value = _shap_matrix(pipeline, X_claim_proc, background_proc)
    shap_vec = shap_vals[0]

    original_record = claim_row.iloc[0].to_dict()
    known_columns = list(claim_row.columns)

    rows: list[dict[str, object]] = []
    for idx, raw_feat in enumerate(raw_names):
        parsed = parse_feature_name(raw_feat, known_columns)
        described = describe_feature_value(parsed, original_record)
        impact = float(shap_vec[idx])
        rows.append(
            {
                "feature": parsed["raw"],
                "display_feature": described["display_feature"],
                "column": described["column"],
                "category": described["category"] if described["category"] is not None else "",
                "claim_value": described["claim_value"],
                "is_active": described["is_active"],
                "shap_value": impact,
                "abs_impact": abs(impact),
                "direction": "Increases Risk" if impact > 0 else "Reduces Risk",
            }
        )

    drivers_df = pd.DataFrame(rows).sort_values("abs_impact", ascending=False)
    top_drivers = drivers_df.head(top_k).drop(columns=["abs_impact"]).reset_index(drop=True)
    top_risk_factors = (
        drivers_df[drivers_df["shap_value"] > 0]
        .sort_values("shap_value", ascending=False)
        .head(5)
        .drop(columns=["abs_impact"])
        .reset_index(drop=True)
    )

    return {
        "base_value": base_value,
        "top_drivers": top_drivers.to_dict(orient="records"),
        "top_risk_factors": top_risk_factors.to_dict(orient="records"),
    }


def explain_batch_risk_factors(
    pipeline: Pipeline,
    claims_df: pd.DataFrame,
    background_df: pd.DataFrame | None = None,
    top_k: int = 3,
) -> list[list[dict[str, object]]]:
    """
    Return the top risk-increasing, active SHAP reasons for each claim row.

    The SHAP values are computed once for the whole batch, so a list of claims
    can be explained without rebuilding the explainer for every row.
    """
    if len(claims_df) == 0:
        return []

    preprocessor = pipeline.named_steps["preprocessor"]
    X_proc = preprocessor.transform(claims_df)
    raw_names = get_raw_feature_names(preprocessor, claims_df)
    known_columns = list(claims_df.columns)

    background_proc = None
    if background_df is not None and len(background_df) > 0:
        bg_sample = background_df.sample(
            n=min(100, len(background_df)), random_state=42
        )
        background_proc = preprocessor.transform(bg_sample)

    shap_vals, _ = _shap_matrix(pipeline, X_proc, background_proc)
    parsed_names = [parse_feature_name(raw, known_columns) for raw in raw_names]

    results: list[list[dict[str, object]]] = []
    for i in range(len(claims_df)):
        record = claims_df.iloc[i].to_dict()
        shap_row = shap_vals[i]
        drivers: list[dict[str, object]] = []
        for j, parsed in enumerate(parsed_names):
            impact = float(shap_row[j])
            if impact <= 1e-9:
                continue
            described = describe_feature_value(parsed, record)
            if described["is_active"] == "No":
                continue
            drivers.append(
                {
                    "display_feature": described["display_feature"],
                    "column": described["column"],
                    "category": described["category"],
                    "claim_value": described["claim_value"],
                    "is_active": described["is_active"],
                    "shap_value": impact,
                }
            )
        drivers.sort(key=lambda d: float(d["shap_value"]), reverse=True)
        results.append(drivers[:top_k])
    return results


def get_global_feature_importance(
    pipeline: Pipeline,
    sample_df: pd.DataFrame,
    max_rows: int = 300,
    top_n: int = 12,
) -> pd.DataFrame:
    """Compute mean(|SHAP|) across a sample of claims with clean labels."""
    if len(sample_df) == 0:
        return pd.DataFrame(columns=["feature", "label", "mean_abs_shap"])

    subset = sample_df.sample(n=min(max_rows, len(sample_df)), random_state=42)
    preprocessor = pipeline.named_steps["preprocessor"]
    X_proc = preprocessor.transform(subset)
    raw_names = get_raw_feature_names(preprocessor, subset)
    known_columns = list(subset.columns)

    shap_vals, _ = _shap_matrix(pipeline, X_proc)
    mean_abs = np.mean(np.abs(shap_vals), axis=0)

    labels: list[str] = []
    for raw_feat in raw_names:
        parsed = parse_feature_name(raw_feat, known_columns)
        labels.append(format_feature_label(parsed["column"], parsed["category"]))

    imp_df = (
        pd.DataFrame({"feature": raw_names, "label": labels, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return imp_df


if __name__ == "__main__":
    import joblib
    from src.config import MODELS_DIR
    from src.evaluate import load_saved_splits

    splits = load_saved_splits()
    X_test: pd.DataFrame = splits["X_test"]  # type: ignore[assignment]
    pipe = joblib.load(MODELS_DIR / "xgb_pos_weight.joblib")

    explanation = explain_single_claim(pipe, X_test.iloc[[0]], top_k=6)
    print("Base value:", round(float(explanation["base_value"]), 4))
    print(pd.DataFrame(explanation["top_drivers"]).to_string(index=False))
