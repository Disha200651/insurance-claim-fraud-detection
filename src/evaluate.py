"""Model evaluation: PR curves, calibration, fairness audit and threshold tuning."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from src.config import FAIRNESS_COLS, MODELS_DIR, PROCESSED_DIR
from src.train import get_anomaly_scores


def load_saved_splits(processed_dir: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame | pd.Series]:
    """Load saved train/val/test splits from parquet or csv fallback."""
    splits: dict[str, pd.DataFrame | pd.Series] = {}
    for name in ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]:
        pq_path = processed_dir / f"{name}.parquet"
        csv_path = processed_dir / f"{name}.csv"
        if pq_path.exists():
            df = pd.read_parquet(pq_path)
        elif csv_path.exists():
            df = pd.read_csv(csv_path, index_col=0)
        else:
            raise FileNotFoundError(
                f"Split artifact '{name}' not found in {processed_dir}. Run python -m src.train first."
            )

        if name.startswith("y_"):
            splits[name] = df.iloc[:, 0].astype(int)
        else:
            splits[name] = df
    return splits


def load_trained_models(models_dir: Path = MODELS_DIR) -> dict[str, object]:
    """Load all serialized models from models/."""
    models: dict[str, object] = {}
    for path in sorted(models_dir.glob("*.joblib")):
        models[path.stem] = joblib.load(path)
    if not models:
        raise FileNotFoundError(f"No .joblib models found in {models_dir}.")
    return models


def select_capacity_threshold(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    review_capacity_pct: float = 0.10,
) -> tuple[float, dict[str, float]]:
    """
    Choose a decision threshold on validation data so roughly
    `review_capacity_pct` (e.g. 0.10 = top 10%) of claims are flagged.
    """
    if not (0.0 < review_capacity_pct < 1.0):
        raise ValueError("review_capacity_pct must be strictly between 0 and 1.")

    y_true_arr = np.asarray(y_true).astype(int)
    scores_arr = np.asarray(y_scores, dtype=float)

    threshold = float(np.quantile(scores_arr, 1.0 - review_capacity_pct))
    preds = (scores_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, preds, labels=[0, 1]).ravel()
    precision = float(precision_score(y_true_arr, preds, zero_division=0))
    recall = float(recall_score(y_true_arr, preds, zero_division=0))
    f1 = float(f1_score(y_true_arr, preds, zero_division=0))
    flagged_rate = float(preds.mean())
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    stats = {
        "threshold": threshold,
        "flagged_rate": flagged_rate,
        "flagged_count": int(preds.sum()),
        "total_claims": int(len(preds)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fpr,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }
    return threshold, stats


def evaluate_model_at_threshold(
    model_name: str,
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    """Compute PR-AUC, thresholded precision/recall/F1, and confusion matrix."""
    y_true_arr = np.asarray(y_true).astype(int)
    scores_arr = np.asarray(y_scores, dtype=float)
    preds = (scores_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, preds, labels=[0, 1]).ravel()
    pr_auc = float(average_precision_score(y_true_arr, scores_arr))
    precision = float(precision_score(y_true_arr, preds, zero_division=0))
    recall = float(recall_score(y_true_arr, preds, zero_division=0))
    f1 = float(f1_score(y_true_arr, preds, zero_division=0))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "model": model_name,
        "threshold": float(threshold),
        "pr_auc": pr_auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fpr,
        "flagged_rate": float(preds.mean()),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def compute_pr_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    max_points: int = 120,
) -> dict[str, Any]:
    """Precision-recall curve points (downsampled for compact storage)."""
    y_true_arr = np.asarray(y_true).astype(int)
    scores_arr = np.asarray(y_scores, dtype=float)
    precision, recall, _ = precision_recall_curve(y_true_arr, scores_arr)
    ap = float(average_precision_score(y_true_arr, scores_arr))

    if len(precision) > max_points:
        idx = np.unique(np.linspace(0, len(precision) - 1, max_points).astype(int))
    else:
        idx = np.arange(len(precision))

    return {
        "pr_auc": ap,
        "precision": np.round(precision[idx], 4).tolist(),
        "recall": np.round(recall[idx], 4).tolist(),
        "prevalence": float(y_true_arr.mean()) if len(y_true_arr) else 0.0,
    }


def compute_calibration(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """
    Reliability curve (predicted probability vs observed fraud rate) and
    Brier score for probability-producing models.
    """
    y_true_arr = np.asarray(y_true).astype(float)
    scores_arr = np.clip(np.asarray(y_scores, dtype=float), 0.0, 1.0)

    order = np.argsort(scores_arr, kind="mergesort")
    sorted_idx = np.array_split(order, n_bins)

    bins: list[dict[str, float]] = []
    ece = 0.0
    n_total = max(len(scores_arr), 1)
    for idx_group in sorted_idx:
        if len(idx_group) == 0:
            continue
        mean_pred = float(scores_arr[idx_group].mean())
        frac_pos = float(y_true_arr[idx_group].mean())
        count = int(len(idx_group))
        ece += (count / n_total) * abs(frac_pos - mean_pred)
        bins.append(
            {
                "mean_predicted": round(mean_pred, 4),
                "fraction_positive": round(frac_pos, 4),
                "count": count,
            }
        )

    return {
        "brier_score": float(brier_score_loss(y_true_arr, scores_arr)),
        "expected_calibration_error": float(ece),
        "bins": bins,
    }


def compute_fairness_audit(
    X_df: pd.DataFrame,
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float,
    fairness_cols: list[str] = FAIRNESS_COLS,
) -> pd.DataFrame:
    """
    Evaluate FPR, FNR, Precision, Recall, and Flag Rate across demographic
    slices (AgeOfPolicyHolder, Sex, MaritalStatus).
    """
    y_true_arr = np.asarray(y_true).astype(int)
    preds = (np.asarray(y_scores, dtype=float) >= threshold).astype(int)

    rows: list[dict[str, object]] = []
    for col in fairness_cols:
        if col not in X_df.columns:
            continue
        groups = X_df[col].fillna("Missing").astype(str)
        for grp in sorted(groups.unique()):
            mask = (groups == grp).to_numpy()
            n_total = int(mask.sum())
            if n_total == 0:
                continue

            g_y = y_true_arr[mask]
            g_pred = preds[mask]
            tn, fp, fn, tp = confusion_matrix(g_y, g_pred, labels=[0, 1]).ravel()

            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else np.nan
            fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else np.nan
            precision = float(precision_score(g_y, g_pred, zero_division=0))
            recall = float(recall_score(g_y, g_pred, zero_division=0))

            rows.append(
                {
                    "attribute": col,
                    "group": grp,
                    "n_claims": n_total,
                    "n_actual_fraud": int(g_y.sum()),
                    "n_flagged": int(g_pred.sum()),
                    "flagged_rate": float(g_pred.mean()),
                    "false_positive_rate": fpr,
                    "false_negative_rate": fnr,
                    "precision": precision,
                    "recall": recall,
                }
            )

    return pd.DataFrame(rows)


def compute_fairness_summary(fairness_df: pd.DataFrame) -> pd.DataFrame:
    """Max/min disparity gaps per protected attribute (FPR, FNR, flag rate)."""
    if fairness_df.empty:
        return pd.DataFrame(
            columns=[
                "attribute",
                "groups",
                "max_fpr",
                "min_fpr",
                "fpr_gap",
                "highest_fpr_group",
                "max_fnr",
                "min_fnr",
                "fnr_gap",
                "flag_rate_gap",
            ]
        )

    rows: list[dict[str, object]] = []
    for attr, part in fairness_df.groupby("attribute", sort=False):
        fpr_part = part.dropna(subset=["false_positive_rate"])
        fnr_part = part.dropna(subset=["false_negative_rate"])
        if fpr_part.empty:
            max_row = part.iloc[0]
            max_fpr = min_fpr = fpr_gap = np.nan
            top_group = "N/A"
        else:
            max_row = fpr_part.loc[fpr_part["false_positive_rate"].idxmax()]
            max_fpr = float(fpr_part["false_positive_rate"].max())
            min_fpr = float(fpr_part["false_positive_rate"].min())
            fpr_gap = max_fpr - min_fpr
            top_group = str(max_row["group"])
        max_fnr = float(fnr_part["false_negative_rate"].max()) if not fnr_part.empty else np.nan
        min_fnr = float(fnr_part["false_negative_rate"].min()) if not fnr_part.empty else np.nan
        rows.append(
            {
                "attribute": attr,
                "groups": int(part["group"].nunique()),
                "max_fpr": max_fpr,
                "min_fpr": min_fpr,
                "fpr_gap": fpr_gap,
                "highest_fpr_group": top_group,
                "max_fnr": max_fnr,
                "min_fnr": min_fnr,
                "fnr_gap": (max_fnr - min_fnr) if not np.isnan(max_fnr) else np.nan,
                "flag_rate_gap": float(
                    part["flagged_rate"].max() - part["flagged_rate"].min()
                ),
            }
        )
    return pd.DataFrame(rows)


def get_model_scores(model: object, model_name: str, X_df: pd.DataFrame) -> np.ndarray:
    """Score a split with a supervised model (probability) or Isolation Forest."""
    if model_name == "isolation_forest":
        return get_anomaly_scores(model, X_df)  # type: ignore[arg-type]
    return np.asarray(model.predict_proba(X_df)[:, 1], dtype=float)  # type: ignore[attr-defined]


def run_evaluation(
    review_capacity_pct: float = 0.15,
    models_dir: Path = MODELS_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, object]:
    """
    Run full validation threshold selection, test-set evaluation, PR and
    calibration curves, and fairness audit across all trained models.
    """
    splits = load_saved_splits(processed_dir)
    X_val: pd.DataFrame = splits["X_val"]  # type: ignore[assignment]
    y_val: np.ndarray = splits["y_val"].to_numpy()  # type: ignore[union-attr]
    X_test: pd.DataFrame = splits["X_test"]  # type: ignore[assignment]
    y_test: np.ndarray = splits["y_test"].to_numpy()  # type: ignore[union-attr]

    models = load_trained_models(models_dir)

    val_rows: list[dict[str, object]] = []
    test_rows: list[dict[str, object]] = []
    thresholds: dict[str, float] = {}
    pr_curves: dict[str, dict[str, Any]] = {}
    calibration_curves: dict[str, dict[str, Any]] = {}
    brier_scores: dict[str, float] = {}

    for name, model in models.items():
        val_scores = get_model_scores(model, name, X_val)
        test_scores = get_model_scores(model, name, X_test)

        thresh, _ = select_capacity_threshold(
            y_val, val_scores, review_capacity_pct=review_capacity_pct
        )
        thresholds[name] = thresh

        val_rows.append(evaluate_model_at_threshold(name, y_val, val_scores, thresh))
        test_rows.append(evaluate_model_at_threshold(name, y_test, test_scores, thresh))

        pr_curves[name] = compute_pr_curve(y_test, test_scores)
        if name != "isolation_forest":
            cal = compute_calibration(y_test, test_scores)
            calibration_curves[name] = cal
            brier_scores[name] = cal["brier_score"]

    val_df = pd.DataFrame(val_rows).sort_values("pr_auc", ascending=False)
    test_df = pd.DataFrame(test_rows).sort_values("pr_auc", ascending=False)

    primary_model_name = (
        "xgb_pos_weight" if "xgb_pos_weight" in models else next(iter(models.keys()))
    )
    primary_model = models[primary_model_name]
    primary_test_scores = get_model_scores(primary_model, primary_model_name, X_test)

    fairness_df = compute_fairness_audit(
        X_df=X_test,
        y_true=y_test,
        y_scores=primary_test_scores,
        threshold=thresholds[primary_model_name],
    )
    fairness_summary = compute_fairness_summary(fairness_df)

    models_dir.mkdir(parents=True, exist_ok=True)
    report_payload = {
        "review_capacity_pct": review_capacity_pct,
        "thresholds": thresholds,
        "validation_metrics": val_df.to_dict(orient="records"),
        "test_metrics": test_df.to_dict(orient="records"),
        "pr_curves": pr_curves,
        "calibration_curves": calibration_curves,
        "brier_scores": brier_scores,
        "fairness_audit_model": primary_model_name,
        "fairness_audit": fairness_df.to_dict(orient="records"),
        "fairness_summary": fairness_summary.to_dict(orient="records"),
    }
    (models_dir / "evaluation_report.json").write_text(
        json.dumps(report_payload, indent=2), encoding="utf-8"
    )

    return {
        "val_metrics": val_df,
        "test_metrics": test_df,
        "fairness_audit": fairness_df,
        "fairness_summary": fairness_summary,
        "thresholds": thresholds,
        "pr_curves": pr_curves,
        "calibration_curves": calibration_curves,
        "brier_scores": brier_scores,
    }


if __name__ == "__main__":
    results = run_evaluation(review_capacity_pct=0.15)
    print("\n--- Validation Metrics (Threshold chosen at 15% review capacity) ---")
    print(
        results["val_metrics"][
            ["model", "pr_auc", "precision", "recall", "f1", "false_positive_rate", "tp", "fp", "fn", "tn"]
        ].to_string(index=False)
    )

    print("\n--- Test Metrics (Using validation-selected thresholds) ---")
    print(
        results["test_metrics"][
            ["model", "pr_auc", "precision", "recall", "f1", "false_positive_rate", "tp", "fp", "fn", "tn"]
        ].to_string(index=False)
    )

    print("\n--- Brier Scores (Lower is better) ---")
    for name, score in results["brier_scores"].items():
        print(f"{name:24s} {score:.4f}")

    print("\n--- Fairness / False Positive Rate Audit (Test Set) ---")
    print(results["fairness_audit"].to_string(index=False))

    print("\n--- Fairness Disparity Gaps ---")
    print(results["fairness_summary"].to_string(index=False))
