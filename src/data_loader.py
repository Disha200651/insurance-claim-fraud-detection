from pathlib import Path
import numpy as np
import pandas as pd

from src.config import DROP_COLS, OPERATIONAL_COLS, RAW_DATA_PATH, TARGET_COL


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load fraud_oracle.csv and verify expected columns exist."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place fraud_oracle.csv in data/raw/."
        )
    df = pd.read_csv(path)
    df.columns = [col.strip() for col in df.columns]
    return df


def audit_placeholders(df: pd.DataFrame) -> dict[str, int]:
    """Count explicit NaNs, '?' strings, and Age == 0 placeholders."""
    summary: dict[str, int] = {
        "total_rows": len(df),
        "total_cols": len(df.columns),
        "explicit_na_cells": int(df.isna().sum().sum()),
        "question_mark_cells": int((df.astype(str) == "?").sum().sum()),
        "age_zero_rows": int((df["Age"] == 0).sum()) if "Age" in df.columns else 0,
        "duplicate_rows": int(df.duplicated().sum()),
    }
    return summary


def clean_initial_data(df: pd.DataFrame, drop_id: bool = True) -> pd.DataFrame:
    """
    Perform non-leaking initial cleaning:
    - Strip whitespace from string columns
    - Replace '?' and blank strings with np.nan
    - Replace Age == 0 with np.nan (imputed later on train split only)
    - Drop unique identifier columns such as PolicyNumber
    """
    cleaned = df.copy()

    # Standardize string columns
    obj_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        cleaned[col] = (
            cleaned[col]
            .astype(str)
            .str.strip()
            .replace({"?": np.nan, "nan": np.nan, "None": np.nan, "": np.nan})
        )

    # Treat Age == 0 as missing rather than a newborn driver
    if "Age" in cleaned.columns:
        cleaned["Age"] = pd.to_numeric(cleaned["Age"], errors="coerce")
        cleaned.loc[cleaned["Age"] <= 0, "Age"] = np.nan

    # Ensure target is clean integer 0/1 if present
    if TARGET_COL in cleaned.columns:
        cleaned[TARGET_COL] = pd.to_numeric(cleaned[TARGET_COL], errors="coerce").astype(
            "Int64"
        )
        cleaned = cleaned.dropna(subset=[TARGET_COL]).copy()
        cleaned[TARGET_COL] = cleaned[TARGET_COL].astype(int)

    if drop_id:
        cols_to_drop = [c for c in DROP_COLS if c in cleaned.columns]
        cleaned = cleaned.drop(columns=cols_to_drop)

    return cleaned.reset_index(drop=True)


def build_rep_audit(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Operational / Rep ID Audit. Summarize fraud rates by representative ID.

    RepNumber is an internal identifier and is excluded from default fraud
    modeling (see src/config.py MODEL_DROP_COLS) to avoid ID leakage. This
    table is for operational review only and is not a model risk driver.
    """
    rep_col = OPERATIONAL_COLS[0]
    if rep_col not in raw_df.columns or TARGET_COL not in raw_df.columns:
        return pd.DataFrame(
            columns=[rep_col, "total_claims", "fraud_claims", "fraud_rate", "avg_deductible"]
        )

    working = raw_df.copy()
    working[rep_col] = pd.to_numeric(working[rep_col], errors="coerce")
    working[TARGET_COL] = pd.to_numeric(working[TARGET_COL], errors="coerce")
    deductible_col = "Deductible" if "Deductible" in working.columns else None

    grouped = working.groupby(rep_col, dropna=True)
    audit = pd.DataFrame(
        {
            "total_claims": grouped.size(),
            "fraud_claims": grouped[TARGET_COL].sum(),
        }
    )
    audit["fraud_rate"] = audit["fraud_claims"] / audit["total_claims"].clip(lower=1)
    if deductible_col:
        audit["avg_deductible"] = grouped[deductible_col].mean()
    else:
        audit["avg_deductible"] = np.nan

    audit = audit.reset_index()
    audit[rep_col] = audit[rep_col].astype("Int64")
    audit = audit.sort_values("fraud_rate", ascending=False).reset_index(drop=True)
    return audit


if __name__ == "__main__":
    raw_df = load_raw_data()
    print("Raw shape:", raw_df.shape)
    print("Audit summary:", audit_placeholders(raw_df))

    clean_df = clean_initial_data(raw_df)
    print("Cleaned shape:", clean_df.shape)
    if TARGET_COL in clean_df.columns:
        print("Target distribution:\n", clean_df[TARGET_COL].value_counts(dropna=False))