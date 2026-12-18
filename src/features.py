from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import (
    MODEL_DROP_COLS,
    ORDINAL_MAPPINGS,
    RANDOM_STATE,
    TARGET_COL,
    TEST_RATIO,
    VAL_RATIO,
)


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create interpretable domain risk indicators from existing columns
    without fabricating or inventing external data.
    """
    out = df.copy()

    # Flag claims lacking both a police report and a witness
    if {"PoliceReportFiled", "WitnessPresent"}.issubset(out.columns):
        no_police = out["PoliceReportFiled"].astype(str).str.lower() == "no"
        no_witness = out["WitnessPresent"].astype(str).str.lower() == "no"
        out["no_police_or_witness"] = (no_police & no_witness).astype(int)

    # Flag recent address change around claim time
    if "AddressChange_Claim" in out.columns:
        addr_str = out["AddressChange_Claim"].astype(str).str.lower()
        has_addr_change = (
            addr_str.notna()
            & (~addr_str.isin(["no change", "nan", "none", ""]))
        )
        out["recent_address_change"] = has_addr_change.astype(int)

    # Flag repeat claim history (2 or more past claims)
    if "PastNumberOfClaims" in out.columns:
        past_map = ORDINAL_MAPPINGS.get("PastNumberOfClaims", {})
        past_num = out["PastNumberOfClaims"].map(past_map)
        past_num = pd.to_numeric(past_num, errors="coerce").fillna(0)
        out["repeat_claimant_flag"] = (past_num >= 2).astype(int)

    return out


def split_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    val_size: float = VAL_RATIO,
    test_size: float = TEST_RATIO,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Create stratified train, validation, and test splits BEFORE fitting
    any encoder, scaler, or resampler to prevent data leakage.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    # Exclude operational IDs (PolicyNumber, RepNumber) from model features so
    # internal identifiers cannot leak or become misleading drivers.
    id_cols = [c for c in MODEL_DROP_COLS if c in df.columns and c != target_col]
    X = df.drop(columns=[target_col, *id_cols]).copy()
    y = df[target_col].astype(int).copy()

    temp_size = val_size + test_size
    if not np.isclose(temp_size, 0.30) and (temp_size <= 0 or temp_size >= 1):
        raise ValueError("Validation + test split ratio must be strictly between 0 and 1.")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=temp_size,
        stratify=y,
        random_state=random_state,
    )

    relative_test_size = test_size / temp_size
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_size,
        stratify=y_temp,
        random_state=random_state,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def resolve_feature_groups(
    X: pd.DataFrame,
) -> tuple[list[str], list[list[str]], list[str], list[str]]:
    """
    Detect which configured ordinal, nominal, and numeric columns are present
    in X and build explicit category ordering for OrdinalEncoder.
    """
    ordinal_cols: list[str] = []
    ordinal_categories: list[list[str]] = []

    for col, mapping in ORDINAL_MAPPINGS.items():
        if col in X.columns:
            # Sort categories by their assigned rank integer
            ordered_cats = [
                k for k, _ in sorted(mapping.items(), key=lambda item: item[1])
            ]
            ordinal_cols.append(col)
            ordinal_categories.append(ordered_cats)

    assigned = set(ordinal_cols)
    numeric_cols = [
        col
        for col in X.select_dtypes(include=[np.number]).columns
        if col not in assigned
    ]
    nominal_cols = [
        col
        for col in X.columns
        if col not in assigned and col not in numeric_cols
    ]

    return numeric_cols, ordinal_cols, ordinal_categories, nominal_cols


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """
    Build a leak-free ColumnTransformer for numeric, ordinal, and nominal features.
    """
    numeric_cols, ordinal_cols, ordinal_categories, nominal_cols = resolve_feature_groups(
        X_train
    )

    transformers = []

    if numeric_cols:
        numeric_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_pipe, numeric_cols))

    if ordinal_cols:
        ordinal_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "ordinal",
                    OrdinalEncoder(
                        categories=ordinal_categories,
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-1,
                    ),
                ),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("ord", ordinal_pipe, ordinal_cols))

    if nominal_cols:
        nominal_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("nom", nominal_pipe, nominal_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_smote_pipeline(
    estimator,
    X_train: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> ImbPipeline:
    """
    Wrap preprocessing + SMOTE + estimator inside an imbalanced-learn Pipeline
    so SMOTE only resamples training data and never leaks into validation/test.
    """
    preprocessor = build_preprocessor(X_train)
    smote = SMOTE(random_state=random_state)

    return ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("smote", smote),
            ("model", estimator),
        ]
    )


if __name__ == "__main__":
    from src.data_loader import clean_initial_data, load_raw_data

    raw = load_raw_data()
    clean = clean_initial_data(raw)
    featured = add_domain_features(clean)

    X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(featured)
    prep = build_preprocessor(X_tr)
    X_tr_proc = prep.fit_transform(X_tr)
    X_va_proc = prep.transform(X_va)

    print("Train shape:", X_tr.shape, "Fraud rate:", round(y_tr.mean(), 4))
    print("Val shape:  ", X_va.shape, "Fraud rate:", round(y_va.mean(), 4))
    print("Test shape: ", X_te.shape, "Fraud rate:", round(y_te.mean(), 4))
    print("Processed train matrix:", X_tr_proc.shape)
    print("Processed val matrix:  ", X_va_proc.shape)