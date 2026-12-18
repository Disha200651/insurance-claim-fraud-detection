import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE
from src.data_loader import clean_initial_data, load_raw_data
from src.features import (
    add_domain_features,
    build_preprocessor,
    build_smote_pipeline,
    split_data,
)


def compute_pos_weight(y_train: pd.Series) -> float:
    """Compute negative-to-positive ratio from y_train for XGBoost."""
    neg_count = int((y_train == 0).sum())
    pos_count = max(int((y_train == 1).sum()), 1)
    return neg_count / pos_count


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, object], object]:
    """
    Train Logistic Regression, Random Forest, and XGBoost under both
    class-weight/scale_pos_weight and SMOTE strategies, plus Isolation Forest.
    Returns (trained_models, fitted_base_preprocessor).
    """
    models: dict[str, object] = {}
    pos_weight = compute_pos_weight(y_train)

    # 1. Logistic Regression (Class-Weighted vs SMOTE)
    base_prep_lr = build_preprocessor(X_train)
    models["logreg_class_weight"] = Pipeline(
        steps=[
            ("preprocessor", base_prep_lr),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
    models["logreg_smote"] = build_smote_pipeline(
        LogisticRegression(max_iter=1000, random_state=random_state),
        X_train=X_train,
        random_state=random_state,
    )

    # 2. Random Forest (Class-Weighted vs SMOTE)
    base_prep_rf = build_preprocessor(X_train)
    models["rf_class_weight"] = Pipeline(
        steps=[
            ("preprocessor", base_prep_rf),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=12,
                    min_samples_leaf=4,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )
    models["rf_smote"] = build_smote_pipeline(
        RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=random_state,
        ),
        X_train=X_train,
        random_state=random_state,
    )

    # 3. XGBoost (scale_pos_weight vs SMOTE)
    base_prep_xgb = build_preprocessor(X_train)
    models["xgb_pos_weight"] = Pipeline(
        steps=[
            ("preprocessor", base_prep_xgb),
            (
                "model",
                XGBClassifier(
                    n_estimators=250,
                    max_depth=5,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=pos_weight,
                    eval_metric="logloss",
                    random_state=random_state,
                ),
            ),
        ]
    )
    models["xgb_smote"] = build_smote_pipeline(
        XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=random_state,
        ),
        X_train=X_train,
        random_state=random_state,
    )

    # Fit all supervised pipelines strictly on (X_train, y_train)
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)

    # 4. Isolation Forest (unsupervised anomaly detector on preprocessed X_train)
    iso_preprocessor = build_preprocessor(X_train)
    X_train_proc = iso_preprocessor.fit_transform(X_train)
    iso_forest = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    iso_forest.fit(X_train_proc)

    models["isolation_forest"] = Pipeline(
        steps=[
            ("preprocessor", iso_preprocessor),
            ("model", iso_forest),
        ]
    )

    return models, iso_preprocessor


def get_anomaly_scores(iso_pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """
    Return positive anomaly risk scores where higher values indicate
    more unusual / anomalous claims (0 = normal baseline).
    """
    X_proc = iso_pipeline.named_steps["preprocessor"].transform(X)
    iso_model: IsolationForest = iso_pipeline.named_steps["model"]
    # score_samples returns lower (more negative) values for anomalies
    raw_scores = -iso_model.score_samples(X_proc)
    return raw_scores


def save_training_artifacts(
    models: dict[str, object],
    splits: dict[str, pd.DataFrame | pd.Series],
    models_dir: Path = MODELS_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> None:
    """Persist trained models and train/val/test splits to disk."""
    models_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    saved_names: list[str] = []
    for name, model in models.items():
        out_path = models_dir / f"{name}.joblib"
        joblib.dump(model, out_path)
        saved_names.append(name)

    for split_name, data in splits.items():
        split_path = processed_dir / f"{split_name}.parquet"
        try:
            if isinstance(data, pd.Series):
                data.to_frame(name=data.name or "target").to_parquet(
                    split_path, index=True
                )
            else:
                data.to_parquet(split_path, index=True)
        except ImportError:
            # Fallback to CSV if pyarrow/fastparquet is not installed
            csv_path = processed_dir / f"{split_name}.csv"
            if isinstance(data, pd.Series):
                data.to_frame(name=data.name or "target").to_csv(csv_path, index=True)
            else:
                data.to_csv(csv_path, index=True)

    metadata = {
        "models_trained": saved_names,
        "random_state": RANDOM_STATE,
    }
    (models_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def run_training() -> dict[str, object]:
    raw_df = load_raw_data()
    clean_df = clean_initial_data(raw_df)
    featured_df = add_domain_features(clean_df)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(featured_df)
    models, _ = train_all_models(X_train, y_train)

    splits = {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }
    save_training_artifacts(models, splits)
    return models


if __name__ == "__main__":
    trained = run_training()
    print("Trained and saved models:", list(trained.keys()))