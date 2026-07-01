"""
train.py — Stage 3: train a baseline + advanced model, track with MLflow,
register and promote the best. Imported by Model_Development_and_Tracking.ipynb.

Run:  python -m src.train
"""
import config as cfg
import json
import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from mlflow import MlflowClient
import time
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

import src.data_prep as dp
import src.evaluate as ev


def train_and_log():
    """TODO (Stage 3):
    - Get splits + feature lists from src.data_prep; compute scale_pos_weight = neg / pos.
    - Build two FULL sklearn Pipelines (preprocessor + classifier):
        * LogisticRegression(class_weight='balanced')           (baseline)
        * XGBClassifier(scale_pos_weight=..., **cfg.XGB_PARAMS)  (advanced)
    - For each model: fit on train, evaluate on validation (src.evaluate.compute_metrics),
      and log params + metrics + the model to the MLflow experiment cfg.MLFLOW_EXPERIMENT.
    - Pick the best by validation ROC-AUC, evaluate on the test split, then register it
      (cfg.REGISTERED_MODEL) and promote to the 'production' alias.
    - Save artifacts: best_model.pkl, metrics.json, reference_sample.csv, input_columns.json.
    Return (best_model_name, test_metrics). Expected validation ROC-AUC ~0.65."""
    
    df = dp.get_model_frame()

    X_train, X_val, X_test, y_train, y_val, y_test = dp.get_splits(df)

    numeric_cols, categorical_cols = dp.get_feature_lists(X_train)

    preprocessor = dp.build_preprocessor(
        numeric_cols,
        categorical_cols
    )

    # ---------------------------------------------------------
    # Compute scale_pos_weight
    # ---------------------------------------------------------
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()

    scale_pos_weight = neg / pos

    # ---------------------------------------------------------
    # Models
    # ---------------------------------------------------------
    models = {
        "LogisticRegression": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier",
             LogisticRegression(
                 class_weight="balanced",
                 max_iter=1000,
                 random_state=cfg.RANDOM_STATE
             ))
        ]),

        "XGBoost": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier",
             XGBClassifier(
                 scale_pos_weight=scale_pos_weight,
                 **cfg.XGB_PARAMS
             ))
        ])
    }

    # ---------------------------------------------------------
    # MLflow Setup
    # ---------------------------------------------------------
    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(cfg.MLFLOW_EXPERIMENT)

    best_model = None
    best_name = None
    best_auc = -1
    best_run_id = None

    all_metrics = {}

    # ---------------------------------------------------------
    # Train & Log Models
    # ---------------------------------------------------------
    for name, model in models.items():

        with mlflow.start_run(run_name=name) as run:

            model.fit(X_train, y_train)

            y_prob = model.predict_proba(X_val)[:, 1]

            metrics = ev.compute_metrics(y_val, y_prob)

            all_metrics[name] = metrics

            mlflow.log_params(
                model.named_steps["classifier"].get_params()
            )

            mlflow.log_metrics(metrics)

            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                input_example=X_train.head(5)
            )

            if metrics["roc_auc"] > best_auc:

                best_auc = metrics["roc_auc"]
                best_model = model
                best_name = name
                best_run_id = run.info.run_id

    # ---------------------------------------------------------
    # Evaluate Best Model on Test Set
    # ---------------------------------------------------------
    y_prob = best_model.predict_proba(X_test)[:, 1]

    test_metrics = ev.compute_metrics(
        y_test,
        y_prob
    )

    # ---------------------------------------------------------
    # Register Best Model
    # ---------------------------------------------------------
    client = MlflowClient()

    model_uri = f"runs:/{best_run_id}/model"

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=cfg.REGISTERED_MODEL
    )

    time.sleep(5)

    client.set_registered_model_alias(
        name=cfg.REGISTERED_MODEL,
        alias="production",
        version=registered_model.version
    )

    # ---------------------------------------------------------
    # Save Local Artifacts
    # ---------------------------------------------------------
    joblib.dump(
        best_model,
        cfg.ARTIFACT_DIR / "best_model.pkl"
    )

    with open(cfg.ARTIFACT_DIR / "metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=4)

    X_train.head(100).to_csv(
        cfg.ARTIFACT_DIR / "reference_sample.csv",
        index=False
    )

    with open(cfg.ARTIFACT_DIR / "input_columns.json", "w") as f:
        json.dump(
            X_train.columns.tolist(),
            f,
            indent=4
        )

    # ---------------------------------------------------------
    # Return Everything Needed
    # ---------------------------------------------------------
    return {
        "best_model": best_model,
        "best_model_name": best_name,
        "validation_metrics": all_metrics,
        "test_metrics": test_metrics,
        "registered_model_version": registered_model.version,
        "X_test": X_test,
        "y_test": y_test
    }


if __name__ == "__main__":
    train_and_log()
