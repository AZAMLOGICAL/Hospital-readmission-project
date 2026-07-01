"""
monitoring.py — Stage 4.4: data + prediction drift monitoring.
Compares a production 'current' batch against the saved training reference.

Run:  python -m src.monitoring
"""
import config as cfg
import json
import joblib
import numpy as np
import pandas as pd
import os

from pathlib import Path
from evidently import Report
from evidently.presets import DataDriftPreset


def run_monitoring():
    """TODO (Stage 4.4):
    - Load artifacts/reference_sample.csv (training baseline) and artifacts/current_batch.csv.
    - Feature drift: run Evidently DataDriftPreset(reference vs current) and save drift_report.html;
      read number_of_drifted_columns / number_of_columns / dataset_drift.
    - Prediction drift: load artifacts/best_model.pkl and compute the PSI between the reference and
      current predicted probabilities.
    - Write artifacts/drift_summary.json and return the summary dict.
    Expected (reference run): ~6/39 features drifted, dataset_drift False, prediction PSI ~0.46."""
    ref_path = "artifacts/reference_sample.csv"
    cur_path = "artifacts/current_batch.csv"
    model_path = "artifacts/best_model.pkl"

    os.makedirs("artifacts", exist_ok=True)

    reference_df = pd.read_csv(ref_path)
    current_df = pd.read_csv(cur_path)

    # ---------------- Feature drift ----------------
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(current_data=current_df, reference_data=reference_df)
    snapshot.save_html("artifacts/drift_report.html")

    result = snapshot.dict()
    drift_count_metric = next(
        m for m in result["metrics"] if m["metric_name"].startswith("DriftedColumnsCount")
    )
    n_drifted = int(drift_count_metric["value"]["count"])
    share_drifted = float(drift_count_metric["value"]["share"])
    n_total = len(result["metrics"]) - 1  # exclude the DriftedColumnsCount summary metric itself
    drift_share_threshold = drift_count_metric["config"].get("drift_share", 0.5)
    dataset_drift = share_drifted >= drift_share_threshold

    # ---------------- Prediction drift (PSI) ----------------
    model = joblib.load(model_path)

    if hasattr(model, "feature_names_in_"):
        feature_cols = list(model.feature_names_in_)
    else:
        feature_cols = [c for c in reference_df.columns if c in current_df.columns]

    ref_proba = model.predict_proba(reference_df[feature_cols])[:, 1]
    cur_proba = model.predict_proba(current_df[feature_cols])[:, 1]

    def _psi(expected, actual, bins=10):
        breakpoints = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        breakpoints[0], breakpoints[-1] = -np.inf, np.inf
        e_pct = np.histogram(expected, breakpoints)[0] / len(expected)
        a_pct = np.histogram(actual, breakpoints)[0] / len(actual)
        e_pct = np.where(e_pct == 0, 1e-4, e_pct)
        a_pct = np.where(a_pct == 0, 1e-4, a_pct)
        return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))

    prediction_psi = _psi(ref_proba, cur_proba, bins=10)

    # ---------------- Summary ----------------
    summary = {
        "n_features_total": n_total,
        "n_features_drifted": n_drifted,
        "dataset_drift": dataset_drift,
        "prediction_psi": round(prediction_psi, 4),
    }

    with open("artifacts/drift_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    run_monitoring()
