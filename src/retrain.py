"""
retrain.py (STARTER) — Stage 4.5: multi-signal retraining trigger + workflow.

Run:  python -m src.retrain
"""
import config as cfg
from src import train
import json

PSI_THRESHOLD = 0.20            # representative example for instruction
DRIFT_SHARE_THRESHOLD = 0.30   # representative example for instruction


def decide(summary):
    """TODO: return a list of human-readable reasons if any trigger fires —
    prediction_psi > PSI_THRESHOLD, share_drifted > DRIFT_SHARE_THRESHOLD, or dataset_drift is True.
    An empty list means no retraining is needed."""
    reasons = []

    if summary["prediction_psi"] > PSI_THRESHOLD:
        reasons.append(
            f"Prediction PSI ({summary['prediction_psi']:.3f}) > {PSI_THRESHOLD}"
        )

    drift_share = (
        summary["n_features_drifted"] /
        summary["n_features_total"]
    )

    if drift_share > DRIFT_SHARE_THRESHOLD:
        reasons.append(
            f"Feature drift share ({drift_share:.2f}) > {DRIFT_SHARE_THRESHOLD}"
        )

    if summary["dataset_drift"]:
        reasons.append(
            "Dataset drift detected"
        )

    return reasons


def run_retraining_workflow():
    """TODO (Stage 4.5): read artifacts/drift_summary.json; if decide() returns reasons, retrain
    (call src.train.train_and_log, which registers + promotes a new version) and record
    artifacts/retraining_decision.json with the reasons + new metrics. Return the decision dict.
    In production the retrain would use freshly LABELLED data; here it re-runs the pipeline to
    demonstrate the automated workflow + versioning."""
    with open("artifacts/drift_summary.json") as f:
        summary = json.load(f)

    reasons = decide(summary)

    decision = {
        "retraining_required": len(reasons) > 0,
        "reasons": reasons
    }

    if reasons:
        
        result = train.train_and_log()

        decision["new_model"] = result["best_model_name"]
        decision["metrics"] = result["test_metrics"]
        decision["registered_model_version"] = result["registered_model_version"]

    else:

        decision["message"] = "No retraining required."

    with open(
        "artifacts/retraining_decision.json",
        "w"
    ) as f:

        json.dump(
            decision,
            f,
            indent=4
        )

    return decision


if __name__ == "__main__":
    run_retraining_workflow()
