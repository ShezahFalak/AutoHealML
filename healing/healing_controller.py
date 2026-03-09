import logging
from healing.retrainer import retrain_model, save_model_version
from healing.threshold_adjuster import adjust_threshold
from healing.impact_analyzer import analyze_impact

logging.basicConfig(
    filename="logs/drift.log",
    level=logging.INFO
)


def healing_pipeline(X, y, drift_score, current_threshold=0.5):
    """
    Decide healing strategy based on drift impact.
    """

    severity = analyze_impact(drift_score)

    print(f"Drift severity: {severity}")

    if severity == "severe":

        print("Severe drift detected → Retraining model")

        model = retrain_model(X, y)

        path = save_model_version(model)

        logging.info("Model retrained due to severe drift")

        return {
            "action": "retrain",
            "model_path": path
        }

    elif severity == "moderate":

        print("Moderate drift → Adjust threshold")

        new_threshold = adjust_threshold(current_threshold, drift_score)

        logging.info("Threshold adjusted due to moderate drift")

        return {
            "action": "threshold_adjustment",
            "threshold": new_threshold
        }

    else:

        print("Minor drift → No action required")

        logging.info("No healing action required")

        return {
            "action": "none"
        }