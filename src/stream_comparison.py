import os
import pandas as pd
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score

from model.predictor import predict_batch
from drift.drift_injector import inject_drift
from drift.drift_detector import set_baseline, detect_drift
from healing.impact_analyzer import evaluate_impact


# Load dataset
df = pd.read_csv("data/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# Streaming simulation settings
BATCH_SIZE = 5000
num_batches = len(X) // BATCH_SIZE

# Output folders
os.makedirs("evaluation", exist_ok=True)
os.makedirs("logs", exist_ok=True)

metrics_file = "evaluation/stream_comparison_metrics.csv"
impact_file = "evaluation/impact_metrics.csv"
drift_log_file = "logs/drift.log"

# Write CSV headers
with open(metrics_file, "w") as f:
    f.write("timestamp,batch_id,model,accuracy,precision,recall\n")

with open(impact_file, "w") as f:
    f.write("batch_id,accuracy,performance_drop\n")

# Baseline accuracy holder
baseline_accuracy = None

for batch_id in range(num_batches):

    start = batch_id * BATCH_SIZE
    end = start + BATCH_SIZE

    X_batch = X.iloc[start:end]
    y_batch = y.iloc[start:end]

    # Inject drift after batch 10
    X_batch = inject_drift(X_batch, batch_id)

    for model_type in ["baseline", "improved"]:

        preds, probs = predict_batch(X_batch, model_type=model_type)

        acc = accuracy_score(y_batch, preds)
        prec = precision_score(y_batch, preds, zero_division=0)
        rec = recall_score(y_batch, preds, zero_division=0)

        timestamp = datetime.now().isoformat()

        # Log general metrics
        with open(metrics_file, "a") as f:
            f.write(
                f"{timestamp},{batch_id},{model_type},"
                f"{acc},{prec},{rec}\n"
            )

        print(
            f"Batch {batch_id} | {model_type} | "
            f"Acc={acc:.4f} Prec={prec:.4f} Rec={rec:.4f}"
        )

        # Only baseline model used for drift + impact
        if model_type == "baseline":

            # Set baseline confidence from first clean batch
            if batch_id == 0:
                set_baseline(probs)
                baseline_accuracy = acc

            # Calculate performance drop
            performance_drop = baseline_accuracy - acc

            # Log performance impact metrics
            with open(impact_file, "a") as f:
                f.write(f"{batch_id},{acc},{performance_drop}\n")

            drift_score, drift_flag = detect_drift(probs)

            # Only evaluate impact after drift injection phase
            if drift_flag and batch_id >= 10:

                impact_score, action_required = evaluate_impact(
                    drift_score,
                    performance_drop
                )

                print(
                    f"⚠ Drift detected at batch {batch_id} | "
                    f"Drift={drift_score:.4f} | "
                    f"Drop={performance_drop:.4f} | "
                    f"Impact={impact_score:.6f} | "
                    f"Action={action_required}"
                )

                # Log drift events
                with open(drift_log_file, "a") as log_file:
                    log_file.write(
                        f"{datetime.now().isoformat()} | "
                        f"Batch: {batch_id} | "
                        f"Drift Score: {drift_score:.6f} | "
                        f"Performance Drop: {performance_drop:.6f} | "
                        f"Impact Score: {impact_score:.6f} | "
                        f"Action Required: {action_required}\n"
                    )

print("Streaming comparison completed")