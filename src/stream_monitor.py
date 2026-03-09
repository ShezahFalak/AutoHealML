import sys
import os
sys.path.append(os.path.abspath(".."))

import pandas as pd
from datetime import datetime
from sklearn.metrics import recall_score
from model.predictor import predict_batch

# Load dataset
df = pd.read_csv("../data/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# Streaming settings
BATCH_SIZE = 5000
ROLLING_WINDOW = 5          # number of batches
RECALL_THRESHOLD = 0.6      # alert threshold

rolling_recalls = []

print("Starting stream monitoring...\n")

for batch_id in range(len(X) // BATCH_SIZE):
    start = batch_id * BATCH_SIZE
    end = start + BATCH_SIZE

    X_batch = X.iloc[start:end]
    y_batch = y.iloc[start:end]

    preds, _ = predict_batch(X_batch, model_type="improved")

    batch_recall = recall_score(y_batch, preds, zero_division=0)
    rolling_recalls.append(batch_recall)

    # Keep only last N recalls
    if len(rolling_recalls) > ROLLING_WINDOW:
        rolling_recalls.pop(0)

    avg_recall = sum(rolling_recalls) / len(rolling_recalls)

    timestamp = datetime.now().isoformat()

    print(
        f"[{timestamp}] Batch {batch_id} | "
        f"Batch Recall={batch_recall:.3f} | "
        f"Rolling Recall={avg_recall:.3f}"
    )

    # Alert condition
    if avg_recall < RECALL_THRESHOLD:
        print(
            f"⚠️ ALERT: Rolling recall dropped below "
            f"{RECALL_THRESHOLD} at batch {batch_id}\n"
        )

print("\nStream monitoring completed")
