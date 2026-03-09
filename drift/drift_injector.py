import numpy as np

DRIFT_START_BATCH = 10

def inject_drift(X_batch, batch_id):
    X_batch = X_batch.copy()

    if batch_id >= DRIFT_START_BATCH:
        # Multiply some important features
        drift_features = X_batch.columns[:5]  # first 5 features

        for col in drift_features:
            X_batch[col] = X_batch[col] * 1.5

        # Add small noise
        noise = np.random.normal(0, 0.02, X_batch.shape)
        X_batch += noise

    return X_batch