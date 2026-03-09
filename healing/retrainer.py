# healing/retrainer.py

import os
import joblib
import numpy as np


MODEL_DIR = "model"
BASE_MODEL_PATH = os.path.join(MODEL_DIR, "improved_model.pkl")


def load_model():
    """
    Load the current model used for predictions.
    """
    if os.path.exists(BASE_MODEL_PATH):
        model = joblib.load(BASE_MODEL_PATH)
        return model
    else:
        raise FileNotFoundError("Base model not found in model/ folder")



def retrain_model(X, y, window_size=1000):
    """
    Retrain model using a sliding window of recent data.
    """

    # Load current model
    model = load_model()

    # Convert to numpy
    X = np.array(X)
    y = np.array(y)

    # Select recent window
    X_recent = X[-window_size:]
    y_recent = y[-window_size:]

    # Ensure at least 2 classes exist
    if len(set(y_recent)) < 2:
        print("Skipping retraining: only one class present in recent data")
        return model

    # Retrain model
    model.fit(X_recent, y_recent)

    return model
def save_model_version(model):
    """
    Save model with automatic versioning.
    Example: model_v1.pkl, model_v2.pkl
    """

    existing_models = [
        f for f in os.listdir(MODEL_DIR)
        if f.startswith("model_v") and f.endswith(".pkl")
    ]

    version = len(existing_models) + 1

    filename = f"model_v{version}.pkl"
    path = os.path.join(MODEL_DIR, filename)

    joblib.dump(model, path)

    print(f"New model saved: {path}")

    return path