import joblib
import pandas as pd
import os

BASE_DIR = os.path.dirname(__file__)

# Load models once
baseline_model = joblib.load(os.path.join(BASE_DIR, "baseline_model.pkl"))
improved_model = joblib.load(os.path.join(BASE_DIR, "improved_model.pkl"))

def predict_batch(batch_df: pd.DataFrame, model_type="baseline"):
    """
    Predict on a batch using selected model.
    model_type: 'baseline' or 'improved'
    """
    if model_type == "baseline":
        model = baseline_model
    elif model_type == "improved":
        model = improved_model
    else:
        raise ValueError("model_type must be 'baseline' or 'improved'")

    preds = model.predict(batch_df)
    probs = model.predict_proba(batch_df)[:, 1]

    return preds, probs
