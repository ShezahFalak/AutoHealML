import numpy as np

baseline_confidence = None
CONFIDENCE_THRESHOLD = 0.002  # 0.5% drop


def set_baseline(probabilities):
    global baseline_confidence
    baseline_confidence = np.mean(probabilities)


def detect_drift(probabilities):
    global baseline_confidence

    if baseline_confidence is None:
        return 0.0, False

    current_confidence = np.mean(probabilities)

    drift_score = baseline_confidence - current_confidence

    print(f" Current: {current_confidence:.6f} | Score: {drift_score:.6f}")

    drift_flag = drift_score > CONFIDENCE_THRESHOLD

    return drift_score, drift_flag