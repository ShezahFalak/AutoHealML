# healing/threshold_adjuster.py


def adjust_threshold(current_threshold, drift_severity):
    """
    Adjust prediction threshold based on drift severity.

    Parameters
    ----------
    current_threshold : float
        Current prediction threshold

    drift_severity : float
        Value between 0 and 1 indicating drift strength

    Returns
    -------
    float
        New adjusted threshold
    """

    if drift_severity >= 0.7:
        # Severe drift
        new_threshold = current_threshold + 0.10

    elif drift_severity >= 0.4:
        # Moderate drift
        new_threshold = current_threshold + 0.05

    else:
        # Minor drift
        new_threshold = current_threshold

    # Keep threshold within valid bounds
    new_threshold = min(new_threshold, 0.9)

    print(f"Threshold adjusted from {current_threshold} → {new_threshold}")

    return new_threshold