def evaluate_impact(drift_score, performance_drop, threshold=0.05):
    """
    Combines drift score and performance degradation
    to determine if action is required.
    """

    impact_score = drift_score * performance_drop

    action_required = impact_score > threshold

    return impact_score, action_required


def analyze_impact(drift_score):
    """
    Convert drift score into severity category.
    """

    if drift_score > 0.6:
        return "severe"

    elif drift_score > 0.3:
        return "moderate"

    else:
        return "minor"