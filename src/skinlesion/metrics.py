import numpy as np
from sklearn.metrics import roc_auc_score


def wilson(hits, total, z=1.96):
    p = hits / total
    center = (p + z * z / 2 / total) / (1 + z * z / total)
    half = z * np.sqrt(p * (1 - p) / total + z * z / 4 / total**2) / (1 + z * z / total)
    return [round(float(center - half), 4), round(float(center + half), 4)]


def report(labels, scores, threshold=0.5):
    labels, scores = np.asarray(labels), np.asarray(scores)
    predicted = scores >= threshold
    sick, healthy = labels == 1, labels == 0
    found, cleared = int((predicted & sick).sum()), int((~predicted & healthy).sum())
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": (found + cleared) / len(labels),
        "accuracy_ci95": wilson(found + cleared, len(labels)),
        "sensitivity": found / int(sick.sum()),
        "sensitivity_ci95": wilson(found, int(sick.sum())),
        "specificity": cleared / int(healthy.sum()),
        "missed_malignant": int(sick.sum()) - found,
        "false_alarms": int(healthy.sum()) - cleared,
        "auc": float(roc_auc_score(labels, scores)),
    }


def threshold_for_sensitivity(labels, scores, target=0.95):
    """Highest cut-off that still finds the target share of malignant cases."""
    sick = np.sort(np.asarray(scores)[np.asarray(labels) == 1])
    allowed = int(np.floor((1 - target) * len(sick) + 1e-9))
    return float(sick[allowed])
