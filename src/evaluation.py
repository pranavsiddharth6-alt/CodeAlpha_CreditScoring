"""Development metrics. Class 1 is default and a score equal to the cutoff is positive."""
import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             roc_auc_score)


def _inputs(y, probabilities):
    y, p = np.asarray(y), np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected aligned vectors with both binary classes")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected finite probabilities in [0, 1]")
    return y, p


def probability_metrics(y, probabilities):
    y, p = _inputs(y, probabilities)
    return dict(average_precision=average_precision_score(y, p), roc_auc=roc_auc_score(y, p),
                brier=brier_score_loss(y, p))


def threshold_metrics(y, probabilities, threshold=0.5):
    y, p = _inputs(y, probabilities)
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
    recall, specificity = tp / (tp + fn), tn / (tn + fp)
    return dict(threshold=threshold, tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tp+tn)/len(y),
                balanced_accuracy=(recall+specificity)/2, precision=tp/max(1, tp+fp),
                recall=recall, specificity=specificity, f1=2*tp/(2*tp+fp+fn))


def select_threshold(y, probabilities):
    """Maximize empirical F1 over distinct scores. For ties take the highest cutoff."""
    y, p = _inputs(y, probabilities)
    # Integer cross-products avoid breaking exact F1 ties via floating point rounding.
    order = np.argsort(-p, kind="stable")
    ends = np.flatnonzero(np.r_[p[order][1:] != p[order][:-1], True])
    positives = int(y.sum())
    tp = y[order].cumsum()[ends]
    best_num, best_den, best = -1, 1, 0
    for pos, hits in zip(ends, tp):
        num, den = int(hits), positives + int(pos) + 1
        if num * best_den > best_num * den:
            best_num, best_den, best = num, den, pos
    return float(p[order[best]])
