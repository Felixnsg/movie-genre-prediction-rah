"""Turning probabilities into a predicted set of genres. Used by every multi-label score."""
import numpy as np
from sklearn.metrics import f1_score


def to_label_sets(probs, threshold: float):
    """Turn ten probabilities per movie into a set of predicted genres: every genre at
    or above the threshold. A movie always has at least one genre, so if nothing
    passes the threshold we keep the single most likely genre."""
    probs = np.asarray(probs)
    sets = (probs >= threshold).astype(int)
    empty = sets.sum(1) == 0
    sets[empty, probs[empty].argmax(1)] = 1
    return sets


def pick_threshold(y_true, probs):
    """Choose the threshold on VALIDATION data (never on test): the one with the best micro F1."""
    grid = np.round(np.arange(0.05, 0.651, 0.05), 2)
    f1s = [f1_score(y_true, to_label_sets(probs, t), average="micro") for t in grid]
    return float(grid[int(np.argmax(f1s))]), float(max(f1s))
