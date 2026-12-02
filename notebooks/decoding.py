"""Loading and decoding code shared by the decoding notebooks. Notebook 03 explains each step."""
import numpy as np
import pandas as pd

from project import DERIVED_DIR

N_IMAGES = 118
CHANCE = 1 / N_IMAGES
N_FOLDS = 5


def load_cumulative(session_id):
    """Spike counts from image onset up to each window end, plus the labels the decoders need.

    Returns cumulative (showings x windows x units), where cumulative[:, k, :] is the count from 0 ms
    to window_ms[k]; window_ms; image (0..117) and fold (0..4) per showing; and area (Allen acronym) per unit.
    """
    data = np.load(DERIVED_DIR / f"scene_counts_{session_id}.npz")
    image = data["image"]
    assert set(image) == set(range(N_IMAGES))  # labels 0..117, so a centroid's row number is its image
    after_onset = data["bin_edges"][:-1] >= 0
    cumulative = data["counts"][:, after_onset, :].astype(float).cumsum(axis=1)
    window_ms = np.round(data["bin_edges"][1:][after_onset] * 1000).astype(int)
    fold = pd.Series(image).groupby(image).cumcount().values % N_FOLDS  # nth showing of its image, dealt round-robin
    return cumulative, window_ms, image, data["area"], fold


def nearest_centroid_accuracy(X, y, fold, picks=None):
    """Accuracy for each window: the fraction of showings whose closest centroid, built without them, is their own image.

    X is showings x windows x units. Every window is decoded separately, all at once. With picks (a list of
    unit-index arrays), each pick is decoded on its own units and the result is picks x windows. Z-scores and
    centroids are per unit, so they are computed once for all units and shared by the picks.
    """
    unit_sets = [np.arange(X.shape[2])] if picks is None else picks
    correct = np.zeros((len(unit_sets), X.shape[1]))
    for f in np.unique(fold):
        train, test = fold != f, fold == f
        mean, sd = X[train].mean(axis=0), X[train].std(axis=0)
        sd[sd == 0] = 1  # a unit silent in every training showing carries no information
        Z = (X - mean) / sd
        centroids = np.stack([Z[train & (y == i)].mean(axis=0) for i in range(N_IMAGES)], axis=1)  # windows x images x units
        Z_test = np.ascontiguousarray(Z[test].transpose(1, 0, 2))  # windows x test showings x units; contiguous copies make the per-pick products ~2x faster
        for p, units in enumerate(unit_sets):
            c = centroids[:, :, units]
            # Squared distance = |z|^2 - 2 z.c + |c|^2. |z|^2 is the same for every centroid, so it can't change the closest one.
            score = (c ** 2).sum(axis=2)[:, None, :] - 2 * Z_test[:, :, units] @ np.ascontiguousarray(c.transpose(0, 2, 1))
            correct[p] += (score.argmin(axis=2) == y[test]).sum(axis=1)  # score is windows x test showings x images
    accuracy = correct / len(y)
    return accuracy[0] if picks is None else accuracy


def time_to_half(curve, window_ms):
    """First time an accuracy curve gets halfway from chance to its last value, interpolating linearly between windows."""
    half = CHANCE + (curve[-1] - CHANCE) / 2
    k = np.argmax(curve >= half)
    if k == 0:
        return float(window_ms[0])
    return float(np.interp(half, curve[k - 1:k + 1], window_ms[k - 1:k + 1]))
