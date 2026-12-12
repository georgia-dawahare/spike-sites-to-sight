"""Per-image decoding speed and the tests that notebooks A to D share. Notebook A explains each step."""
import warnings

import numpy as np
from scipy import stats

from decoding import N_IMAGES
from image_features import FEATURES
from project import DERIVED_DIR

N_PICKS = 20            # the first 20 of notebook 04's 100 picks per area, as notebook 07 does, to keep the run to minutes
STRENGTH_MS = (30, 80)  # window for response strength: the first wave of the response (notebook 14)
MIN_IMAGES = 80         # an area enters the tests only if at least this many of its 118 images have a reliable speed
N_PERMUTATIONS = 10_000
LAG_MS = (90, 160)      # notebook B: the windows where images with more fine detail trail

PROPERTIES = list(FEATURES) + ["distinctiveness"]                                 # the seven properties notebook A tests
CONTEXT = ["mean luminance", "dark share", "orientation bias", "distinctiveness"]  # the ones not made of contrast at some scale
BAND_NAMES = ["coarse contrast", "medium contrast", "fine contrast"]

RANK_SCORES = DERIVED_DIR / "A_image_rank_scores.npz"            # notebook A: per image, mouse and area
SHOWING_RANK_SCORES = DERIVED_DIR / "A_showing_rank_scores.npz"  # notebook A: per showing
SCENE_FEATURES = DERIVED_DIR / "scene_features.csv"              # notebook A: the image properties
SCENE_BANDS = DERIVED_DIR / "scene_bands.csv"                    # notebook B: contrast per spatial-frequency band


def image_means(values, labels):
    """values: ... x showings. The mean over each image's showings, images first: images x ..."""
    return np.stack([values[..., labels == i].mean(axis=-1) for i in range(N_IMAGES)])


def time_to_half_from(curve, floor, window_ms):
    """time_to_half in decoding.py, but from a measured guessing level instead of 1 in 118: the first time the curve gets
    halfway from floor to its last value, with straight-line interpolation between windows."""
    if np.isnan(curve).any():
        return np.nan
    half_level = floor + (curve[-1] - floor) / 2
    k = np.argmax(curve >= half_level)
    if k == 0:
        return float(window_ms[0])
    return float(np.interp(half_level, curve[k - 1:k + 1], window_ms[k - 1:k + 1]))


def speeds(curves, usable, baseline, window_ms):
    """curves: areas x images x windows. Time to half per area and image, NaN where the image isn't usable."""
    out = np.full(curves.shape[:2], np.nan)
    for a, i in zip(*np.nonzero(usable)):
        out[a, i] = time_to_half_from(curves[a, i], baseline[a], window_ms)
    return out


def speed_of(score, final_var, n_showings, window_ms):
    """Notebook A's steps for any set of rank-score curves: sessions x areas x images x windows, NaN where left out.

    Averages the curves over mice; takes the guessing level from the first window; keeps an image where its 250 ms value
    sits more than 4 standard errors above guessing (final_var is the variance over its showings of the 250 ms rank score,
    per session); and finds each kept image's time to half. Returns a dict: speed, pooled (areas x images x windows),
    baseline (areas), usable (areas x images), mice (areas).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # areas with no recordings give empty means
        pooled = np.nanmean(score, axis=0)
        baseline = pooled[:, :, 0].mean(axis=1)
        mice = (~np.isnan(score[:, :, 0, -1])).sum(axis=0)
        final_se = np.sqrt(np.nansum(final_var / n_showings, axis=0)) / mice[:, None]
        usable = (pooled[:, :, -1] - baseline[:, None]) > 4 * final_se
    return dict(speed=speeds(pooled, usable, baseline, window_ms), pooled=pooled, baseline=baseline, usable=usable, mice=mice)


def tested_areas(usable, order):
    """The areas, in the given order, with at least MIN_IMAGES usable images."""
    return [a for a in order if usable[a].sum() >= MIN_IMAGES]


def make_shuffles(n=N_PERMUTATIONS, seed=15):
    """n random reassignments of the 118 images, the same in every notebook."""
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(N_IMAGES) for _ in range(n)])


def correlation_test(feature, outcome, areas, shuffles, controls=()):
    """Mean over areas of the Spearman correlation between feature and outcome over each area's images (those where outcome
    isn't NaN), or, with controls, the partial Spearman correlation. Each control is one value per image, or areas x images.
    p comes from reassigning the feature values to the images, the same way in every area. Returns per-area values, mean, p.
    """
    assignments = np.vstack([feature, feature[shuffles]])  # row 0 is the real assignment
    r = []
    for a in areas:
        keep = ~np.isnan(outcome[a])
        columns = [np.ones(keep.sum())]  # removing the mean turns a correlation of ranks into Spearman's
        columns += [stats.rankdata((c[a] if c.ndim == 2 else c)[keep]) for c in controls]
        design = np.column_stack(columns)
        remove = np.eye(keep.sum()) - design @ np.linalg.pinv(design)  # takes out what a straight line in the design predicts
        y = remove @ stats.rankdata(outcome[a][keep])
        f = stats.rankdata(assignments[:, keep], axis=1) @ remove.T  # every assignment ranked and adjusted the same way
        r.append(f @ y / np.sqrt((f ** 2).sum(axis=1) * (y @ y)))
    r = np.array(r)  # areas x (1 + shuffles)
    mean = r.mean(axis=0)
    p = (np.sum(np.abs(mean[1:]) >= abs(mean[0]) - 1e-12) + 1) / (len(shuffles) + 1)  # the real assignment counts as one of the ways
    return r[:, 0], mean[0], p


def all_else(features, name, strength, properties=PROPERTIES):
    """Controls for "all else equal": every other property, and response strength (areas x images)."""
    return [features[other].values for other in properties if other != name] + [strength]


def band_controls(features, bands, name, strength):
    """Notebook B's "all else equal" for a band: the other two bands, the properties not made of contrast, and response
    strength. For the fine share: the total visible contrast instead of the other bands, so images are compared at the same
    overall contrast with a different mix of scales."""
    own = [bands["visible contrast"].values] if name == "fine share" else [bands[b].values for b in BAND_NAMES if b != name]
    return own + [features[c].values for c in CONTEXT] + [strength]


def replication_tests(features, bands, speed, lag, strength):
    """The tests notebooks C and D repeat: feature, outcome and controls for each. lag is the rank score above guessing
    averaged over the LAG_MS windows (areas x images); strength is response strength (areas x images)."""
    fine_share, edge = bands["fine share"].values, features["edge strength (mouse scale)"].values
    return {"fine share, all else equal (notebook B's main test)": (fine_share, speed, band_controls(features, bands, "fine share", strength)),
            "fine share, alone": (fine_share, speed, ()),
            "lag: fine share and rank score at 90-160 ms": (fine_share, lag, ()),
            "edge strength (mouse scale), all else equal": (edge, speed, all_else(features, "edge strength (mouse scale)", strength)),
            "coarse contrast, all else equal": (bands["coarse contrast"].values, speed, band_controls(features, bands, "coarse contrast", strength))}


def agreement(x, y):
    """Spearman correlation over the images where neither is NaN (NaN if 10 or fewer)."""
    keep = ~np.isnan(x) & ~np.isnan(y)
    return stats.spearmanr(x[keep], y[keep])[0] if keep.sum() > 10 else np.nan
