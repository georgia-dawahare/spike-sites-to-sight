"""Settings shared by the notebooks."""
from pathlib import Path

import numpy as np
from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
# Only point this at a cache you can re-download: AllenSDK deletes a session file it fails to read.
CACHE_DIR = DATA_DIR / "allen_cache"
DERIVED_DIR = DATA_DIR / "derived"

# Records all eight areas, and is the smallest such file (2.2 GB). See notebook 01.
SESSION_ID = 755434585

# The six Brain Observatory 1.1 sessions that record all eight areas (notebook 01). Experiment 1 runs on all of them.
SESSION_IDS = [719161530, 750749662, 754312389, 755434585, 756029989, 791319847]

# The eight areas in the plan, by Allen acronym. This order is a grouping, not hierarchy rank.
AREAS = {"LGd": "LGN", "LP": "LP", "VISp": "V1", "VISl": "LM", "VISrl": "RL", "VISal": "AL", "VISpm": "PM", "VISam": "AM"}
# One plot colour per area, in AREAS order, so an area looks the same in every figure.
AREA_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Anatomical hierarchy score per area: Siegle et al. 2021, Fig. 2a, recomputed from Harris et al. 2019. Notebook 06 explains it.
HIERARCHY = {"LGd": -0.515, "VISp": -0.357, "VISl": -0.093, "VISrl": -0.059, "LP": 0.105, "VISal": 0.152, "VISpm": 0.327, "VISam": 0.441}
assert HIERARCHY.keys() == AREAS.keys()

# The OpenBLAS inside numpy 1.23's wheels multiplies matrices wrongly on some newer Intel CPUs (AVX-512), which silently
# ruins every decoding result. Check once, on a size that shows the bug, before anything is computed.
_a = np.random.default_rng(0).normal(size=(200, 200))
if not np.allclose(_a @ _a, np.einsum("ij,jk->ik", _a, _a)):  # einsum doesn't use the faulty library, so it is a fair reference
    raise RuntimeError("numpy's matrix multiply gives wrong answers on this CPU. Quit, then start Jupyter with "
                       "OPENBLAS_CORETYPE=Haswell set, e.g. `OPENBLAS_CORETYPE=Haswell jupyter lab`.")
del _a


def open_cache():
    # The default 20-minute limit covers the whole download, which fails on slow Wi-Fi.
    return EcephysProjectCache.from_warehouse(manifest=CACHE_DIR / "manifest.json", timeout=4 * 60 * 60)
