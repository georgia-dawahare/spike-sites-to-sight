"""Settings shared by the notebooks."""
from pathlib import Path

from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
# Only point this at a cache you can re-download: AllenSDK deletes a session file it fails to read.
CACHE_DIR = DATA_DIR / "allen_cache"
DERIVED_DIR = DATA_DIR / "derived"

# Records all eight areas, and is the smallest such file (2.2 GB). See notebook 01.
SESSION_ID = 755434585

# The eight areas in the plan, by Allen acronym. This order is a grouping, not hierarchy rank.
AREAS = {"LGd": "LGN", "LP": "LP", "VISp": "V1", "VISl": "LM", "VISrl": "RL", "VISal": "AL", "VISpm": "PM", "VISam": "AM"}


def open_cache():
    # The default 20-minute limit covers the whole download, which fails on slow Wi-Fi.
    return EcephysProjectCache.from_warehouse(manifest=CACHE_DIR / "manifest.json", timeout=4 * 60 * 60)
