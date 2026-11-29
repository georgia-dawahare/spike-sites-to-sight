# Multi-regional decoding over time in the mouse visual system

We ask how early after a natural image appears each part of the mouse visual system carries enough spikes to tell which image it was. We use the Allen Visual Coding Neuropixels dataset.

## Draft QDAFI

- **Q:** How soon after a natural image appears can each area of the mouse visual system tell which image it is?
- **D:** We measure how accurately a decoder identifies which of 118 natural images was shown (y), using spikes from only the first t milliseconds after the image appears (x, from 10 to 250 ms). We do this separately for the thalamus (LGN, LP) and six visual cortex areas, in Allen Neuropixels recordings.
- **A:** Assumption: if visual areas work like a relay, an area can only know what's on screen after the areas feeding it do, and neurons' response delays already grow step by step along the hierarchy (Siegle et al. 2021). Prediction: the time at which image identity becomes readable should grow with each area's rank in the hierarchy, and may lag behind response onset, because the first spikes may signal only that something changed, not what it is.
- **F (predicted, nothing run yet):** information arrives first in LGN and V1 and later in higher areas, trailing each area's first spikes by some tens of milliseconds.
- **I:** If confirmed, the timing of information, not just of spikes, follows the hierarchy. If higher areas turn out as fast as V1, that would fit the thalamus feeding several cortical areas in parallel rather than one chain.

## Setup

```
conda env create -f environment.yml
conda activate spike-sites-to-sight
jupyter lab
```

Then open `notebooks/01_check_session.ipynb`. The first run downloads about 1.7 GB into `data/` (gitignored).

## Layout

- `environment.yml`: the conda environment
- `notebooks/01_check_session.ipynb`: loads one session and checks the facts the plan depends on
- `data/`: Allen cache (not tracked by git)
