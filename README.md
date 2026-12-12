# Multi-regional decoding over time in the mouse visual system

We ask how early after a natural image appears each part of the mouse visual system carries enough spikes to tell which image it was. We use the Allen Visual Coding Neuropixels dataset.

## Draft QDAFI

- **Q:** How soon after a natural image appears can each area of the mouse visual system tell which image it is?
- **D:** We measure how accurately a decoder identifies which of 118 natural images was shown (y), using spikes from only the first t milliseconds after the image appears (x, from 10 to 250 ms). We do this separately for the thalamus (LGN, LP) and six visual cortex areas, in Allen Neuropixels recordings.
- **A:** Assumption: if visual areas work like a relay, an area can only know what's on screen after the areas feeding it do, and neurons' response delays already grow step by step along the hierarchy (Siegle et al. 2021). Prediction: the time at which image identity becomes readable should grow with each area's rank in the hierarchy, and may lag behind response onset, because the first spikes may signal only that something changed, not what it is.
- **F (predicted, nothing run yet):** information arrives first in LGN and V1 and later in higher areas, trailing each area's first spikes by some tens of milliseconds.
- **I:** If confirmed, the timing of information, not just of spikes, follows the hierarchy. If higher areas turn out as fast as V1, that would fit the thalamus feeding several cortical areas in parallel rather than one chain.

## Planned experiments

1. **Decoding over time (core):** decoding accuracy against time after image onset, per area.
2. **Latency and jitter:** when each area first fires after a flash, how much that varies, and how far image identity trails it.
3. **Repeats (optional):** whether seeing an image a few presentations earlier changes response size and timing.

## Setup

```
conda env create -f environment.yml
conda activate spike-sites-to-sight
jupyter lab
```

If a notebook stops with "numpy's matrix multiply gives wrong answers on this CPU", quit Jupyter and start it again with `OPENBLAS_CORETYPE=Haswell jupyter lab`. (numpy 1.23's built-in math library has a bug on some newer Intel processors that silently gives wrong results.)

If you made the environment before, run `conda env update -f environment.yml` after pulling, so it picks up new packages (scikit-learn, from notebook 10 on).

Then open `notebooks/01_check_session.ipynb`. The first run downloads about 2.2 GB into `data/` (gitignored); notebook 02 downloads the other five sessions, about 13 GB in all.

## Layout

- `environment.yml`: the conda environment
- `notebooks/project.py`: settings the notebooks share (sessions, areas, cache location)
- `notebooks/decoding.py`: the nearest-centroid and logistic regression decoders (and the right image's rank for every showing), data loading, timing measures and the shuffle and hierarchy tests the decoding notebooks share
- `notebooks/01_check_session.ipynb`: loads one session and checks the facts the plan depends on
- `notebooks/02_spike_counts.ipynb`: counts spikes in 10 ms bins for every natural-image presentation in all six sessions and saves them to `data/derived/`
- `notebooks/03_pilot_decoding.ipynb`: pilot of experiment 1, decoding the image from LGN and V1 over growing time windows
- `notebooks/04_decoding_all_areas.ipynb`: experiment 1, decoding over time in all eight areas of all six sessions (20 units each, 100 random picks); saves the accuracies to `data/derived/`
- `notebooks/05_information_onset.ipynb`: experiment 1, when each area first beats luck (shuffled-label threshold), with time to half, within and across sessions; saves the onsets to `data/derived/`
- `notebooks/06_hierarchy.ipynb`: experiment 1, whether onset grows with each area's anatomical hierarchy score (Siegle et al. 2021), within each mouse, with firing rate as a control
- `notebooks/07_previous_image.ipynb`: experiment 1 control, how much each area still carries the previous image, and whether same-image repeats shift the onsets; saves the previous-image accuracy to `data/derived/`
- `notebooks/08_unit_counts.ipynb`: experiment 1 control, onsets and the hierarchy trend with 10 and 40 units per area instead of 20
- `notebooks/09_running.ipynb`: experiment 1 control, onsets and the hierarchy trend using only showings when the mouse was still, against a matched random set
- `notebooks/10_logistic_regression.ipynb`: experiment 1 with logistic regression as the decoder (penalty chosen on the pilot session), compared with nearest-centroid on the same units; saves the results to `data/derived/` (about 40 minutes)
- `notebooks/11_figure1.ipynb`: draws the paper's Figure 1 (accuracy over time, onset against hierarchy, previous vs current image) from saved results; writes `figures/fig1.pdf` and `figures/fig1.png`
- `notebooks/12_flash_latency.ipynb`: experiment 2, part 1: response latency and spike-timing jitter to full-field flashes, per area and per unit; checks against Siegle et al. (2021); writes `figures/fig2ab.pdf` and `.png`
- `notebooks/13_response_gap.ipynb`: experiment 2, part 2: response onset to natural images per unit and area, the gap to experiment 1's information onset within each mouse, and Figure 2C (`figures/fig2c.pdf` and `.png`)
- `notebooks/14_repeat_size.ipynb`: experiment 3, part A: how much a recent repeat of the same image shrinks each area's early (30-80 ms) and late (80-250 ms) response, and how fast that fades with distance (τ); writes Figure 3A and 3B (`figures/fig3ab.pdf` and `.png`) (about 10 minutes)
- `notebooks/image_features.py`: properties of the natural images (brightness, contrast, edges at pixel and mouse scale, dark share, orientation bias, distinctiveness, screen change between images, contrast in coarse, medium and fine spatial-frequency bands), measured on the images as shown and blurred to mouse acuity
- `notebooks/image_speed.py`: per-image decoding speed (time to half from the measured guessing level) and the shuffle tests that notebooks A to D share
- `notebooks/A_image_properties.ipynb`: the first of the lettered notebooks A to D, an added question rather than one of the planned experiments: whether some images become readable sooner than others, and whether the image properties predict it, alone, at equal response strength and with the other properties held fixed; also whether a bigger screen change from the previous image speeds up a single showing. Uses notebook 04's units; saves per-image and per-showing rank scores and the image properties to `data/derived/` (about 25 minutes)
- `notebooks/B_coarse_to_fine.ipynb`: B: which scale of detail goes with later reading (contrast split into coarse, medium and fine spatial-frequency bands), and how the lag unfolds over time; reads A's results (about 5 minutes)
- `notebooks/C_unit_halves.ipynb`: C: A and B's main tests repeated with each area's units split into two halves with no unit in common (about 5 minutes)
- `notebooks/D_logistic_regression.ipynb`: D: the same tests with the logistic regression decoder (notebook 10's penalty, 5 picks), against nearest-centroid on the same picks (about 45 minutes the first time, then 2)
- `figures/`: figures for the paper and talk
- `data/`: Allen cache and derived arrays (not tracked by git)
