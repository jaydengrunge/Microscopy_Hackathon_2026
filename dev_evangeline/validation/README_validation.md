# Blind validation of the Kikuchi tilt pipeline

Purpose: confirm that the pipeline recovers stage tilt **from the image pixels**,
not from the ground-truth tilt written in each filename. We strip the label from
the inputs, run the algorithm blind, and compare its predictions to the truth we
held aside.

## What counts as "the facts"

The ground-truth tilts encoded in the original filenames, e.g.
`22.42.59 FluCam -308 +288.png` -> alpha = -3.08 deg, beta = +2.88 deg
(filename numbers are centidegrees). These are the only truth we have, and they
are what the pipeline is validated against.

## The leakage channel we close

The pipeline reads the processed PNGs under
`data/processed/<split>/kikuchi/full/` and gets the tilt **only** from the
filename, via `parse_tilt(path.stem)` in `src/find_centers.py` and
`dev_evangeline/run_pipeline.py`. It never reads embedded image metadata. We
confirmed the PNGs carry no tilt in any text/time chunk (only IHDR + IDAT), so
the filename is the sole channel into the current code. The raw TIFs additionally
carried FEI/TIA private tags (0x877a / 34682 and 0xffaa-0xffac); those are
stripped in the blinded raw copies for thoroughness, though the current pipeline
never reads them.

## The blinded dataset (already built)

- `blind_png/img_000.png ... img_017.png` — the 18 known processed PNGs, renamed
  to neutral IDs in shuffled order, metadata stripped (`convert -strip`), file
  mtimes normalized. These are the only inputs the blind run sees.
- `blind_raw/raw_000.* ...` — the 22 raw known files (TIF/JPG) from
  `data/new_data/TIF Files Known`, neutral-named and metadata-stripped. EMI/SER
  are proprietary and were not present in the known-truth raw folder, so none
  needed copying there. Provided for completeness; not consumed by the pipeline.
- `key_mapping.csv` — SECRET key: `blind_id, original_name, alpha_true_deg,
  beta_true_deg, is_duplicate_frame`. This is the only place truth lives for the
  blind run. Keep it out of the blind_png folder.
- `raw_key_mapping.csv` — the equivalent key for the raw copies.

`23.29.09 FluCam 00` (img_008) is flagged `is_duplicate_frame = yes`: per the
project notes it duplicates `-267 +183` and is not a real (0,0) tilt, so it is
excluded from both training and scoring.

## How the blind run works (leave-one-out)

Calibration genuinely needs labels, so we use file-level leave-one-out:

1. Detect disk + pole on every blinded PNG using the pipeline's own detection
   functions (`find_disk`, `shadow_radius`, `find_pole`, `symmetry_pole`).
   Detection sees pixels only — no filename parsing.
2. For each image, fit the data-driven 2x2 + bias calibration
   (`fit_calibration_matrix` + the same MAD outlier rejection as
   `run_pipeline.fit_robust`) on **all other** trainable images, taking their
   labels from the key.
3. Predict the held-out image's absolute tilt from its pixel offset, then reveal
   its true tilt from the key and record the error.

Because the held-out image's label is never in the fit and never in its filename,
a correct prediction can only come from the pixels.

"Trainable / in-scope" = known tilt, HAADF out, >= 6 supporting lines, not the
duplicate frame. HAADF-in and low-line images are still predicted (using the full
trainable pool) and reported, but excluded from the headline accuracy because
they are never training candidates.

## Running it

    python dev_evangeline/validation/validate_blind.py

Outputs `blind_validation_results.csv` and prints per-axis RMS and max abs error.

## How to read the result

- Headline: alpha / beta RMS and max |error| in degrees over the in-scope images.
- Sanity thresholds: the pipeline's own leave-one-out RMS (printed by
  `run_pipeline.py`) is the number to beat/match. If the blind RMS is close to
  it, there is no filename leakage and the facts hold up. A blind RMS much worse
  than the in-pipeline LOO would indicate the pipeline had been benefiting from
  the label somewhere.
- Per-image errors let you spot any single image (e.g. a detection failure)
  dominating the RMS.
