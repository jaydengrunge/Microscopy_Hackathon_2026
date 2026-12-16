# Kikuchi line identification for on-axis alignment: method, results, limits

Team Kikuchi Kikuchi Coo. Challenge 1.28 (Rosa E. Diaz, Roy D. Pena, Purdue). Draft with real numbers; items marked **[TODO owner]** are waiting on someone.

## 1. What we built
A pipeline that takes one FluCam Kikuchi pattern of AlGaAs/GaAs near [110] and returns how far, and which way, to tilt alpha and beta to centre the zone axis, with an uncertainty and quality flags.
```
raw image -> disk + HAADF check -> contrast enhancement -> pole (band convergence point) -> pole offset from disk centre -> alpha/beta correction
```
Run it with `python -m src.pipeline --image <file.emi>` (single entry point); `--all` runs every image.

## 2. Method
- **Disk and HAADF state.** The bright central disk is found per image; the HAADF detector blocks the outer pattern in some images, which changes the method.
- **Pole, HAADF out (14 known, 1 unknown).** Hough lines on a flat-field-enhanced image, intersected by a robust least-squares fit. Resampling the lines moves the pole 3-7 px.
- **Pole, HAADF in (3 known, 1 unknown).** A UNet++ (resnet34) trained to reproduce the HAADF-out pole from the visible ring, combined with a symmetry method; confirmed against held-out pairs (leave-one-pair-out error 7.0, 11.8, 1.5 px). **[TODO Jayden: confirm and describe]**
- **Pixel to angle.** The disk radius corresponds to the 24.46 mrad convergence semi-angle (from the TIF metadata), using Evangeline's per-image core-edge radius (30.8 px median over 17 images, 9 of them good to under 1 px; `dev_evangeline/disk_radius.csv`), giving 0.794 mrad per pixel (22.0 px per degree). Emily's circle fits (34.7 px) lock onto the diffuse shoulder. Degrees carry a +-12% scale uncertainty from this choice; the stage-unit corrections do not. Checked three other ways (section 4).
- **Pole offset to tilt.** A linear map with perpendicular alpha and beta axes, fitted on the known images; correction = aligned position minus implied current tilt, reported in stage-readout units (what an operator dials) and in inferred degrees.

## 3. Results
Figures: `results/predicted_vs_known.png`, `results/tilt_map.png`; table: `results/predictions.csv`. Detected bands and pole per image: `data/processed/*/kikuchi/annotated_cnn/`.

| Held-out accuracy (own label never used) | alpha | beta |
|---|---|---|
| 12 images the calibration is built on, leave-one-out | 16 units (0.19 deg) | 5 units (0.25 deg) |
| All 17 known images, one calibration (leave-one-out) | 0.74 deg | 1.06 deg |
| The 5 last-acquired images, which do not fit (set aside) | 1.7 deg | 3.6 deg |

Degrees assume the 30.8 px radius and carry an extra +-12% scale uncertainty; beta degrees are inferred true tilt (section 5, point 1).

**Headline: the 12 consistent images** (all acquired 22:42-23:21; the five set aside are discussed in section 5). Each is predicted by a calibration fitted without it. After applying our correction the median remaining tilt error is **0.24 deg** and the worst **0.58 deg**; 92% are within 0.5 deg. A held-out pole is predicted from its tilt to 5.3 px median. Poles under 100 px from the disk do best (0.17 / 0.15 deg alpha / beta, n=9); poles beyond 100 px are slightly worse (0.22 / 0.42 deg, n=3). Extrapolating alpha 100-250 units past the training range costs 0.24-0.38 deg; extrapolating beta past the three observed values is the weak spot (about 1.2 deg). (`verify/clean_performance.py`)

**Unknown `23.33.54`:** lower alpha by **409 +- 43 units (-4.6 +- 0.5 deg)** and beta by **68 +- 19 units (about -3.3 +- 0.9 deg inferred true tilt)**, each with a further +-12% from the degree scale. Its pole is 125 px from the disk centre.
Across four independent calibrations (ours, Emily's, all-images, Evangeline's blind-validated pipeline) alpha ranges from -274 to -454 units and beta from -68 to -216 units, so quote alpha as about -409 units (range -274 to -454). Evangeline's is lowest, probably because the odd images at alpha +75 and +134 sit in her training set (unconfirmed).
Alpha is beyond this session's calibrated range, but extrapolation tests cost only 0.2-0.3 deg at 100-250 units and the earlier session is linear to +312.
**Risk:** the unknowns were acquired at 23:32-23:33, two to three minutes after the set-aside images (23:23-23:30). If the drift behind those images persisted, our calibration, built on images up to 23:21, may not apply to them; fitting the set-aside group alone (a poor fit) would give -571 / +78 units instead of -409 / -68. We cannot tell which regime the unknown is in, so we report -409 / -68 as the best estimate with this caveat.
The beta correction depends on the calibration used: -68 (clean), -86 (Evangeline), -126 (Emily's fit), -216 (all images) units. **`23.32.22` (HAADF in) is not usable:** the network's own uncertainty is 84 px.
Headline calibration and conventions confirmed by Emily.

## 4. How we checked it
- **Four pixel-to-angle scales** (`results/scale_agreement.png`): disk radius (0.794 mrad/px), alpha slope (0.706, 11% apart) and band widths (coarse) agree; the beta slope (0.164) does not.
- **Independent session** (`results/two_sessions.png`, `data/old_data`): alpha reproduces (0.267 vs 0.249 px/unit, axis 99.1 vs 100.4 deg). Beta does not (-0.60 vs +1.06 px/unit).
- **Label leak test** (`verify/leak_test.py`, 13 checks): predictions do not depend on the image's own label; a deliberately leaky predictor is caught; shuffled labels are far worse (2960 / 210 vs 16 / 5 units).
- **Pole noise vs actual error:** line resampling gives 3-7 px; the rest of the error comes from the labels, not the detector.
- Reproduce: `verify/check_scales.py`, `pole_uncertainty.py`, `clean_calibration.py`, `extrapolation_tests.py`, `old_data_check.py`, `leak_test.py`, `clean_performance.py`, `make_figures.py`.

## 5. Limitations (state these plainly)
1. **Beta is unexplained.** The stage reads 0.01 deg per unit on both axes (TIF metadata), but beta moves the pattern about 4.3x more than alpha, with the opposite sign and a different size in an earlier session. Beta needs recalibrating per session; alpha transfers.
2. **The last five images** (23:23-23:30, beta 183-214) do not follow the earlier ones, and we set them aside. Our working explanation is stage drift and hysteresis after the beta direction reversed (288 -> 329 up to 23:21, then down to 214/202/183; alpha reversed after 23:24); it is a hypothesis, not proven. Evidence: the 12 earlier images obey one relationship to about 1 px from 22:42 to 23:21 (a control split at 23:00), while the five are not a shifted copy of it (one fitted offset leaves 37 px of scatter against 4 px) and are not consistent with each other (22 px residual fitted alone). The grouping was found from the data, so the clean-set accuracy is optimistic; the all-image numbers (alpha 0.74, beta 1.06 deg) are the cautious ones. The unknown images were acquired right after the set-aside group (see section 3).
3. **The network is unsure when the pole is more than about 120 px from the disk,** which includes the HAADF-in unknown. Hough is used there.
4. **We could not confirm the two unknown images share one stage position,** and we did not read any tilt metadata in the unknown files.
5. **Scale uncertainty:** one alpha unit is 0.0113 deg by the disk radius against 0.0100 deg on the stage display (11% apart; unexplained). We therefore state every degree value with +-12%. Stage-unit corrections are unaffected.
6. One crystal and one session; the beta calibration is specific to it.

## 6. What carries over to other crystals
Carries over: the pixel scale from disk radius and convergence angle, the Bragg band widths from kV and lattice, and the alpha axis direction to about 3 deg (metadata 103.5 deg vs measured 100.4 deg).
Needs per-holder calibration: the beta response and the rotation/sign conventions.

## 7. Open items
- **[TODO Katie]** independent polar-band pole finder; compare held-out error and try `23.32.22` (`katie_code/pole_polar.csv`).
- **[TODO Evangeline, optional]** closed-loop simulation for the digital-twin deliverable.
- **Done (Jayden):** trained and ran the network on an A100. The CNN path was rerun independently on CPU through `python -m src.pipeline --all --detector cnn`: all 19 poles reproduce his CSV (HAADF-in exactly, HAADF-out median 0.6 px, max 3.3 px).
- **[TODO Jayden, optional]** does anything use the segmenter masks (`unetpp_annotate.py`)? The pole numbers do not.
- **Done (Emily):** confirmed the 30.8 px disk radius, the calibration and the sign conventions.
- **Done (Evangeline):** disk radius and centres for all 17 known images; blind validation (`dev_evangeline/validation/`) agrees with our leak test.
