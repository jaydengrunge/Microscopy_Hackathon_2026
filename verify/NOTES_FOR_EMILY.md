# Notes for Emily: what we did on the `andy` branch, and why

Written with Claude's help during Tuesday/Wednesday's session. Nothing in your files was changed.
Everything new is in `verify/`. Numbers below were produced by the scripts listed at the end, so you
can rerun and challenge any of them.

## Why we did this
We had poles and a calibration, but no independent way to say whether the tilt answers were right
(your own page is titled "Tilt Calibration Verification", so you ran into the same wall). So we
asked three things:
1. Does the pixel-to-angle scale agree with the physics, using several independent rulers?
2. Where does the remaining α/β error actually come from: pole detection, the calibration, or the labels?
3. What would it take to make this work for any material, not just AlGaAs/GaAs [110]?

## Branch state
- `andy` = `main` + merge of `origin/dev-emily` + from `origin/dev-jayden` only the CNN outputs
  (`tilt_results_cnn.csv`, `annotated_cnn/`, `restored/`, `haadf_restore/predictions.json`). No model code, no weights.
- New files: `verify/check_scales.py`, `verify/pole_uncertainty.py`, `verify/clean_calibration.py`, this note.
- Your `src/tilt_calibration.py` is untouched. `src/calibrate_kikuchi.py` (referenced by the README and
  `tests/test_calibrate_kikuchi.py`) is not on any branch we can see; the test fails on import until it is pushed.

## What we found (confidence in brackets)

**1. Instrument metadata exists in the unknown session's HAADF TIF** [solid]. `data/new_data/Unknown/Acquire HAADF UNKNOWN.tif`
(TIFF tag 34682) lists: 300 kV, camera length 0.115 m, convergence angle 24.46 mrad, STEM rotation -8.0 deg,
STEM rotation correction 103.5 deg, magnification 20000x. This matches the constants in your README.

**2. Pixel scale: α agrees with physics, β does not** [solid for α, solid that β differs]
- Disk radius: complete-circle fits only (arc >= 340 deg, rms < 0.5 px; n = 4) give R = 34.7 px, so 24.46 mrad / R = **0.706 mrad/px**.
  Partial-arc fits are unreliable (radii 21-48 px for arcs of 113-185 deg), so they are excluded.
- α slope: the pole moves 0.245-0.249 px per α unit, which equals 0.706 mrad/px if **1 α unit = 0.01 deg**. Agreement within a few percent.
- β slope: the pole moves 1.06 px per β unit, so 1 β unit = **0.043 deg** (bootstrap 68%: 0.040-0.047), about 4.3x the α unit.
  This agrees with your choice to fit β's scale from data; what we add is a physical reading of it.
- Band widths (49 bands, 14 images; FWHM, good to ~30%): median 7.5 px = 5.3 mrad. Bragg widths for (111),(002),(220),(113),(004) at 300 kV, a = 5.653 A
  are 6.0-13.9 mrad; 5.3 is just below that range but inside a +-30% window (4.2-18.1). Consistent with the α/disk scale; rules out the β-like scale
  (would give 1.2 mrad). Coarse test only; the median sits at the low end, which is worth a look if you know how Kikuchi band edges are conventionally measured.

**3. Pole detection is not the bottleneck** [solid]
- Resampling the Hough lines moves the pole 3-7 px (3.5 px near, 6.7 px for poles >= 100 px away). `find_centers.py`'s own sigma (median 2.9 px) is ~1.4x optimistic.
- The lines fan out widely (29-68 deg angular spread, uncertainty ellipse elongation <= 2), so far poles are not ill-conditioned.
- Raw-PNG Hough vs Jayden's enhanced-image Hough: median 2.9 px, max 10.8 px.

**4. Where the error lives** [solid as a description, cause unknown]
Forward leave-one-out (predict the pole offset from the stage label):
| subset | median error |
|---|---|
| α series alone (β = 288, 6 images) | 5.5 px |
| all images with β >= 288 (10 HAADF-out) | 5.3 px |
| everything (14 HAADF-out) | 21 px |

Pole offset minus the α-series prediction, grouped by β: the three β = 329 images agree within 3 px of each other regardless of α and the leftover
is **91 deg from the α axis** (so the axes are perpendicular, as for a double-tilt holder). The β = 302 image is also ~88 deg. The images at β = 214, 202 (x2)
leave vectors 35-44 deg off perpendicular, and the β = 183 image leaves ~nothing (it sits on the β = 288 line). Hough and the CNN agree on those poles, so it is
not the detector. Candidates: label errors, stage hysteresis/backlash late in the session (those images were taken ~23:23-23:30), or nonlinearity outside the calibrated range.

**5. Clean-subset calibration** [solid for what it fits; accuracy is optimistic]
Fit on the 12 images with β >= 288 (chosen after seeing item 4, which biases the error low): α 0.249 px/unit, β 1.062 px/unit, axes 89-90 deg apart (unconstrained fit),
**aligned position at α -283, β +287** label units. Leave-one-out: pole 5.3 px; tilt **alpha +-16 units (0.17 deg), beta +-5 units (0.22 deg)**.
All-images accuracy is still about +-0.6 deg in α (earlier numbers), so quote both.

**6. The `-267 +183` pair** [likely, unconfirmed]. Both twins' poles imply (α, β) = (-284, +287) and (-288, +285), i.e. β about 103 higher than labelled. A typo `+183` for `+283`
fits. The other three low-β images (202, 202, 214) do not fit a constant offset and are outside the calibrated range, so we cannot tell label error from extrapolation.

**7. HAADF-in and the CNN** [solid]
- The three known HAADF-in images agree with their HAADF-out twins within 0.4-2.7 px.
- The CNN's uncertainty is <= 10 px for all 14 known images whose pole is <= 77 px from the disk, and 70-102 px for all 4 images with poles >= 121 px away
  (the three `-791` images and the HAADF-out unknown). `find_centers.py --cnn` falls back to the symmetry method above 15 px.
- For HAADF-out images the CSV pole comes from Hough, and the CNN was trained to copy Hough, so a CNN/Hough disagreement there is a CNN miss, not evidence against Hough.

**8. The unknown pair** [unresolved]
- `23.32.22` (HAADF-in) is unusable: CNN uncertainty 84 px, so the CSV falls back to symmetry. `23.33.54` (HAADF-out) gives a Hough pole 124 px from the disk (+-7 px).
- Their CSV poles differ by 124 px. Whether they are the same stage position is **unconfirmed**: the filenames and timestamps fit the known in/out pairs, but two image-registration
  tests we tried could not separate same-tilt from different-tilt pairs, so we withdrew our earlier claim that they match.
- Preliminary correction for `23.33.54` (calibration in item 5): **d_alpha -4.1 deg, d_beta -2.9 deg**, formal +-0.3-0.4 deg, but α is 202 units outside the calibrated
  range. Indicative only.

## Claims we made earlier and withdrew
- "The two unknowns are the same tilt": the metric we used did not discriminate.
- "The CNN's 70 px uncertainty shows Hough is overconfident": the CNN is trained to copy Hough.
- "Bands are nearly parallel, so far poles are ill-conditioned": not supported (item 3).
- "Disk radius ~31 px": partial-arc fits; complete circles give ~34.7 px.

## Questions for you
1. Is the β unit really ~0.04 deg, and why? Does your `fit_beta_scale` reproduce ~1.06 px/unit on the β >= 288 images?
2. Axis angle: we measure the α direction 11.5 deg from image -y; you fitted -14.5 deg; `103.5 - 90 = 13.5`. Is the STEM rotation correction the right metadata, and what is the sign convention?
3. Is the 24.46 mrad semi-angle the right value for the FluCam disk? (The α agreement suggests yes.)
4. Can you push `src/calibrate_kikuchi.py`?
5. Any idea why the β < 288 images move off-axis (hysteresis? a reset of the holder)?

## Questions for Rosa
Is β in the same units as α? Is `-267 +183` a typo for `+283`? Were the β < 288 images taken after the holder was moved or reset? Are the three UNKNOWN files one stage position?

## Not done yet
- Forward Kikuchi simulator (predict band angles/widths from a CIF + zone axis) for new materials, and a synthetic round-trip test.
- Label-leak test (strip tilts from filenames; results must not change) and a band-angle test (inter-band angles should match [110]).
- Folding any adopted calibration into `src/tilt_calibration.py` (only with your agreement).

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install scipy scikit-image matplotlib pillow
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl
python -W ignore verify/check_scales.py          # scale rulers, twins, leave-one-out
python -W ignore verify/pole_uncertainty.py      # pole noise + where the error lives
python -W ignore verify/clean_calibration.py     # clean-subset calibration + unknown preview
```
