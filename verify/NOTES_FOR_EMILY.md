# Notes for Emily

We checked whether the tilt answers are physically right and where the error comes from. Nothing of yours was changed.
New code is in `verify/` and `src/predict_tilt.py` (`--calibration emily` calls your `calibrate_from_csv`).

## What we found
1. **α matches the physics.** Disk radius 34.7 px (complete-circle fits only) with 24.46 mrad gives 0.706 mrad/px. The α slope gives the same if 1 unit = 0.01 deg.
2. **β doesn't.** β moves the pole 1.06 px/unit, about 4.3x α. The filename numbers are stage readouts in 0.01 deg on both axes
   (known HAADF TIFs say `Stage A -3.08, B +2.88` for `-308 +288`), so the pattern moves as if the true β tilt were ~4.3x the displayed value.
   The two axes are perpendicular (89-90 deg). It is not a camera effect: the disk is round (axis ratio 1.006-1.011 on the four images with a complete edge).
3. **Pole detection is fine** (3-7 px). The error comes from the labels. On the 12 images with β >= 288 the pole is predicted to 5 px
   (+-0.17 deg α, +-0.22 deg β). On all images it is ~21 px. The five β < 288 images (202, 202, 214, 183 x2) don't follow the rest;
   `-267 +183` behaves like `+283`.
4. **Unknown `23.33.54`:** Δα about -4.1 deg. Δβ is -68 / -126 / -216 readout units depending on the calibration (clean / yours / all).
   α is outside the calibrated range. `23.32.22` is not usable (CNN too uncertain), and we could not confirm the two unknowns are one stage position.

5. **An independent session (`data/old_data`, `verify/old_data_check.py`).** α reproduces: 0.267 vs 0.249 px/unit, axis 99.1 vs 100.4 deg, linear to α = +312.
   β does not: over β -89..+45 the pole moves -0.6 px/unit along the same axis where the new session gave +1.06 (opposite direction, smaller size), and the response turns back past β ~ +55.
   So β needs a calibration per session, while α transfers. We use the local slope for the unknown (same session, β next to the 288-329 window) and quote a wider β uncertainty (~+-20 units).

Caveat: the β >= 288 subset was chosen after seeing the data, so its accuracy is optimistic. All-image leave-one-out is +-0.66 / 0.95 deg.

## Open questions (nobody we can reach knows; we report them as limitations)
1. Is a ~4.3x β under-read plausible for this holder?
2. What could make the β 183 / 202 / 214 images move off-axis (backlash, hysteresis)? Is it OK to leave them out? They are the last five images acquired
   (23:23-23:30, after the β = 329 excursion); everything before 23:22 is consistent. Did anything change around then?
3. α axis direction: we measure 100.4 deg (image coords), the metadata correction is 103.5, yours is about 104.5. Sign convention?
4. Can you push `src/calibrate_kikuchi.py`? The README and a test import it, but it is on no branch.

## Run it
```bash
python -W ignore verify/check_scales.py          # scale checks
python -W ignore verify/clean_calibration.py     # calibration + unknown preview
python -m src.predict_tilt --all                 # corrections for every image
```
