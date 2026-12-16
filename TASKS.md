# Team tasks (Wed afternoon to Thu 12:00 freeze, submit by 1:00 PM)

Where things are: branch `andy` has the single-entry pipeline (`src/pipeline.py`), the tilt step (`src/predict_tilt.py`) and checks (`verify/`).
Background and open questions: `verify/NOTES_FOR_EMILY.md`.

## Get set up
```bash
git fetch
git checkout -b <yourname>-work origin/andy      # new branch from andy; don't edit andy itself
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install scipy scikit-image matplotlib pillow opencv-python-headless
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl
python -W ignore -m src.pipeline --all           # should print 19 images and an unknown correction of about -409 / -68 units
```

## The plug-in interface
Any detector writes a CSV with columns `name, disk_x, disk_y, pole_x, pole_y` (optional: `pole_sigma_px, method`), one row per image name
(see `data/processed/tilt_results_cnn.csv` for the names). Then:
```bash
python -W ignore -m src.predict_tilt --all --poles your.csv
```
**Baseline to compare against** (Hough poles): held-out error on the 12 clean images is 16 units alpha / 5 units beta (0.17 / 0.22 deg);
unknown `23.33.54` gets d_alpha -409, d_beta -68 units.

## Katie: a third, independent pole finder
- Use your polar-band method to get a pole for all 19 FluCam images. Use `find_centers.find_disk` for the disk centre.
- Save `katie_code/pole_polar.csv` in the interface above (method = `polar`).
- Report: held-out error vs the baseline, and the per-image distance to the Hough pole.
- Bonus: what pole do you get for the HAADF-in unknown `23.32.22`? (The CNN cannot handle it.)

## Evangeline: a trustworthy disk radius and centre
- Why: our degree conversion uses the radius, and it is ambiguous (about 31 px by half-max vs 34.7 px from Emily's circle fits, which worked on only 4 of 17 images; a 10% swing).
- Give a radius and centre with an uncertainty for every image, including ones where bands cut the edge.
- Save `dev_evangeline/disk_radius.csv`: `name, disk_x, disk_y, radius_px, radius_sigma_px, method`.
- Check: the radius should be roughly constant across images (same optics). Report the spread and compare with `find_disk` and Emily's `disk_measurements.csv`.

## Optional, whoever finishes first: closed-loop simulation
Challenge's optional deliverable. Simulate a stage: start at a tilt, generate the pole offset from the calibration plus noise (about 5 px), apply our correction,
repeat. Count the steps to get within 0.3 deg, and show what happens if the beta factor is off by 20%.

## Emily
Confirm the headline calibration (`clean`, shown next to `all` and `emily`), check the alpha/beta sign conventions and the axis rotation (we measure 100.4 deg, metadata 103.5),
and draft the method and limitations paragraph for the writeup.

## Jayden
- Install torch and run `python -m src.pipeline --all --detector cnn` on the GPU machine; it should reproduce your `tilt_results_cnn.csv` poles. Send us the output.
- Does anything use the segmenter's masks (`unetpp_annotate.py`)? Can you export line coordinates?

## Andy
Commit and push `andy`, run the CNN check once torch is installed, results package (CSV + predicted-vs-known figure), and assemble the writeup.

## Ground rules
Put your outputs in your own folder, don't edit other people's files, push your branch, and tell Andy when something is ready.
First results by 6 PM Wednesday, final by 9 AM Thursday. Nothing merges after 12:00 Thursday.
