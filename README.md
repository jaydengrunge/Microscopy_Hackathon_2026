# Microscopy Hackathon 2026

Project repository for team Kikuchi Kikuchi Coo from the 2026 Microscopy Hackathon.

## 1.28. Kikuchi Line Identification for On-Axis Crystal Alignment
*Challenge submitted by Rosa E. Díaz and Roy D. Peña, Purdue University*

### Background & motivation
High-resolution (S)TEM imaging of a crystal only works well when a low-index **zone axis** is aligned parallel to the electron beam; even small misalignments (fractions of a degree) blur atomic columns and distort contrast. Operators find the zone axis using **Kikuchi patterns**: electrons that are inelastically scattered inside the crystal and then Bragg-diffracted by lattice planes form pairs of bright/dark lines (bands). Each band corresponds to a set of lattice planes, and the band width scales with the Bragg angle (∝ 1/d<sub>hkl</sub>). Where several bands intersect lies a **pole** (a zone axis). Because Kikuchi lines are fixed to the crystal, not the beam, they move rigidly as the specimen is tilted. This makes them a precise "map" of crystal orientation.

In practice, an operator reads this map by eye and iteratively adjusts the α and β tilts of a double-tilt holder until the pole is centred. This is slow, subjective, and depends heavily on experience. Automating band/pole detection and tilt estimation would speed up alignment, make it reproducible, and is a step toward autonomous microscopes.

### Challenge
Before taking a high-resolution STEM image of a single crystal, the operator tilts the sample until a zone axis is parallel to the electron beam. Reading Kikuchi lines and adjusting the double-tilt holder by hand is slow and depends on experience. Develop a method that takes a Kikuchi pattern recorded at an unknown tilt, identifies the bands and poles, and reports how far and in which direction to tilt to reach the zone axis.

### Input
- Experimental FluCam images of Kikuchi patterns from AlGaAs/GaAs, recorded at a range of known α and β tilts around the [110] zone axis.
- Metadata with the crystal structure, accelerating voltage, and camera length.

### Expected output
- Detected Kikuchi bands and pole position in each pattern.
- Estimated α and β tilt corrections, including direction and uncertainty, evaluated against the known tilts.
- *Optional:* a closed-loop test in a TEM digital twin that reaches the zone axis in as few tilt steps as possible. No physical goniometer movement is required.

**Dataset:** <https://doi.org/10.5281/zenodo.25202751>
**Contact:** Rosa E. Díaz (<rdiazri@purdue.edu>)

## Repository layout
```
data/                 see data/README.md for a full index
  raw/                the dataset as received: known/, unknown/, tif_exports/, removed_duplicates/
  processed/          images and the trained network derived from raw/ (regenerable)
  tables/             every CSV the code reads or writes (tilt_results_cnn.csv is the detector output)
src/
  pipeline.py           raw image -> detector -> tilt correction (single entry point)
  predict_tilt.py       pole offset -> alpha/beta correction with uncertainty and flags
  make_report.py        predictions CSV and the two headline figures
  find_centers.py, enhance.py, haadf_restore.py, unetpp_annotate.py   detectors (Hough, UNet++)
  tilt_calibration.py, measure_disk_radius.py                         calibration and disk radius
  load_data.py, visualize_data.ipynb                                  loaders, view and export images
  verify/               checks and figure scripts (run as: python -m src.verify.<name>)
results/                headline figures and predictions.csv; exploratory/ holds earlier calibration analysis
requirements/           base.txt (core) and cnn.txt (adds torch for the UNet++ networks)
WRITEUP.md              method, results and limitations
```

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # add: pip install -r requirements/cnn.txt   for the UNet++ HAADF-in detector
python -m src.pipeline --image "data/raw/unknown/23.33.54 FluCam UNKNOWN.emi"
python -m src.pipeline --all               # every FluCam image; add --detector cnn for the network
python -m src.make_report                  # predictions.csv and figures in results/
python -m src.verify.leak_test             # one of the checks in src/verify/
```

Filenames contain the stage tilts **α then β** (e.g. `FluCam -308 +288`); the stage displays 0.01° per unit on both axes (confirmed by the stage readout stored in the HAADF TIF metadata). The α scale agrees with the physics, but β moves the diffraction pattern about 4.3× more than its readout suggests; see `WRITEUP.md` (limitations) for how we handle that. Files labelled `UNKNOWN` are for validating the tilt-estimation algorithm.

## License
Our code and figures are released under the [MIT License](LICENSE). The data in `data/raw/`, and files derived from it, come from the "Kikuchi patterns" dataset by Rosa E. Díaz and Roy D. Peña (Purdue University), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): please credit the authors and cite <https://doi.org/10.5281/zenodo.25202751>. See `data/README.md`.
