# Data index

Everything the code reads or writes lives here. Tilts in filenames are **alpha then beta**, in stage-readout units (0.01 deg per unit on the stage display).

```
data/
  raw/         the dataset as received (read-only; never edit)
  processed/   images and model files derived from raw/ (regenerable)
  tables/      every CSV the code reads or writes
```

## Source and license
The raw data (`raw/`) is the "Kikuchi patterns" dataset by **Rosa E. Díaz** and **Roy D. Peña** (Purdue University), supplied for challenge 1.28 of the 2026 Microscopy Hackathon: <https://doi.org/10.5281/zenodo.25202751>. It is licensed **CC BY 4.0** (<https://creativecommons.org/licenses/by/4.0/>), which allows reuse with credit. If you reuse it, credit the authors and cite the DOI.
Files derived from it (`processed/`, `tables/`, and the trained network in `processed/haadf_restore/`) carry the same attribution requirement. The repository's MIT license covers our code and figures only, not this data.

## raw/ (609 MB)
| Folder | Contents |
|---|---|
| `known/` | 24 `.emi` + 6 `.ser`: FluCam Kikuchi patterns (tilt in the filename) and Scanning Acquire HAADF images |
| `unknown/` | The validation set (tilt hidden): `23.32.22` (HAADF in) and `23.33.54` (HAADF out) FluCam patterns, a Scanning Acquire `.emi/.ser`, and TIFs. `FluCam CCD UNKNOW.tif` is a typo'd duplicate of `FluCam CCD UNKNOWN.tif` |
| `tif_exports/` | TIF/JPG exports of the known images. The `Acquire HAADF*.tif` files embed the stage readout (`Stage A/B`), kV, camera length and convergence angle |
| `removed_duplicates/` | A duplicate acquisition of `22.44.39 ... -308 +288` (no aperture) |
| `README_from_Rosa.txt` | The organisers' note on the dataset |

## processed/ (523 MB)
| Folder | Contents | Made by |
|---|---|---|
| `known/kikuchi/full/`, `unknown/kikuchi/full/` | 8-bit log-stretch view of each FluCam frame. **The input the detectors read.** | `src/visualize_data.ipynb` (export cell) |
| `*/kikuchi/enhanced/` | Flat-field / radial-normalised versions | `src/enhance.py` |
| `*/kikuchi/annotated/` | Hough lines and pole drawn on the images | `src/find_centers.py` |
| `*/kikuchi/annotated_cnn/`, `restored/` | Same, using the UNet++ restored pattern (**the detected-bands figures**) | `src/haadf_restore.py predict`, `src/find_centers.py --cnn` |
| `known/kikuchi/annotated_disks/` | Disk-edge overlays and `disk_measurements.csv` (circle fits, kept as a fallback) | earlier calibration work |
| `*/haadf/` | 8-bit views of the HAADF images | notebook |
| `haadf_restore/` | `model.pt` (**the network used for HAADF-in images**), `predictions.json`, leave-one-pair-out validation (`cv_results.json`, `cv_log.txt`; `cv_23.02.05.pt` is used by `results/figures/make_figures_haadf.py` (a model that never saw that image); `cv_22.42.59.pt` and `cv_23.29.09.pt` are the other validation-fold models and nothing else reads them) | `src/haadf_restore.py` |
| `hand_annotated_haadf_in/` | The 3 hand annotations used to train the segmenter | by hand |

## tables/
| File | What it is |
|---|---|
| `tilt_results_cnn.csv` | **The detector output.** Disk centre, pole, method and tilt label for every FluCam image (HAADF-in poles come from the network). Default input of `src/predict_tilt.py` and all of `src/verify/` |
| `tilt_results.csv` | Same from the classical detector only. Input of `src/tilt_calibration.py` |
| `tilt_calibrated.csv` | Output of `src/tilt_calibration.py` |
| `disk_radius.csv` | Disk centre and radius per image (median 30.8 px). Sets the pixel-to-degree scale |
| `earlier_session_poles.csv` | Pole positions of the 23 HAADF-out images from the earlier session. Used by `src/verify/earlier_session_check.py` and `two_sessions.png` |

## Removed in the cleanup (recoverable from git history)
The earlier session's raw files (`old_data/`), the unused `cropped/` and `annotated_enhanced/` PNGs, `tilt_results_enhanced.csv` (superseded by `tilt_results_cnn.csv`), and `processed/unetpp/` (segmenter weights and one set of predictions).
To get something back: `git log --diff-filter=D --oneline -- data/old_data` to find the commit, then `git checkout <commit>^ -- data/old_data`.

## Regenerating
`processed/*/full` comes from the notebook export; `enhanced/` from `python src/enhance.py`; `annotated_cnn/` and `tables/tilt_results_cnn.csv` from `python src/find_centers.py --cnn`. The final results (`results/`) come from `python -m src.make_report` and `python -m src.verify.make_figures`.
