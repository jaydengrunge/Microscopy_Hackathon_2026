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
data/
  new_data/
    kikuchi/          raw .emi/.ser: FluCam Kikuchi patterns + Scanning Acquire (HAADF), known tilts
    Unknown/          raw validation files with unknown tilts
    TIF Files Known/  TIF exports of the known images
  processed/<known|unknown>/
    kikuchi/cropped/  contrast-enhanced Kikuchi patterns, cropped around the beam
    kikuchi/full/     contrast-enhanced Kikuchi patterns, full 512×512 frame
    haadf/            contrast-enhanced STEM HAADF images
  orginal_data/       superseded first dataset
src/
  load_data.py          loaders for .emd and TIA .emi/.ser files
  visualize_data.ipynb  load, view, and export images
```

Filenames contain the stage tilts **α then β** (e.g. `FluCam -308 +288`); the unit/scaling of these numbers is still to be confirmed. Files labelled `UNKNOWN` are for validating the tilt-estimation algorithm.

### Central-disk detection and reciprocal calibration

Run the detector from the repository root to save annotated FluCam images and a
`disk_measurements.csv` file under
`data/processed/known/kikuchi/annotated_disks/`:

```bash
python -m src.calibrate_kikuchi
```

The detector fits circle segments at several image-contrast levels. When an
edge is incomplete or changes curvature, it fits the longest contiguous arc
and extrapolates the circle. Inspect the saved overlays, especially fits with
short arcs or large RMS errors.

An absolute reciprocal-space scale also needs a verified convergence
semi-angle, or detector pixel pitch plus camera length. Accelerating voltage
determines the relativistic electron wavelength; camera length alone does not
give the wavelength or a pixel scale. With a known convergence semi-angle
`α`, central-disk radius `R` in pixels, and wavelength `λ`, the reported scale
is `α / (R λ)` in `nm⁻¹/pixel` (`q` in radians/nm is larger by `2π`). With
detector pixel pitch `p` and camera length `L`, it is `p / (L λ)`.

For example, provide calibration values only after confirming they apply to
the FluCam acquisitions:

```bash
python -m src.calibrate_kikuchi \
  --voltage-kv 300 \
  --camera-length-mm 115 \
  --convergence-semi-angle-mrad 24.46
```

The 115 mm camera length and 24.46 mrad convergence-angle values appear in a
nearby Scanning Acquire metadata file; they are not embedded in the FluCam
images, and the angle's semi-angle convention and applicability should be
verified. Alternatively, pass `--detector-pixel-size-um` together with
`--camera-length-mm`.

