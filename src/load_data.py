"""Load all .emi / .emd microscopy files in ./data with HyperSpy."""
from pathlib import Path

import numpy as np
import hyperspy.api as hs

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "known"


def load_flucam_emi(path) -> "hs.signals.Signal2D":
    """Read a FluCam image embedded directly in a TIA .emi file (no .ser).

    The image block is stored as int32 values:
        [payload_bytes][width][height] + width*height pixels,
    where payload_bytes == 8 + width*height*4. We locate it by searching
    for that self-consistent header instead of relying on a fixed offset.
    """
    path = Path(path)
    b = path.read_bytes()
    for align in range(4):
        words = np.frombuffer(b[align:][: (len(b) - align) // 4 * 4], "<i4")
        for i in range(len(words) - 3):
            size, w, h = words[i : i + 3]
            if 0 < w <= 8192 and 0 < h <= 8192 and size == 8 + w * h * 4:
                off = align + (i + 3) * 4
                if off + w * h * 4 <= len(b):
                    data = np.frombuffer(b, "<i4", count=w * h, offset=off)
                    s = hs.signals.Signal2D(data.reshape(h, w).copy())
                    s.metadata.General.title = path.stem
                    s.metadata.General.original_filename = path.name
                    s.metadata.Signal.quantity = "Counts"
                    return s
    raise ValueError(f"No embedded image found in {path.name}")


def load_file(path, lazy: bool = False):
    """Load .emd with HyperSpy; .emi with HyperSpy if a .ser exists, else FluCam reader."""
    path = Path(path)
    if path.suffix.lower() == ".emi":
        if list(path.parent.glob(f"{path.stem}_*.ser")):
            return hs.load(path, lazy=lazy)
        same_stem_ser = path.with_suffix(".ser")  # non-standard naming, e.g. "X.emi" + "X.ser"
        if same_stem_ser.exists():
            return hs.load(same_stem_ser, lazy=lazy)
        return load_flucam_emi(path)
    return hs.load(path, lazy=lazy)


def load_all(data_dir: Path = DATA_DIR, lazy: bool = True) -> dict:
    """Return {filename: signal or [signals]} for every .emi/.emd file.

    lazy=True avoids loading large 4D-STEM datasets fully into memory.
    """
    signals = {}
    for path in sorted(data_dir.iterdir()):
        if path.suffix.lower() not in {".emi", ".emd"}:
            continue
        try:
            signals[path.name] = load_file(path, lazy=lazy)
        except Exception as exc:  # keep going if one file fails
            print(f"FAILED  {path.name}: {exc}")
    return signals


def describe(name, sig):
    items = sig if isinstance(sig, list) else [sig]
    for s in items:
        print(f"{name}\n    {s}  dtype={s.data.dtype}  title={s.metadata.General.title!r}")


if __name__ == "__main__":
    data = load_all()
    print(f"Loaded {len(data)} files\n")
    for name, sig in data.items():
        describe(name, sig)
