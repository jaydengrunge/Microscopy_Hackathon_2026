"""
Tilt calibration: convert pixel-space detections to alpha/beta tilt corrections.

Workflow
--------
This module sits downstream of the pattern-detection step.  Your colleagues'
code will produce, for each image:

  * The bright-disk centre and radius in pixels.
  * One or more Kikuchi lines, each described either as two points or as the
    standard line equation  ax + by + c = 0  (all in pixel coordinates).

This module then:

  1. Finds the zone-axis position – the least-squares intersection of all
     detected Kikuchi lines.
  2. Computes the displacement of the zone axis from the disk centre.
  3. Converts that pixel displacement to tilt angles (mrad or degrees) using
     the angular calibration derived from the disk radius and the known
     convergence semi-angle.

Optionally, if you have a set of *labelled* images (alpha/beta known from the
filename) and detected line/disk positions for each, you can fit a 2×2
calibration matrix that maps pixel displacement → (Δalpha, Δbeta), accounting
for any rotation between the image axes and the stage tilt axes.

Quick-start example
-------------------
    from src.tilt_calibration import (
        zone_axis_from_lines,
        tilt_to_center,
        fit_calibration_matrix,
        apply_calibration_matrix,
    )

    # --- single image, physics-based calibration ---
    disk_center = (512.3, 490.1)   # (cx, cy) in pixels
    disk_radius = 87.4             # pixels
    lines = [
        ((100, 200), (900, 400)),   # line 1 as two points
        ((50,  600), (950, 150)),   # line 2 as two points
    ]
    zone_axis = zone_axis_from_lines(lines)
    result = tilt_to_center(disk_center, disk_radius, zone_axis,
                            convergence_mrad=24.46)
    print(result)
    # TiltCorrection(delta_alpha_mrad=..., delta_beta_mrad=...,
    #                delta_alpha_deg=..., delta_beta_deg=...,
    #                zone_axis_px=(x, y), offset_px=(dx, dy))

    # --- multi-image, data-driven calibration ---
    # labels: list of (alpha_deg, beta_deg) for each training image
    # offsets: list of (dx_px, dy_px) zone-axis–to–disk-centre offsets
    cal_matrix = fit_calibration_matrix(labels, offsets)
    alpha_corr, beta_corr = apply_calibration_matrix(cal_matrix, (dx, dy))
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

# A Kikuchi line can be supplied as:
#   - two points:          ((x0, y0), (x1, y1))
#   - line coefficients:   (a, b, c)  where  ax + by + c = 0
LineSpec = tuple[tuple[float, float], tuple[float, float]] | tuple[float, float, float]


@dataclass(frozen=True)
class TiltCorrection:
    """Tilt correction needed to centre the zone axis on the beam."""

    delta_alpha_mrad: float
    "Alpha tilt correction in milli-radians (positive = tilt stage more positive)."

    delta_beta_mrad: float
    "Beta tilt correction in milli-radians."

    delta_alpha_deg: float
    "Alpha tilt correction in degrees."

    delta_beta_deg: float
    "Beta tilt correction in degrees."

    zone_axis_px: tuple[float, float]
    "Detected zone-axis position in pixels (x, y)."

    offset_px: tuple[float, float]
    "Zone-axis displacement from disk centre in pixels (dx, dy)."

    disk_center_px: tuple[float, float]
    "Disk centre used as the beam reference (x, y)."

    px_per_mrad: float
    "Angular scale: pixels per mrad, derived from disk radius and convergence angle."


@dataclass(frozen=True)
class CalibrationMatrix:
    """2×2 matrix mapping pixel offset → (alpha, beta) tilt in degrees."""

    matrix: np.ndarray
    "Shape (2, 2).  tilt_deg = matrix @ offset_px."

    residuals_deg: np.ndarray | None
    "Per-sample residual vector [Δalpha, Δbeta] in degrees, or None if not fitted."

    rmse_alpha_deg: float | None
    "RMS error on alpha predictions across training images."

    rmse_beta_deg: float | None
    "RMS error on beta predictions across training images."

    n_samples: int
    "Number of training images used."


# ---------------------------------------------------------------------------
# Line geometry helpers
# ---------------------------------------------------------------------------

def _line_coefficients(spec: LineSpec) -> tuple[float, float, float]:
    """Return (a, b, c) for  ax + by + c = 0  from either input format."""
    if len(spec) == 3 and not (isinstance(spec[0], (tuple, list))):
        # Already (a, b, c)
        a, b, c = float(spec[0]), float(spec[1]), float(spec[2])
        norm = math.hypot(a, b)
        if norm < 1e-12:
            raise ValueError("Degenerate line: (a, b) is zero.")
        return a / norm, b / norm, c / norm
    # Two-point form
    (x0, y0), (x1, y1) = spec[0], spec[1]  # type: ignore[misc]
    dx, dy = x1 - x0, y1 - y0
    norm = math.hypot(dx, dy)
    if norm < 1e-9:
        raise ValueError(f"Degenerate line: both points are identical ({x0}, {y0}).")
    # Normal vector: (-dy, dx) so that  -dy*(x-x0) + dx*(y-y0) = 0
    a, b = -dy / norm, dx / norm
    c = -(a * x0 + b * y0)
    return a, b, c


def zone_axis_from_lines(
    lines: Sequence[LineSpec],
    *,
    min_angle_deg: float = 5.0,
    weight_by_angle: bool = True,
) -> tuple[float, float]:
    """
    Find the zone-axis position as the least-squares intersection of Kikuchi lines.

    Parameters
    ----------
    lines:
        Two or more Kikuchi lines.  Each line is either two pixel-space points
        ``((x0, y0), (x1, y1))`` or coefficients ``(a, b, c)`` for
        ``ax + by + c = 0``.
    min_angle_deg:
        Pairs of lines whose mutual angle is below this threshold are
        considered nearly parallel and are down-weighted (they carry little
        information about the intersection).
    weight_by_angle:
        If True, each line is weighted proportionally to the sine of its
        smallest mutual angle with any other line.

    Returns
    -------
    (x, y) in pixel coordinates.

    Raises
    ------
    ValueError
        Fewer than two lines supplied, or all lines are nearly parallel.
    """
    if len(lines) < 2:
        raise ValueError("At least two Kikuchi lines are required to locate the zone axis.")

    coeffs = [_line_coefficients(ln) for ln in lines]

    # Build weights based on mutual angles between line normals.
    n = len(coeffs)
    if weight_by_angle and n > 1:
        normals = np.array([(a, b) for a, b, _ in coeffs])  # already unit-length
        weights = np.zeros(n)
        for i in range(n):
            for j in range(i + 1, n):
                sin_angle = abs(
                    normals[i, 0] * normals[j, 1] - normals[i, 1] * normals[j, 0]
                )
                weights[i] += sin_angle
                weights[j] += sin_angle
        # Avoid zero weights: fall back to uniform if all pairs are parallel.
        if weights.max() < math.sin(math.radians(min_angle_deg)):
            raise ValueError(
                "All Kikuchi lines are nearly parallel – cannot locate zone axis."
            )
        weights = np.clip(weights, 0.0, None)
    else:
        weights = np.ones(n)

    # Weighted least-squares:  minimise  Σ w_i (a_i x + b_i y + c_i)²
    # Normal equations:  [Σ w a²,  Σ w ab ] [x]   [-Σ w ac]
    #                    [Σ w ab,  Σ w b² ] [y] = [-Σ w bc]
    A = np.zeros((2, 2))
    rhs = np.zeros(2)
    for (a, b, c), w in zip(coeffs, weights):
        A[0, 0] += w * a * a
        A[0, 1] += w * a * b
        A[1, 0] += w * a * b
        A[1, 1] += w * b * b
        rhs[0] -= w * a * c
        rhs[1] -= w * b * c

    if abs(np.linalg.det(A)) < 1e-10:
        raise ValueError("Kikuchi lines are degenerate – cannot locate zone axis.")

    xy = np.linalg.solve(A, rhs)
    return float(xy[0]), float(xy[1])


# ---------------------------------------------------------------------------
# Physics-based tilt conversion (single image)
# ---------------------------------------------------------------------------

def tilt_to_center(
    disk_center: tuple[float, float],
    disk_radius_px: float,
    zone_axis: tuple[float, float],
    *,
    convergence_mrad: float = 24.46,
    stem_rotation_deg: float = 0.0,
    alpha_axis: str = "y",
) -> TiltCorrection:
    """
    Compute the alpha/beta tilt correction to bring the zone axis to the beam centre.

    The angular scale is derived purely from geometry:
        px_per_mrad = disk_radius_px / convergence_mrad

    Parameters
    ----------
    disk_center:
        (cx, cy) of the bright disk in pixels – this is the beam direction reference.
    disk_radius_px:
        Radius of the bright disk in pixels.
    zone_axis:
        (x, y) of the detected zone-axis (Kikuchi-band intersection) in pixels.
    convergence_mrad:
        Convergence semi-angle in mrad.  For TitanCubed at these conditions: 24.46 mrad.
    stem_rotation_deg:
        STEM scan rotation relative to the stage tilt axes (degrees).  Read from
        ``ExperimentalDescription > Stem rotation_deg`` in the metadata.
        Default 0 (no rotation correction).
    alpha_axis:
        Which image axis corresponds to alpha tilt before rotation correction.
        ``'y'`` means a positive-y pixel offset corresponds to positive alpha tilt
        (typical for most FEI/TFS instruments); use ``'x'`` if your instrument differs.

    Returns
    -------
    TiltCorrection dataclass with corrections in both mrad and degrees.
    """
    if disk_radius_px <= 0:
        raise ValueError("disk_radius_px must be positive.")
    if convergence_mrad <= 0:
        raise ValueError("convergence_mrad must be positive.")

    cx, cy = disk_center
    zx, zy = zone_axis

    # Displacement: how far is the zone axis from the disk centre?
    # To centre the pattern we need to tilt *toward* the zone axis.
    dx = zx - cx
    dy = zy - cy

    # Angular scale
    px_per_mrad = disk_radius_px / convergence_mrad

    # Raw angular offsets in the image coordinate frame (mrad)
    offset_x_mrad = dx / px_per_mrad
    offset_y_mrad = dy / px_per_mrad

    # Rotate from image frame to stage tilt frame.
    # STEM rotation rotates the image relative to the stage, so we
    # counter-rotate the pixel offset to get the stage-axis components.
    theta = math.radians(stem_rotation_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    stage_x_mrad = cos_t * offset_x_mrad + sin_t * offset_y_mrad
    stage_y_mrad = -sin_t * offset_x_mrad + cos_t * offset_y_mrad

    if alpha_axis == "y":
        alpha_mrad = stage_y_mrad
        beta_mrad = stage_x_mrad
    else:
        alpha_mrad = stage_x_mrad
        beta_mrad = stage_y_mrad

    return TiltCorrection(
        delta_alpha_mrad=alpha_mrad,
        delta_beta_mrad=beta_mrad,
        delta_alpha_deg=math.degrees(alpha_mrad * 1e-3),
        delta_beta_deg=math.degrees(beta_mrad * 1e-3),
        zone_axis_px=(zx, zy),
        offset_px=(dx, dy),
        disk_center_px=(cx, cy),
        px_per_mrad=px_per_mrad,
    )


# ---------------------------------------------------------------------------
# Data-driven calibration matrix (multi-image)
# ---------------------------------------------------------------------------

def fit_calibration_matrix(
    known_tilts_deg: Sequence[tuple[float, float]],
    zone_axis_offsets_px: Sequence[tuple[float, float]],
) -> CalibrationMatrix:
    """
    Fit a 2×2 matrix mapping pixel offset → (alpha, beta) tilt in degrees.

    Use this when you have a set of labelled images (alpha/beta from filenames)
    and have run zone-axis detection on each one.

    Parameters
    ----------
    known_tilts_deg:
        List of (alpha_deg, beta_deg) for each training image, parsed from
        filenames.
    zone_axis_offsets_px:
        List of (dx, dy) = zone_axis_px - disk_center_px for each training image.
        These must be in the same order as *known_tilts_deg*.

    Returns
    -------
    CalibrationMatrix whose ``.matrix`` attribute (shape 2×2) satisfies::

        [alpha_deg, beta_deg] ≈ matrix @ [dx_px, dy_px]

    Notes
    -----
    This least-squares fit handles:
    * Any rotation between image axes and stage tilt axes.
    * Different pixel-per-degree scales on alpha vs beta.
    * Mild non-orthogonality of the tilt axes in pixel space.

    It does *not* model a constant offset (bias).  Make sure your offsets are
    computed relative to the disk centre so that a zero-tilt image produces a
    near-zero offset.
    """
    if len(known_tilts_deg) != len(zone_axis_offsets_px):
        raise ValueError("known_tilts_deg and zone_axis_offsets_px must have the same length.")
    if len(known_tilts_deg) < 3:
        raise ValueError(
            "At least 3 labelled images are needed to fit the calibration matrix."
        )

    tilts = np.array(known_tilts_deg, dtype=float)       # (N, 2)
    offsets = np.array(zone_axis_offsets_px, dtype=float)  # (N, 2)

    # Solve:  offsets @ M.T = tilts  →  M = (offsets^+ tilts).T
    # i.e. for each image: M @ offset = tilt
    result = np.linalg.lstsq(offsets, tilts, rcond=None)
    M_T = result[0]            # shape (2, 2):  offsets @ M.T ≈ tilts
    matrix = M_T.T             # shape (2, 2):  matrix @ offset ≈ tilt

    predictions = offsets @ M_T          # (N, 2)
    residuals = tilts - predictions       # (N, 2)
    rmse_alpha = float(np.sqrt(np.mean(residuals[:, 0] ** 2)))
    rmse_beta = float(np.sqrt(np.mean(residuals[:, 1] ** 2)))

    return CalibrationMatrix(
        matrix=matrix,
        residuals_deg=residuals,
        rmse_alpha_deg=rmse_alpha,
        rmse_beta_deg=rmse_beta,
        n_samples=len(known_tilts_deg),
    )


def apply_calibration_matrix(
    cal: CalibrationMatrix,
    zone_axis_offset_px: tuple[float, float],
) -> tuple[float, float]:
    """
    Apply a fitted calibration matrix to convert a pixel offset to tilt angles.

    Parameters
    ----------
    cal:
        CalibrationMatrix returned by :func:`fit_calibration_matrix`.
    zone_axis_offset_px:
        (dx, dy) = zone_axis_px - disk_center_px for the image you want to correct.

    Returns
    -------
    (alpha_deg, beta_deg) tilt correction needed to centre the zone axis.
    """
    offset = np.array(zone_axis_offset_px, dtype=float)
    tilt = cal.matrix @ offset
    return float(tilt[0]), float(tilt[1])


# ---------------------------------------------------------------------------
# Convenience: metadata extraction
# ---------------------------------------------------------------------------

def convergence_mrad_from_metadata(original_metadata) -> float | None:
    """
    Extract the convergence semi-angle (mrad) from a HyperSpy original_metadata tree.

    Returns None if the field is absent.
    """
    try:
        return float(
            original_metadata.ObjectInfo.ExperimentalDescription["Convergence angle_mrad"]
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def stem_rotation_deg_from_metadata(original_metadata) -> float:
    """
    Extract the STEM scan rotation (degrees) from HyperSpy original_metadata.

    Returns 0.0 if absent.
    """
    try:
        return float(
            original_metadata.ObjectInfo.ExperimentalDescription["Stem rotation_deg"]
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return 0.0
