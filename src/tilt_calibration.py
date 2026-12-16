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

import csv
import math
from dataclasses import dataclass
from pathlib import Path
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
    alpha_axis_rotation_deg: float = -14.5,
) -> TiltCorrection:
    """
    Compute the alpha/beta tilt correction to bring the zone axis to the beam centre.

    Angular scale (mrad/px) comes from physics: convergence_mrad / disk_radius_px.
    Axis orientation comes from the data-fitted rotation — not the STEM scan angle,
    which applies to scanning images and differs from the diffraction pattern geometry.

    The beta axis is forced exactly orthogonal to alpha (90° clockwise in image space),
    ensuring a physically consistent coordinate system regardless of beta data coverage.

    Parameters
    ----------
    disk_center:
        (cx, cy) of the bright disk in pixels.
    disk_radius_px:
        Radius of the bright disk in pixels.
    zone_axis:
        (x, y) of the zone-axis position in pixels.
    convergence_mrad:
        Convergence semi-angle in mrad.  TitanCubed at these conditions: 24.46 mrad.
    alpha_axis_rotation_deg:
        Rotation of the alpha stage axis from the image −y direction, in degrees.
        Positive = counterclockwise.  Fitted from labelled data: −14.5°.
        Use ``extract_alpha_rotation_deg(cal)`` to update this from a new calibration.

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
    dx = zx - cx
    dy = zy - cy

    px_per_mrad = disk_radius_px / convergence_mrad

    # Alpha axis unit vector in image space.
    # At rotation=0: alpha aligns with −y (image up = more positive alpha).
    # Rotation θ rotates this axis counterclockwise by θ degrees.
    # alpha_unit = (−sin θ, −cos θ)  [image coords: x right, y down]
    # beta_unit  = alpha rotated 90° clockwise = (−cos θ, sin θ)
    # Validated on TitanCubed: alpha_axis_rotation_deg = −14.5°
    # (the STEM scan rotation of −8° from metadata is for scanning images and
    # gives wrong results for FluCam diffraction patterns).
    theta = math.radians(alpha_axis_rotation_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    alpha_unit = (-sin_t, -cos_t)   # image-space unit vector for alpha
    beta_unit  = (cos_t, -sin_t)    # 90° CCW from alpha_unit (empirically verified)

    # Project pixel displacement onto each stage axis (mrad)
    alpha_mrad = (alpha_unit[0] * dx + alpha_unit[1] * dy) / px_per_mrad
    beta_mrad  = (beta_unit[0]  * dx + beta_unit[1]  * dy) / px_per_mrad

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
    Fit the relationship between pixel offset and absolute stage tilt.

    Physical model
    --------------
    All images look at the same zone axis.  When the zone axis is centred on
    the beam the stage is at ``(α_zone, β_zone)``.  When you image at some
    other tilt ``(α_true, β_true)`` the zone axis appears displaced by
    ``(dx, dy)`` pixels from the disk centre::

        α_true = α_zone  +  M[0,0]*dx  +  M[0,1]*dy
        β_true = β_zone  +  M[1,0]*dx  +  M[1,1]*dy

    So the fit includes a bias term (the zone-axis tilt) and a 2×2 slope
    matrix (degrees per pixel).

    Parameters
    ----------
    known_tilts_deg:
        List of (alpha_deg, beta_deg) for each training image.
    zone_axis_offsets_px:
        List of (dx, dy) = pole_px − disk_center_px for each training image,
        in the same order.

    Returns
    -------
    CalibrationMatrix.
    ``matrix`` (shape 2×2) contains the *slope* only.
    ``zone_axis_tilt_deg`` (extra attribute, see below) gives ``(α_zone, β_zone)``.

    To predict the correction needed for a new image::

        alpha_correction = M[0,0]*dx + M[0,1]*dy
        beta_correction  = M[1,0]*dx + M[1,1]*dy

    (i.e. apply the matrix to the displacement; the bias cancels out because
    you want the *change* in tilt, not the absolute tilt.)
    """
    if len(known_tilts_deg) != len(zone_axis_offsets_px):
        raise ValueError("known_tilts_deg and zone_axis_offsets_px must have the same length.")
    if len(known_tilts_deg) < 4:
        raise ValueError(
            "At least 4 labelled images are needed to fit the calibration matrix with bias."
        )

    tilts = np.array(known_tilts_deg, dtype=float)        # (N, 2)
    offsets = np.array(zone_axis_offsets_px, dtype=float)  # (N, 2)

    # Design matrix: [1, dx, dy] so we fit bias + 2 slopes per tilt axis
    N = len(tilts)
    A = np.column_stack([np.ones(N), offsets])  # (N, 3)

    # Solve  A @ coefs = tilts  for  coefs  shape (3, 2)
    coefs, _, _, _ = np.linalg.lstsq(A, tilts, rcond=None)
    bias = coefs[0]          # shape (2,):  [α_zone, β_zone]
    matrix = coefs[1:].T     # shape (2, 2):  matrix @ [dx, dy] = tilt correction

    predictions = A @ coefs          # (N, 2)
    residuals = tilts - predictions  # (N, 2)
    rmse_alpha = float(np.sqrt(np.mean(residuals[:, 0] ** 2)))
    rmse_beta = float(np.sqrt(np.mean(residuals[:, 1] ** 2)))

    cal = CalibrationMatrix(
        matrix=matrix,
        residuals_deg=residuals,
        rmse_alpha_deg=rmse_alpha,
        rmse_beta_deg=rmse_beta,
        n_samples=N,
    )
    # Attach the zone-axis tilt as an extra attribute (not in frozen dataclass)
    object.__setattr__(cal, "_zone_axis_tilt_deg", (float(bias[0]), float(bias[1])))
    return cal


def fit_from_alpha_series(
    known_tilts_deg: Sequence[tuple[float, float]],
    zone_axis_offsets_px: Sequence[tuple[float, float]],
    *,
    convergence_mrad: float = 24.46,
    disk_radius_px: float = 30.0,
    beta_tol_deg: float = 0.15,
) -> CalibrationMatrix:
    """
    Fit alpha axis from images where beta is held constant; constrain beta orthogonally.

    This is more robust than the full 2×2 matrix fit when beta coverage is limited.
    Strategy:

    1. Select the largest group of images sharing the same beta value (within
       ``beta_tol_deg``).  These form the pure alpha tilt series.
    2. Fit pole displacement vs alpha: ``(dx, dy) = alpha_unit * px_per_deg * alpha + const``
       The slope direction gives the alpha axis in image space.
    3. Force the beta axis exactly 90° clockwise from alpha.
    4. Set the angular scale from physics: ``convergence_mrad / disk_radius_px``.
    5. Estimate the zone-axis tilt from the intercept of the alpha series fit
       (where the pole would be at dx=dy=0, i.e. centred on the disk).

    Parameters
    ----------
    known_tilts_deg:
        List of ``(alpha_deg, beta_deg)`` for all training images.
    zone_axis_offsets_px:
        List of ``(dx, dy)`` for all training images, same order.
    convergence_mrad:
        Convergence semi-angle in mrad.
    disk_radius_px:
        Disk radius in pixels.
    beta_tol_deg:
        Images within this tolerance of the most common beta value are
        used for the alpha series fit.

    Returns
    -------
    CalibrationMatrix with physically-constrained orthogonal slope matrix.
    """
    tilts   = np.array(known_tilts_deg,     dtype=float)   # (N,2)
    offsets = np.array(zone_axis_offsets_px, dtype=float)  # (N,2)
    betas   = tilts[:, 1]
    alphas  = tilts[:, 0]

    # Find the most-represented beta value
    beta_sorted = np.sort(betas)
    # Group by proximity and pick the largest group
    groups: list[list[int]] = []
    for i, b in enumerate(betas):
        placed = False
        for g in groups:
            if abs(b - betas[g[0]]) <= beta_tol_deg:
                g.append(i); placed = True; break
        if not placed:
            groups.append([i])
    alpha_series_idx = max(groups, key=len)
    beta_ref = float(np.mean(betas[alpha_series_idx]))
    n_series = len(alpha_series_idx)

    if n_series < 3:
        raise ValueError(
            f"Only {n_series} images share β ≈ {beta_ref:.3f}° — need ≥ 3 for alpha series fit."
        )

    series_alpha   = alphas[alpha_series_idx]
    series_offsets = offsets[alpha_series_idx]  # shape (n,2)

    # Linear fit: dx = a0 + a1*alpha,  dy = b0 + b1*alpha
    A = np.column_stack([np.ones(n_series), series_alpha])
    coef_x, _, _, _ = np.linalg.lstsq(A, series_offsets[:, 0], rcond=None)
    coef_y, _, _, _ = np.linalg.lstsq(A, series_offsets[:, 1], rcond=None)

    # slope = (coef_x[1], coef_y[1]) is pole motion per +1° alpha (px/°)
    slope_vec = np.array([coef_x[1], coef_y[1]])   # (dx/dα, dy/dα)
    slope_mag = float(np.linalg.norm(slope_vec))    # px / °
    if slope_mag < 1e-6:
        raise ValueError("Alpha series slope is essentially zero — check input data.")

    alpha_unit = slope_vec / slope_mag   # unit vector in image space

    # Rotation angle for reporting / use in tilt_to_center
    alpha_rot_deg = float(np.degrees(np.arctan2(alpha_unit[0], -alpha_unit[1])))

    # Beta unit = alpha rotated 90° CCW: (-alpha_unit[1], alpha_unit[0])
    # Empirically verified: pole moves right/down (+x,+y) as β increases
    beta_unit = np.array([-alpha_unit[1], alpha_unit[0]])

    # Physics scale (degrees per pixel)
    physics_scale_deg_per_px = (convergence_mrad / disk_radius_px) * 1e-3 * (180.0 / math.pi)

    # Constrained slope matrix:  (alpha_true - alpha_zone) = M @ (dx, dy)
    # The pole moves in direction +alpha_unit when alpha increases, so a positive
    # offset along alpha_unit means alpha_true > alpha_zone.
    # Row sign matches the convention in fit_calibration_matrix.
    M = np.array([
        alpha_unit * physics_scale_deg_per_px,   # alpha row
        beta_unit  * physics_scale_deg_per_px,   # beta  row
    ])

    # Zone-axis alpha from intercept: pole is at disk centre (dx=dy=0) when
    # alpha = alpha_zone.  From the fit: 0 = coef_x[0] + coef_x[1]*alpha_zone
    if abs(coef_x[1]) > 1e-6:
        za_alpha_from_dx = -coef_x[0] / coef_x[1]
    else:
        za_alpha_from_dx = float("nan")
    if abs(coef_y[1]) > 1e-6:
        za_alpha_from_dy = -coef_y[0] / coef_y[1]
    else:
        za_alpha_from_dy = float("nan")
    za_alpha = float(np.nanmean([za_alpha_from_dx, za_alpha_from_dy]))

    # Zone-axis beta: fit all images with M (no bias) — use mean residual
    # alpha_true = za_alpha + (-alpha_unit) @ offset * physics_scale
    # We don't have enough beta variation to fit za_beta from data,
    # so estimate from the full dataset mean
    preds_alpha = alpha_unit @ offsets.T * physics_scale_deg_per_px
    za_beta = float(np.mean(tilts[:, 1] - beta_unit @ offsets.T * physics_scale_deg_per_px))

    # In-sample RMSE on alpha series
    preds_series = alpha_unit @ series_offsets.T * physics_scale_deg_per_px
    true_corr_series = series_alpha - za_alpha
    residuals_alpha = preds_series - true_corr_series
    rmse_alpha = float(np.sqrt(np.mean(residuals_alpha**2)))

    print(
        f"Alpha series fit ({n_series} images at β ≈ {beta_ref:.3f}°):\n"
        f"  Pole motion: {slope_vec[0]:+.2f} px/°  (dx/dα),  {slope_vec[1]:+.2f} px/°  (dy/dα)\n"
        f"  Alpha axis rotation from image −y: {alpha_rot_deg:+.2f}°\n"
        f"  Alpha unit vector: ({alpha_unit[0]:+.4f}, {alpha_unit[1]:+.4f})\n"
        f"  Beta  unit vector: ({beta_unit[0]:+.4f}, {beta_unit[1]:+.4f})  [forced ⊥]\n"
        f"  Dot product (orthogonality check): {float(np.dot(alpha_unit, beta_unit)):.6f}\n"
        f"  Physics scale: {physics_scale_deg_per_px*1000/(180/np.pi):.4f} mrad/px\n"
        f"  Empirical scale: {(np.pi/180)*1000/slope_mag:.4f} mrad/px\n"
        f"  Zone-axis tilt: α = {za_alpha:.4f}°   β ≈ {za_beta:.4f}° (estimated)\n"
        f"  RMSE alpha (series): {rmse_alpha:.4f}°"
    )

    cal = CalibrationMatrix(
        matrix=M,
        residuals_deg=None,
        rmse_alpha_deg=rmse_alpha,
        rmse_beta_deg=None,
        n_samples=len(known_tilts_deg),
    )
    object.__setattr__(cal, "_zone_axis_tilt_deg", (za_alpha, za_beta))
    object.__setattr__(cal, "_alpha_axis_rotation_deg", alpha_rot_deg)
    object.__setattr__(cal, "_alpha_series_n", n_series)
    object.__setattr__(cal, "_beta_ref_deg", beta_ref)
    return cal


def fit_beta_scale(
    cal: CalibrationMatrix,
    known_tilts_deg,
    zone_axis_offsets_px,
) -> CalibrationMatrix:
    """Refit the beta row's SCALE from data, keeping the alpha row and the
    orthogonal beta direction fixed.

    Model (all training images):
        (dx, dy) = c + a_vec * alpha + s * beta_unit * beta
    with a_vec = alpha slope in px/deg (from ``cal``), beta_unit = alpha_unit
    rotated 90 deg CCW, and s [px/deg], c [px] unknown.  The returned matrix
    inverts [a_vec, s*beta_unit], so beta no longer uses the physics scale.
    Stores the fitted px/deg on ``cal._beta_scale_px_per_deg``.
    """
    tilts = np.asarray(known_tilts_deg, float)
    offs = np.asarray(zone_axis_offsets_px, float)
    alpha_unit = cal.matrix[0] / np.linalg.norm(cal.matrix[0])
    a_vec = alpha_unit * (1.0 / np.linalg.norm(cal.matrix[0]))   # px per deg
    beta_unit = np.array([-alpha_unit[1], alpha_unit[0]])

    y = (offs - np.outer(tilts[:, 0], a_vec)).ravel()
    n = len(tilts)
    X = np.zeros((2 * n, 3))
    X[0::2, 0] = 1.0
    X[1::2, 1] = 1.0
    X[0::2, 2] = tilts[:, 1] * beta_unit[0]
    X[1::2, 2] = tilts[:, 1] * beta_unit[1]
    (cx, cy, s), *_ = np.linalg.lstsq(X, y, rcond=None)

    F = np.column_stack([a_vec, s * beta_unit])      # (dx,dy) = F @ (alpha,beta)
    M = np.linalg.inv(F)                              # (dalpha,dbeta) = M @ (dx,dy)
    zone = np.linalg.solve(F, -np.array([cx, cy]))
    new = CalibrationMatrix(matrix=M, residuals_deg=None,
                            rmse_alpha_deg=cal.rmse_alpha_deg, rmse_beta_deg=None,
                            n_samples=cal.n_samples)
    object.__setattr__(new, "_zone_axis_tilt_deg", (float(zone[0]), float(zone[1])))
    object.__setattr__(new, "_alpha_axis_rotation_deg",
                       getattr(cal, "_alpha_axis_rotation_deg", None))
    object.__setattr__(new, "_beta_scale_px_per_deg", float(s))
    pred = (M @ offs.T).T
    true = tilts - zone
    rm = np.sqrt(((pred - true) ** 2).mean(0))
    object.__setattr__(new, "rmse_alpha_deg", float(rm[0]))
    object.__setattr__(new, "rmse_beta_deg", float(rm[1]))
    print(f"\nBeta scale fit: {s:.1f} px/deg ({1/s:.4f} deg/px) vs alpha "
          f"{np.linalg.norm(a_vec):.1f} px/deg; zone axis a={zone[0]:.2f} b={zone[1]:.2f}; "
          f"RMSE a={rm[0]:.2f} b={rm[1]:.2f} deg")
    return new


def extract_alpha_rotation_deg(cal: CalibrationMatrix) -> float:
    """
    Extract the alpha-axis rotation angle (degrees from image −y) from a fitted matrix.

    Uses the alpha row of the slope matrix, which is well-constrained whenever
    the training images span a reasonable range of alpha tilt (≥ 3–4°).
    Beta coverage is not required.

    Returns the angle to pass to ``tilt_to_center(alpha_axis_rotation_deg=...)``.
    """
    alpha_vec = cal.matrix[0]  # (°/px) vector; direction is what matters
    norm = float(np.linalg.norm(alpha_vec))
    if norm < 1e-10:
        raise ValueError("Alpha row of calibration matrix is zero — fit may have failed.")
    alpha_unit = alpha_vec / norm
    # alpha_unit = (−sin θ, −cos θ)  →  θ = arctan2(−alpha_unit[0], −alpha_unit[1])
    return float(np.degrees(np.arctan2(-alpha_unit[0], -alpha_unit[1])))


def constrain_orthogonal(
    cal: CalibrationMatrix,
    convergence_mrad: float | None = None,
    disk_radius_px: float | None = None,
) -> CalibrationMatrix:
    """
    Return a new CalibrationMatrix with orthogonal, equal-scale axes.

    The alpha axis direction is taken from the fitted data (well-constrained).
    The beta axis is forced exactly 90° clockwise from alpha in image space.
    The scale is taken from physics (convergence_mrad / disk_radius_px) if
    both are provided, otherwise from the fitted alpha magnitude.

    This eliminates the spurious non-orthogonality caused by poor beta coverage
    in the training data.

    Parameters
    ----------
    cal:
        CalibrationMatrix from ``fit_calibration_matrix``.
    convergence_mrad:
        Convergence semi-angle in mrad (e.g. 24.46).  Used for physics scale.
    disk_radius_px:
        Disk radius in pixels (e.g. 30).  Used for physics scale.

    Returns
    -------
    CalibrationMatrix with constrained 2×2 slope matrix.
    """
    alpha_vec = cal.matrix[0]
    alpha_norm = float(np.linalg.norm(alpha_vec))
    alpha_unit = alpha_vec / alpha_norm  # (−sin θ, −cos θ)

    # Beta unit vector: 90° CCW from alpha in image space
    # If alpha_unit = (a, b), rotating 90° CCW gives (-b, a)
    # Empirically verified from beta tilt series: pole moves right/down as β increases
    beta_unit = np.array([-alpha_unit[1], alpha_unit[0]])

    # Choose scale
    if convergence_mrad is not None and disk_radius_px is not None:
        scale = convergence_mrad / disk_radius_px * 1e-3 * (180.0 / math.pi)  # °/px
    else:
        scale = alpha_norm  # use fitted alpha magnitude

    constrained = np.array([
        alpha_unit * scale,
        beta_unit  * scale,
    ])

    # Recompute residuals with constrained matrix (bias term is unchanged)
    # We don't have the original training data here, so report None
    new_cal = CalibrationMatrix(
        matrix=constrained,
        residuals_deg=None,
        rmse_alpha_deg=cal.rmse_alpha_deg,  # alpha quality unchanged
        rmse_beta_deg=None,                  # beta constrained, not fitted
        n_samples=cal.n_samples,
    )
    # Carry over zone-axis tilt
    za = getattr(cal, "_zone_axis_tilt_deg", None)
    if za is not None:
        object.__setattr__(new_cal, "_zone_axis_tilt_deg", za)
    return new_cal


def zone_axis_tilt_deg(cal: CalibrationMatrix) -> tuple[float, float]:
    """Return the fitted zone-axis absolute tilt ``(α_zone_deg, β_zone_deg)``."""
    return getattr(cal, "_zone_axis_tilt_deg", (0.0, 0.0))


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

# ---------------------------------------------------------------------------
# CSV-based calibration pipeline
# ---------------------------------------------------------------------------

#: Filename units for alpha/beta are 0.01 degrees (e.g. "-308" means -3.08°).
#: Divide by this factor to convert to degrees.
_TILT_UNIT_SCALE = 100.0


def load_tilt_results_csv(csv_path: Path | str) -> list[dict]:
    """
    Load ``tilt_results.csv`` produced by the detection pipeline.

    Returns a list of row dicts with numeric fields already converted:
      - ``disk_x``, ``disk_y``, ``pole_x``, ``pole_y``: float pixels
      - ``dx``, ``dy``: float pixels (pole − disk)
      - ``alpha_true``, ``beta_true``: float in *filename units* (0.01 °),
        or ``None`` for unknown images
      - ``alpha_true_deg``, ``beta_true_deg``: converted to degrees, or ``None``
      - all other columns kept as strings
    """
    rows = []
    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            row = dict(raw)
            for col in ("disk_x", "disk_y", "pole_x", "pole_y", "dx", "dy",
                        "pole_sigma_px", "n_lines"):
                try:
                    row[col] = float(row[col])
                except (ValueError, KeyError):
                    row[col] = None
            for col in ("alpha_true", "beta_true", "alpha_est", "beta_est",
                        "d_alpha", "d_beta", "d_alpha_unc", "d_beta_unc"):
                try:
                    val = float(row[col])
                    row[col] = None if math.isnan(val) else val
                except (ValueError, KeyError):
                    row[col] = None
            # Convenience: pre-converted to degrees
            row["alpha_true_deg"] = (
                row["alpha_true"] / _TILT_UNIT_SCALE
                if row["alpha_true"] is not None else None
            )
            row["beta_true_deg"] = (
                row["beta_true"] / _TILT_UNIT_SCALE
                if row["beta_true"] is not None else None
            )
            rows.append(row)
    return rows


def calibrate_from_csv(
    csv_path: Path | str,
    *,
    use_calibration_flags: tuple[str, ...] = ("inlier",),
    output_csv_path: Path | str | None = None,
    convergence_mrad: float = 24.46,
    stem_rotation_deg: float = -8.0,
) -> tuple[CalibrationMatrix, list[dict]]:
    """
    Fit a tilt calibration matrix from ``tilt_results.csv`` and predict all rows.

    Parameters
    ----------
    csv_path:
        Path to the CSV written by the detection pipeline.
    use_calibration_flags:
        Only rows whose ``calibration`` column matches one of these values are
        used to fit the matrix.  Default: ``("inlier",)``.
    output_csv_path:
        If given, write an enriched CSV here with columns:
        ``cal_alpha_deg``, ``cal_beta_deg`` (matrix predictions),
        ``physics_alpha_deg``, ``physics_beta_deg`` (physics-based predictions),
        and ``residual_alpha_deg``, ``residual_beta_deg`` for known rows.
    convergence_mrad:
        Convergence semi-angle in mrad (from metadata).  Used for physics path.
    stem_rotation_deg:
        STEM scan rotation (degrees).  From metadata ``Stem rotation_deg = -8.0``.

    Returns
    -------
    (CalibrationMatrix, enriched_rows)
        ``enriched_rows`` is the full list of row dicts with predictions added.
    """
    rows = load_tilt_results_csv(csv_path)

    # --- fit on inlier rows ---
    train_rows = [
        r for r in rows
        if r.get("calibration") in use_calibration_flags
        and r["alpha_true_deg"] is not None
        and r["dx"] is not None
        and r["dy"] is not None
    ]
    if len(train_rows) < 3:
        raise ValueError(
            f"Only {len(train_rows)} usable inlier rows found "
            f"(need ≥3).  Check the 'calibration' column in {csv_path}."
        )

    known_tilts = [(r["alpha_true_deg"], r["beta_true_deg"]) for r in train_rows]
    offsets = [(r["dx"], r["dy"]) for r in train_rows]
    cal_matrix = fit_calibration_matrix(known_tilts, offsets)

    # Fit alpha axis from the constant-beta tilt series; constrain beta orthogonally
    print()
    cal_series = fit_from_alpha_series(
        known_tilts,
        offsets,
        convergence_mrad=convergence_mrad,
        disk_radius_px=30.0,
    )
    cal_matrix = fit_beta_scale(cal_series, known_tilts, offsets)

    # --- predict for every row ---
    for row in rows:
        dx, dy = row.get("dx"), row.get("dy")
        disk_x, disk_y = row.get("disk_x"), row.get("disk_y")
        pole_x, pole_y = row.get("pole_x"), row.get("pole_y")
        disk_radius_px = row.get("disk_radius_px")  # may be absent

        # Matrix-based prediction: correction = slope_matrix @ (dx, dy)
        # (bias = zone-axis tilt cancels out; we want the delta to apply)
        if dx is not None and dy is not None:
            slope = cal_matrix.matrix
            offset_arr = np.array([dx, dy])
            cal_alpha = float(slope[0] @ offset_arr)
            cal_beta = float(slope[1] @ offset_arr)
        else:
            cal_alpha = cal_beta = None

        # Physics-based prediction (needs disk radius; skip if absent)
        phys_alpha = phys_beta = None
        if (disk_radius_px is not None and disk_radius_px > 0
                and pole_x is not None and disk_x is not None):
            corr = tilt_to_center(
                disk_center=(disk_x, disk_y),
                disk_radius_px=disk_radius_px,
                zone_axis=(pole_x, pole_y),
                convergence_mrad=convergence_mrad,
                stem_rotation_deg=stem_rotation_deg,
            )
            phys_alpha = corr.delta_alpha_deg
            phys_beta = corr.delta_beta_deg

        row["cal_alpha_deg"] = cal_alpha
        row["cal_beta_deg"] = cal_beta
        row["physics_alpha_deg"] = phys_alpha
        row["physics_beta_deg"] = phys_beta

        # Residuals for known rows.
        # The correction predicted by the matrix should equal (α_true − α_zone).
        # i.e. residual = cal_alpha − (α_true − α_zone)
        if row["alpha_true_deg"] is not None and cal_alpha is not None:
            za_a, za_b = zone_axis_tilt_deg(cal_matrix)
            row["residual_alpha_deg"] = cal_alpha - (row["alpha_true_deg"] - za_a)
            row["residual_beta_deg"] = cal_beta - (row["beta_true_deg"] - za_b)
        else:
            row["residual_alpha_deg"] = None
            row["residual_beta_deg"] = None

    # --- print summary ---
    _print_calibration_summary(rows, cal_matrix)

    # --- write output CSV ---
    if output_csv_path is not None:
        _write_enriched_csv(rows, Path(output_csv_path))
        print(f"Saved enriched results to {output_csv_path}")

    return cal_matrix, rows


def _print_calibration_summary(rows: list[dict], cal_matrix: "CalibrationMatrix | None" = None) -> None:
    """Print a human-readable summary of predictions vs ground truth."""
    known = [r for r in rows if r["alpha_true_deg"] is not None and r["cal_alpha_deg"] is not None]
    unknown = [r for r in rows if r["alpha_true_deg"] is None and r["cal_alpha_deg"] is not None]

    za_a, za_b = zone_axis_tilt_deg(cal_matrix) if cal_matrix is not None else (0.0, 0.0)

    if known:
        res_a = [r["residual_alpha_deg"] for r in known if r["residual_alpha_deg"] is not None]
        res_b = [r["residual_beta_deg"] for r in known if r["residual_beta_deg"] is not None]
        print(f"\n{'─'*78}")
        print(f"  Columns: α_corr_true = α_true − α_zone,  α_pred = M @ (dx,dy)")
        print(f"{'─'*78}")
        print(f"{'Name':<42} {'αΔtrue':>8} {'αΔpred':>8} {'βΔtrue':>8} {'βΔpred':>8}  flag")
        print(f"{'─'*78}")
        for r in known:
            flag = r.get("calibration", "")
            # True correction = how far from zone axis the image was taken
            at = r["alpha_true_deg"] - za_a
            bt = r["beta_true_deg"] - za_b
            ap = r["cal_alpha_deg"]
            bp = r["cal_beta_deg"]
            print(f"{r['name'][:42]:<42} {at:8.3f} {ap:8.3f} {bt:8.3f} {bp:8.3f}  {flag}")
        if res_a:
            print(f"\n  RMSE (all known)  α={float(np.sqrt(np.mean(np.array(res_a)**2))):.4f}°  "
                  f"β={float(np.sqrt(np.mean(np.array(res_b)**2))):.4f}°")

    if unknown:
        print(f"\n{'─'*72}")
        print("Unknown images — predicted tilt to reach zone axis:")
        print(f"{'Name':<42} {'α_pred':>8} {'β_pred':>8}")
        print(f"{'─'*72}")
        for r in unknown:
            print(f"{r['name'][:42]:<42} {r['cal_alpha_deg']:8.3f} {r['cal_beta_deg']:8.3f}")
    print(f"{'─'*72}\n")


def _write_enriched_csv(rows: list[dict], path: Path) -> None:
    """Write all rows with added prediction columns to a CSV file."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = ["cal_alpha_deg", "cal_beta_deg", "physics_alpha_deg", "physics_beta_deg",
             "residual_alpha_deg", "residual_beta_deg", "alpha_true_deg", "beta_true_deg"]
    base_keys = [k for k in rows[0] if k not in extra]
    fieldnames = base_keys + extra
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames}
            writer.writerow(out)


def run_calibration_pipeline(
    csv_path: Path | str = "data/processed/tilt_results.csv",
    output_csv_path: Path | str = "data/processed/tilt_calibrated.csv",
    **kwargs,
) -> tuple[CalibrationMatrix, list[dict]]:
    """
    Convenience entry point: load CSV, fit, predict, save.

    Example
    -------
        from src.tilt_calibration import run_calibration_pipeline
        cal, rows = run_calibration_pipeline()
    """
    return calibrate_from_csv(
        csv_path,
        output_csv_path=output_csv_path,
        **kwargs,
    )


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
