import unittest

import numpy as np

from src.calibrate_kikuchi import (
    electron_wavelength_nm,
    fit_circle_from_points,
    reciprocal_scale_nm_inv_per_px,
)


class CalibrationTests(unittest.TestCase):
    def test_longest_arc_extrapolates_circle_past_other_curvature(self):
        long_angles = np.deg2rad(np.linspace(20, 200, 181))
        short_angles = np.deg2rad(np.linspace(230, 290, 61))
        longest_arc = np.column_stack(
            (80 + 35 * np.cos(long_angles), 70 + 35 * np.sin(long_angles))
        )
        curvature_jump = np.column_stack(
            (80 + 52 * np.cos(short_angles), 70 + 52 * np.sin(short_angles))
        )
        outliers = np.array([[10, 10], [20, 130], [140, 20], [150, 140]])

        fit = fit_circle_from_points(
            np.vstack((longest_arc, curvature_jump, outliers)),
            random_seed=3,
        )

        self.assertAlmostEqual(fit.center_x, 80, delta=0.1)
        self.assertAlmostEqual(fit.center_y, 70, delta=0.1)
        self.assertAlmostEqual(fit.radius_px, 35, delta=0.1)
        self.assertGreater(fit.arc_span_deg, 170)

    def test_relativistic_wavelength_at_300_kv(self):
        self.assertAlmostEqual(electron_wavelength_nm(300), 0.0019687, places=6)

    def test_disk_angle_and_camera_pixel_calibrations_agree(self):
        wavelength = electron_wavelength_nm(300)
        radius_px = 40.0
        alpha_mrad = 24.46
        camera_length_mm = 115.0
        pixel_size_um = camera_length_mm * alpha_mrad / radius_px

        angle_scale = reciprocal_scale_nm_inv_per_px(
            radius_px,
            wavelength,
            convergence_semi_angle_mrad=alpha_mrad,
        )
        camera_scale = reciprocal_scale_nm_inv_per_px(
            radius_px,
            wavelength,
            camera_length_mm=camera_length_mm,
            detector_pixel_size_um=pixel_size_um,
        )

        self.assertAlmostEqual(angle_scale, camera_scale, places=12)
        self.assertAlmostEqual(
            reciprocal_scale_nm_inv_per_px(radius_px, wavelength), None
        )


if __name__ == "__main__":
    unittest.main()
