"""
tests/test_measure_sheet.py
-----------------------------
Regression tests for tvi.measurement.measure_tone_ramps.measure_sheet().

Before this fix, measure_sheet() contained a branch that only assigned its
local `r_image` variable when the string "generated_targets" happened to
appear in the TIFF's file path — which is never true for a real scan, and
only true for demo targets on a very specific dtype path. For any normal
scan this raised `NameError: name 'r_image' is not defined`. No existing
test called measure_sheet() directly, so this shipped undetected.

These tests exercise measure_sheet() through the real pipeline: generate a
target TIFF -> save -> load -> fit a scanner calibration -> measure_sheet().
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

PIPELINE_CONFIG = {
    "printer": {
        "label": "RegressionTest",
        "print_dpi": 200,
        "ink_type": "inkjet_pigment",
        "channels": ["C", "M", "Y", "K"],
    },
    "scanner": {
        "capture_dpi": 200,
        "bit_depth": 8,
        "channel_map": {"K": 1, "C": 0, "M": 1, "Y": 2},
        "max_raw_value": None,
    },
    "measurement": {
        "tone_steps": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "n_sheets": 1,
        "n_scans": 1,
        "patch_erosion_margin": 0.10,
        "n_fiducials": 4,
    },
    "calibration": {
        "step_wedge_nominals": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5,
                                0.6, 0.7, 0.8, 0.9, 0.95],
        "linearization_poly_degree": 2,
    },
    "yule_nielsen": {
        "fit_steps": [70, 80, 90],
        "n_min": 1.0,
        "n_max": 4.0,
        "n_init": None,
    },
    "output": {"results_dir": "results", "ci_level": 0.95},
}


class TestMeasureSheetDoesNotCrash:
    def test_measure_sheet_with_real_generated_tiff(self):
        """
        The core regression case: a TIFF path that does NOT contain
        'generated_targets' (a plain tempdir), with an identity calibration.
        Previously this raised NameError on the undefined r_image variable.
        """
        from tvi.calibration_targets.target_generator import generate_all_targets
        from tvi.calibration.scanner_linearization import fit_scanner_calibration
        from tvi.io.tiff_io import load_tiff
        from tvi.measurement.measure_tone_ramps import measure_sheet

        with tempfile.TemporaryDirectory() as tmp:
            # Write targets to an arbitrary tempdir name that does NOT
            # contain "generated_targets".
            out_dir = Path(tmp) / "scan_session_01"
            written = generate_all_targets(PIPELINE_CONFIG, out_dir)
            tiff = load_tiff(written["tone_ramp_K"])

            # Identity calibration: raw counts -> reflectance
            max_val = 255.0
            calibration = fit_scanner_calibration(
                raw_counts=np.array([0.0, max_val]),
                nominal_reflectances=np.array([0.0, 1.0]),
                degree=1,
            )

            sheet = measure_sheet(
                tiff=tiff,
                calibration=calibration,
                config=PIPELINE_CONFIG,
                channel="K",
                method="TestMethod",
                printer_label="RegressionTest",
            )

        assert sheet.channel == "K"
        assert len(sheet.patches) == len(PIPELINE_CONFIG["measurement"]["tone_steps"])
        # Paper (0%) should be much brighter than ink (100%)
        assert sheet.r_paper > sheet.r_ink

    def test_measure_sheet_reflectance_values_in_bounds(self):
        from tvi.calibration_targets.target_generator import generate_all_targets
        from tvi.calibration.scanner_linearization import fit_scanner_calibration
        from tvi.io.tiff_io import load_tiff
        from tvi.measurement.measure_tone_ramps import measure_sheet

        with tempfile.TemporaryDirectory() as tmp:
            written = generate_all_targets(PIPELINE_CONFIG, Path(tmp) / "targets")
            tiff = load_tiff(written["tone_ramp_C"])
            calibration = fit_scanner_calibration(
                raw_counts=np.array([0.0, 255.0]),
                nominal_reflectances=np.array([0.0, 1.0]),
                degree=1,
            )
            sheet = measure_sheet(
                tiff=tiff,
                calibration=calibration,
                config=PIPELINE_CONFIG,
                channel="C",
            )

        for p in sheet.patches:
            assert 0.0 <= p.reflectance <= 1.0

    def test_measure_sheet_monotone_reflectance_vs_coverage(self):
        """Higher nominal ink coverage should give lower (darker) reflectance."""
        from tvi.calibration_targets.target_generator import generate_all_targets
        from tvi.calibration.scanner_linearization import fit_scanner_calibration
        from tvi.io.tiff_io import load_tiff
        from tvi.measurement.measure_tone_ramps import measure_sheet

        with tempfile.TemporaryDirectory() as tmp:
            written = generate_all_targets(PIPELINE_CONFIG, Path(tmp) / "targets")
            tiff = load_tiff(written["tone_ramp_K"])
            calibration = fit_scanner_calibration(
                raw_counts=np.array([0.0, 255.0]),
                nominal_reflectances=np.array([0.0, 1.0]),
                degree=1,
            )
            sheet = measure_sheet(
                tiff=tiff,
                calibration=calibration,
                config=PIPELINE_CONFIG,
                channel="K",
            )

        by_pct = sorted(sheet.patches, key=lambda p: p.nominal_pct)
        reflectances = [p.reflectance for p in by_pct]
        # Non-increasing as coverage increases (allow tiny numerical noise)
        for a, b in zip(reflectances, reflectances[1:]):
            assert b <= a + 1e-6