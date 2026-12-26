"""Regression tests for the KdV solver and the file formats."""
import base64
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from kdv import Config, FourierStepper, collision, simulate, soliton
from simulate import write_csv, write_html


class SolverTests(unittest.TestCase):
    def test_single_exact_height_speed_and_mass(self):
        x = np.linspace(-45, 45, 901)
        pulse = soliton(x, 3, 2)
        self.assertAlmostEqual(x[pulse.argmax()], 6)
        self.assertAlmostEqual(pulse.max(), 1)
        self.assertAlmostEqual(0.1 * pulse.sum(), 2 * np.sqrt(2))

    def test_collision_symmetry_and_center_height(self):
        x = np.linspace(-20, 20, 161)
        a, b = 2.0, 0.65
        np.testing.assert_allclose(collision(x, 2, a, b), collision(-x, -2, a, b), atol=1e-13)
        self.assertAlmostEqual(collision(0, 0, a, b), (a-b)/2)

    def test_grid_and_output_times(self):
        cfg = Config(duration=0.63, dt=0.004, frames=11)
        run = simulate("single", cfg)
        self.assertLessEqual(cfg.step_size, cfg.dt)
        self.assertAlmostEqual(run.x[-1], cfg.length - cfg.length/cfg.points)
        self.assertEqual(run.times[0], 0)
        self.assertEqual(run.times[-1], cfg.duration)
        self.assertEqual(run.u.shape, (cfg.frames, cfg.points))
        self.assertEqual(run.u.dtype, np.float64)

    def test_constant_solution(self):
        stepper = FourierStepper(Config())
        spectrum = np.fft.rfft(np.full(stepper.n, 1.75))
        np.testing.assert_array_equal(stepper.advance(spectrum), spectrum)

    def test_single_accuracy_and_conservation(self):
        run = simulate("single")
        self.assertLess(run.error.max(), 1e-7)
        self.assertLess(np.ptp(run.mass), 1e-11)
        self.assertLess(np.ptp(run.squared_norm), 1e-7)

    def test_full_overtaking_collision(self):
        run = simulate("collision")
        self.assertLess(run.error.max(), 1e-5)
        self.assertLess(np.ptp(run.mass), 1e-11)
        self.assertLess(np.ptp(run.squared_norm), 1e-5)
        self.assertGreater(run.u[-1].argmax(), run.u[0].argmax())

    def test_step_refinement(self):
        def error(dt):
            cfg = Config(speed=2, duration=2, frames=11, dt=dt)
            return simulate("single", cfg).error.max()

        self.assertLess(error(0.01), error(0.02) / 8)

    def test_gaussian(self):
        run = simulate("gaussian")
        self.assertIsNone(run.reference)
        self.assertIsNone(run.error)
        self.assertLess(np.ptp(run.mass), 1e-10)
        self.assertLess(np.ptp(run.squared_norm) / run.squared_norm[0], 1e-4)

    def test_bad_parameters(self):
        for options in ({"points": 511}, {"dt": 0}, {"duration": float("nan")},
                        {"frames": 1}, {"length": 12}, {"fast": 0.4}, {"points": 64}):
            with self.subTest(**options), self.assertRaises(ValueError):
                simulate("collision", Config(**options))
        with self.assertRaises(ValueError):
            simulate("unknown")
        with self.assertRaisesRegex(ValueError, "Unstable"):
            simulate("single", Config(duration=8, dt=1, frames=9))


class ExportTests(unittest.TestCase):
    def test_html_preserves_float64_samples_and_has_no_external_assets(self):
        run = simulate("single", Config(frames=4, duration=0.09))
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "waves.html"
            write_html([run], target)
            html = target.read_text(encoding="utf-8")
            self.assertNotIn("<script src=", html)
            self.assertNotIn("<link ", html)
            encoded = html.split('id="data">', 1)[1].split("</script>", 1)[0]
            data = json.loads(encoded)[0]
            recovered = np.frombuffer(base64.b64decode(data["u"]), dtype="<f8")
            np.testing.assert_array_equal(recovered, run.u.ravel())
            self.assertEqual(data["times"], run.times.tolist())

    def test_csv_shape_and_optional_reference(self):
        cfg = Config(frames=3, duration=0.1)
        runs = [simulate(case, cfg) for case in ("single", "gaussian")]
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "waves.csv"
            write_csv(runs, target)
            with target.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2 * cfg.points * cfg.frames)
            self.assertEqual(float(rows[0]["reference"]), runs[0].reference[0, 0])
            self.assertEqual(float(rows[-1]["u"]), runs[1].u[-1, -1])
            self.assertEqual(rows[-1]["absolute_error"], "")

    def test_original_launcher_in_headless_mode(self):
        script = Path(__file__).resolve().parents[1] / "Soliton 1D sim.py"
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(script), "--case", "single", "--frames", "4",
                 "--duration", "0.12", "--html", "wave.html", "--csv", "wave.csv"],
                cwd=directory, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((Path(directory) / "wave.html").is_file())
            self.assertTrue((Path(directory) / "wave.csv").is_file())


if __name__ == "__main__":
    unittest.main()
