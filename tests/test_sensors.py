import math
import random
import unittest

from mathformula.sensors import (
    FitResult,
    fit_samples,
    fit_series,
    fmt_number,
    magnitude,
    _least_squares,
    _quality,
)


def sample_times(n, dt=0.02, jitter=0.0, seed=1):
    """Timestamps, optionally irregular the way DeviceMotion really is."""
    rng = random.Random(seed)
    t, clock = [], 0.0
    for _ in range(n):
        t.append(clock)
        clock += dt + (rng.uniform(-jitter, jitter) if jitter else 0.0)
    return t


class TestNumberFormatting(unittest.TestCase):
    def test_plain_decimal(self):
        self.assertEqual(fmt_number(9.80665), "9.807")

    def test_trailing_zeros_trimmed(self):
        self.assertEqual(fmt_number(2.5), "2.5")
        self.assertEqual(fmt_number(3.0), "3")

    def test_zero(self):
        self.assertEqual(fmt_number(0.0), "0")
        self.assertEqual(fmt_number(1e-15), "0")

    def test_negative(self):
        self.assertEqual(fmt_number(-4.9), "-4.9")

    def test_small_magnitude_uses_scientific(self):
        self.assertIn("\\times 10^{-6}", fmt_number(0.0000031))

    def test_large_magnitude_uses_scientific(self):
        self.assertIn("\\times 10^{6}", fmt_number(3100000.0))

    def test_nan_is_labelled(self):
        self.assertEqual(fmt_number(float("nan")), "\\mathrm{NaN}")


class TestLinearAlgebra(unittest.TestCase):
    def test_exact_solution(self):
        # y = 3x + 1 through three points
        design = [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]
        coeffs = _least_squares(design, [1.0, 4.0, 7.0])
        self.assertAlmostEqual(coeffs[0], 3.0, places=9)
        self.assertAlmostEqual(coeffs[1], 1.0, places=9)

    def test_singular_system_returns_none(self):
        # Duplicated column -> rank deficient
        design = [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
        self.assertIsNone(_least_squares(design, [1.0, 2.0, 3.0]))

    def test_quality_of_perfect_fit(self):
        r2, rmse = _quality([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertAlmostEqual(r2, 1.0)
        self.assertAlmostEqual(rmse, 0.0)

    def test_quality_of_flat_series(self):
        # Zero variance: an exact match still scores 1.0 rather than dividing by zero.
        r2, _ = _quality([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
        self.assertEqual(r2, 1.0)


class TestKnownSignals(unittest.TestCase):
    def test_recovers_constant(self):
        t = sample_times(60)
        fit = fit_series(t, [2.5] * 60, label="g")
        self.assertEqual(fit.best.model, "constant")
        self.assertAlmostEqual(fit.best.params["c"], 2.5, places=9)

    def test_recovers_linear(self):
        t = sample_times(80)
        y = [3.0 * ti - 1.25 for ti in t]
        fit = fit_series(t, y, label="v")
        self.assertEqual(fit.best.model, "linear")
        self.assertAlmostEqual(fit.best.params["c0"], 3.0, places=6)
        self.assertAlmostEqual(fit.best.params["c1"], -1.25, places=6)

    def test_recovers_quadratic_free_fall(self):
        t = sample_times(150)
        y = [-4.9 * ti**2 + 3.0 * ti + 1.5 for ti in t]
        fit = fit_series(t, y, label="h")
        self.assertEqual(fit.best.model, "quadratic")
        self.assertAlmostEqual(fit.best.params["c0"], -4.9, places=5)
        self.assertGreater(fit.best.r_squared, 0.9999)

    def test_recovers_exponential_decay(self):
        t = sample_times(120, dt=0.05)
        y = [5.0 * math.exp(-1.4 * ti) + 0.5 for ti in t]
        fit = fit_series(t, y, label="v")
        self.assertEqual(fit.best.model, "exponential")
        self.assertAlmostEqual(fit.best.params["k"], -1.4, places=3)
        self.assertAlmostEqual(fit.best.params["A"], 5.0, places=3)

    def test_recovers_sinusoid_from_irregular_samples(self):
        t = sample_times(300, dt=0.015, jitter=0.007)
        y = [9.81 + 0.31 * math.sin(2 * math.pi * 1.2 * ti + 0.45) for ti in t]
        fit = fit_series(t, y, label="|a|")
        self.assertEqual(fit.best.model, "sinusoid")
        self.assertAlmostEqual(fit.best.params["frequency_hz"], 1.2, places=3)
        self.assertAlmostEqual(fit.best.params["amplitude"], 0.31, places=3)
        self.assertAlmostEqual(fit.best.params["offset"], 9.81, places=3)

    def test_sinusoid_survives_noise(self):
        rng = random.Random(3)
        t = sample_times(400, dt=0.01, jitter=0.004)
        y = [2.0 * math.sin(2 * math.pi * 3.0 * ti) + rng.gauss(0, 0.05) for ti in t]
        fit = fit_series(t, y)
        self.assertEqual(fit.best.model, "sinusoid")
        self.assertAlmostEqual(fit.best.params["frequency_hz"], 3.0, places=2)

    def test_period_is_reported(self):
        t = sample_times(200, dt=0.02)
        y = [math.sin(2 * math.pi * 2.0 * ti) for ti in t]
        fit = fit_series(t, y)
        self.assertAlmostEqual(fit.best.params["period_s"], 0.5, places=3)


class TestModelSelection(unittest.TestCase):
    def test_noise_free_flat_line_is_not_overfitted(self):
        # Every model fits a flat line perfectly; the simplest must win.
        t = sample_times(100)
        fit = fit_series(t, [7.0] * 100)
        self.assertEqual(fit.best.model, "constant")

    def test_candidates_are_ranked_by_r_squared(self):
        t = sample_times(120)
        y = [2.0 * ti + 0.5 for ti in t]
        fit = fit_series(t, y)
        scores = [c.r_squared for c in fit.candidates]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_polynomial_candidates_always_offered(self):
        t = sample_times(200, dt=0.02)
        y = [math.sin(2 * math.pi * 1.5 * ti) for ti in t]
        models = {c.model for c in fit_series(t, y).candidates}
        self.assertTrue({"constant", "linear", "quadratic", "sinusoid"}.issubset(models))

    def test_degenerate_exponential_is_dropped(self):
        # On a zero-mean sine the best exponential collapses to A~0, which is a
        # meaningless formula; it must not be offered as a candidate at all.
        t = sample_times(200, dt=0.02)
        y = [math.sin(2 * math.pi * 1.5 * ti) for ti in t]
        self.assertNotIn("exponential", {c.model for c in fit_series(t, y).candidates})

    def test_exponential_offered_when_it_genuinely_fits(self):
        t = sample_times(120, dt=0.05)
        y = [5.0 * math.exp(-1.4 * ti) + 0.5 for ti in t]
        self.assertIn("exponential", {c.model for c in fit_series(t, y).candidates})

    def test_formula_is_expressed_in_time_since_first_sample(self):
        # t is shifted so the first sample sits at t=0, so a series starting at
        # t=2.0 yields the same formula as one starting at t=0. Callers reading
        # the constant term need to know it is relative, not absolute.
        y_at = lambda ti: 3.0 * ti - 1.25
        early = fit_series([0.0, 0.5, 1.0, 1.5, 2.0], [y_at(t) for t in (0.0, 0.5, 1.0, 1.5, 2.0)])
        late = fit_series([2.0, 2.5, 3.0, 3.5, 4.0], [y_at(t) for t in (2.0, 2.5, 3.0, 3.5, 4.0)])
        self.assertAlmostEqual(early.best.params["c1"], -1.25, places=6)
        self.assertAlmostEqual(late.best.params["c1"], y_at(2.0), places=6)
        self.assertAlmostEqual(early.best.params["c0"], late.best.params["c0"], places=9)

    def test_latex_uses_requested_symbols(self):
        t = sample_times(60)
        fit = fit_series(t, [3.0 * ti for ti in t], label="theta", independent="x")
        self.assertIn("theta(x)", fit.best.latex)


class TestValidation(unittest.TestCase):
    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            fit_series([0.0, 1.0], [1.0])

    def test_too_few_samples_raises(self):
        with self.assertRaises(ValueError):
            fit_series([0.0, 1.0], [1.0, 2.0])

    def test_nan_input_raises(self):
        with self.assertRaises(ValueError):
            fit_series([0.0, 1.0, 2.0, 3.0], [1.0, float("nan"), 2.0, 3.0])

    def test_unsorted_timestamps_are_sorted(self):
        t = [3.0, 0.0, 2.0, 1.0]
        y = [3.0, 0.0, 2.0, 1.0]
        fit = fit_series(t, y)
        self.assertEqual(fit.best.model, "linear")
        self.assertAlmostEqual(fit.best.params["c0"], 1.0, places=6)


class TestMagnitudeAndSamples(unittest.TestCase):
    def test_magnitude(self):
        self.assertEqual(magnitude([3.0], [4.0], [0.0]), [5.0])

    def test_fit_samples_converts_ms_to_seconds(self):
        # 2 Hz expressed on a millisecond clock must come back as 2 Hz.
        samples = [
            {"t": i * 10.0, "x": math.sin(2 * math.pi * 2.0 * (i * 0.01)), "y": 0.0, "z": 0.0}
            for i in range(300)
        ]
        fit = fit_samples(samples, channel="x")
        self.assertAlmostEqual(fit.best.params["frequency_hz"], 2.0, places=2)

    def test_fit_samples_magnitude_channel(self):
        samples = [{"t": i * 20.0, "x": 3.0, "y": 4.0, "z": 0.0} for i in range(40)]
        fit = fit_samples(samples)
        self.assertEqual(fit.label, "|a|")
        self.assertAlmostEqual(fit.best.params["c"], 5.0, places=6)

    def test_missing_axis_raises(self):
        samples = [{"t": i * 20.0, "x": 1.0} for i in range(40)]
        with self.assertRaises(ValueError):
            fit_samples(samples)

    def test_missing_named_channel_raises(self):
        samples = [{"t": i * 20.0, "x": 1.0, "y": 1.0, "z": 1.0} for i in range(40)]
        with self.assertRaises(ValueError):
            fit_samples(samples, channel="w")

    def test_missing_timestamp_raises(self):
        with self.assertRaises(ValueError):
            fit_samples([{"x": 1.0, "y": 1.0, "z": 1.0}] * 10)

    def test_empty_samples_raises(self):
        with self.assertRaises(ValueError):
            fit_samples([])

    def test_as_dict_is_json_safe(self):
        import json

        samples = [{"t": i * 20.0, "x": float(i), "y": 0.0, "z": 0.0} for i in range(40)]
        payload = fit_samples(samples, channel="x").as_dict()
        json.dumps(payload)  # must not raise
        self.assertIn("best", payload)
        self.assertIn("candidates", payload)


if __name__ == "__main__":
    unittest.main()
