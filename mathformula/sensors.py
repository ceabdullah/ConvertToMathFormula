"""Fit closed-form formulas to sensor time series.

Phone motion sensors emit a stream of (timestamp, value) samples. "Converting
that to a math formula" means finding the simplest closed form that reproduces
the signal: a constant, a trend, a parabola, a decaying exponential, or an
oscillation.

Everything here is deterministic and dependency-free — no model call, no
network. Sampling from phone sensors is irregular (browsers coalesce and drop
DeviceMotion events), so the sinusoid search fits candidate frequencies by
least squares against the real timestamps rather than assuming a uniform grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

MIN_SAMPLES = 4
MIN_SINUSOID_SAMPLES = 12
MAX_FREQUENCY_HZ = 30.0
FREQUENCY_GRID = 240


@dataclass
class FitResult:
    model: str
    latex: str
    params: dict[str, float]
    r_squared: float
    rmse: float

    def as_dict(self) -> dict:
        return {
            "model": self.model,
            "latex": self.latex,
            "params": {k: round(v, 6) for k, v in self.params.items()},
            "r_squared": round(self.r_squared, 6),
            "rmse": round(self.rmse, 6),
        }


@dataclass
class SeriesFit:
    """All candidate fits for one channel, best first."""

    label: str
    unit: str
    sample_count: int
    duration: float
    candidates: list[FitResult] = field(default_factory=list)

    @property
    def best(self) -> FitResult:
        return self.candidates[0]

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "unit": self.unit,
            "sample_count": self.sample_count,
            "duration": round(self.duration, 4),
            "best": self.best.as_dict(),
            "candidates": [c.as_dict() for c in self.candidates],
        }


# --------------------------------------------------------------------------
# Small dense linear algebra (normal equations + Gaussian elimination)
# --------------------------------------------------------------------------


def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float] | None:
    """Solve a small square system with partial pivoting. None if singular."""
    n = len(matrix)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]

        pivot_value = aug[col][col]
        for row in range(col + 1, n):
            factor = aug[row][col] / pivot_value
            if factor == 0.0:
                continue
            for k in range(col, n + 1):
                aug[row][k] -= factor * aug[col][k]

    out = [0.0] * n
    for row in range(n - 1, -1, -1):
        total = aug[row][n] - sum(aug[row][k] * out[k] for k in range(row + 1, n))
        out[row] = total / aug[row][row]
    return out


def _least_squares(design: list[list[float]], y: Sequence[float]) -> list[float] | None:
    """Least-squares coefficients for `design @ c ~= y`."""
    if not design:
        return None
    width = len(design[0])
    ata = [[0.0] * width for _ in range(width)]
    aty = [0.0] * width

    for row, target in zip(design, y):
        for i in range(width):
            aty[i] += row[i] * target
            for j in range(i, width):
                ata[i][j] += row[i] * row[j]
    for i in range(width):
        for j in range(i):
            ata[i][j] = ata[j][i]

    return _solve(ata, aty)


def _quality(y: Sequence[float], predicted: Sequence[float]) -> tuple[float, float]:
    """Return (r_squared, rmse). r_squared is 1.0 for a flat series matched exactly."""
    n = len(y)
    mean = sum(y) / n
    ss_res = sum((a - b) ** 2 for a, b in zip(y, predicted))
    ss_tot = sum((a - mean) ** 2 for a in y)
    rmse = math.sqrt(ss_res / n)

    if ss_tot < 1e-18:
        return (1.0 if ss_res < 1e-18 else 0.0), rmse
    return 1.0 - ss_res / ss_tot, rmse


# --------------------------------------------------------------------------
# LaTeX number formatting
# --------------------------------------------------------------------------


def fmt_number(value: float, sig: int = 4) -> str:
    """Format a float for LaTeX, using \\times 10^{n} for extreme magnitudes."""
    if value != value or value in (float("inf"), float("-inf")):
        return "\\mathrm{NaN}"
    if abs(value) < 1e-12:
        return "0"

    exponent = math.floor(math.log10(abs(value)))
    if exponent < -4 or exponent >= 5:
        mantissa = value / (10.0**exponent)
        mantissa_text = f"{mantissa:.{max(sig - 1, 0)}f}".rstrip("0").rstrip(".")
        return f"{mantissa_text} \\times 10^{{{exponent}}}"

    decimals = max(sig - 1 - exponent, 0)
    text = f"{value:.{decimals}f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-") else "0"


def _signed(value: float) -> str:
    """Render a term as ' + x' or ' - x' for chaining in a polynomial."""
    return f" - {fmt_number(abs(value))}" if value < 0 else f" + {fmt_number(value)}"


# --------------------------------------------------------------------------
# Individual model fits
# --------------------------------------------------------------------------


def _fit_constant(t: Sequence[float], y: Sequence[float], dep: str, ind: str) -> FitResult:
    c = sum(y) / len(y)
    r2, rmse = _quality(y, [c] * len(y))
    return FitResult(
        model="constant",
        latex=f"{dep}({ind}) = {fmt_number(c)}",
        params={"c": c},
        r_squared=r2,
        rmse=rmse,
    )


def _fit_polynomial(
    t: Sequence[float], y: Sequence[float], degree: int, dep: str, ind: str
) -> FitResult | None:
    if len(t) < degree + 2:
        return None
    design = [[ti**p for p in range(degree, -1, -1)] for ti in t]
    coeffs = _least_squares(design, y)
    if coeffs is None:
        return None

    predicted = [sum(c * (ti**p) for c, p in zip(coeffs, range(degree, -1, -1))) for ti in t]
    r2, rmse = _quality(y, predicted)

    lead = coeffs[0]
    terms = []
    if degree == 1:
        terms.append(f"{fmt_number(lead)}{ind}")
        terms.append(_signed(coeffs[1]))
        name = "linear"
    else:
        terms.append(f"{fmt_number(lead)}{ind}^{{{degree}}}")
        for power, coefficient in zip(range(degree - 1, 0, -1), coeffs[1:-1]):
            suffix = f"{ind}^{{{power}}}" if power > 1 else ind
            terms.append(f"{_signed(coefficient)}{suffix}")
        terms.append(_signed(coeffs[-1]))
        name = "quadratic" if degree == 2 else f"poly{degree}"

    return FitResult(
        model=name,
        latex=f"{dep}({ind}) = " + "".join(terms),
        params={f"c{i}": c for i, c in enumerate(coeffs)},
        r_squared=r2,
        rmse=rmse,
    )


def _fit_exponential(t: Sequence[float], y: Sequence[float], dep: str, ind: str) -> FitResult | None:
    """y = A e^{k t} + C, with k found by grid search and A, C by least squares."""
    duration = t[-1] - t[0]
    if len(t) < 6 or duration <= 0:
        return None

    def evaluate(rate: float):
        if abs(rate * duration) > 40:  # exp() would overflow
            return None
        design = [[math.exp(rate * ti), 1.0] for ti in t]
        coeffs = _least_squares(design, y)
        if coeffs is None:
            return None
        predicted = [coeffs[0] * math.exp(rate * ti) + coeffs[1] for ti in t]
        r2, rmse = _quality(y, predicted)
        return coeffs, r2, rmse

    step = 1.0 / duration
    best_k, best = None, None
    for index in range(1, 61):
        for sign in (-1.0, 1.0):
            k = sign * index * step
            result = evaluate(k)
            if result and (best is None or result[1] > best[1]):
                best_k, best = k, result

    if best is None or best_k is None:
        return None

    # Refine around the winning grid point; the coarse grid lands within one
    # step of the true rate, and bisection closes the rest.
    for _ in range(50):
        step *= 0.5
        for candidate in (best_k - step, best_k + step):
            result = evaluate(candidate)
            if result and result[1] > best[1]:
                best_k, best = candidate, result

    k = best_k
    (amplitude, offset), r2, rmse = best
    if abs(amplitude) < 1e-9:
        return None

    exponent = f"{fmt_number(k)}{ind}"
    return FitResult(
        model="exponential",
        latex=f"{dep}({ind}) = {fmt_number(amplitude)}e^{{{exponent}}}{_signed(offset)}",
        params={"A": amplitude, "k": k, "C": offset},
        r_squared=r2,
        rmse=rmse,
    )


def _sinusoid_at(t: Sequence[float], y: Sequence[float], freq: float):
    omega = 2.0 * math.pi * freq
    design = [[math.sin(omega * ti), math.cos(omega * ti), 1.0] for ti in t]
    coeffs = _least_squares(design, y)
    if coeffs is None:
        return None
    a, b, offset = coeffs
    predicted = [a * math.sin(omega * ti) + b * math.cos(omega * ti) + offset for ti in t]
    r2, rmse = _quality(y, predicted)
    return coeffs, r2, rmse


def _fit_sinusoid(t: Sequence[float], y: Sequence[float], dep: str, ind: str) -> FitResult | None:
    """y = A sin(2*pi*f*t + phi) + C.

    Frequency is grid-searched by least-squares residual rather than by FFT, so
    irregular sample spacing (normal for DeviceMotion) does not bias it.
    """
    n = len(t)
    duration = t[-1] - t[0]
    if n < MIN_SINUSOID_SAMPLES or duration <= 0:
        return None

    gaps = sorted(t[i + 1] - t[i] for i in range(n - 1))
    median_gap = gaps[len(gaps) // 2]
    if median_gap <= 0:
        return None

    f_min = 0.5 / duration
    f_max = min(0.5 / median_gap, MAX_FREQUENCY_HZ)
    if f_max <= f_min:
        return None

    step = (f_max - f_min) / FREQUENCY_GRID
    best_freq, best = None, None
    for i in range(FREQUENCY_GRID + 1):
        freq = f_min + i * step
        result = _sinusoid_at(t, y, freq)
        if result and (best is None or result[1] > best[1]):
            best_freq, best = freq, result

    if best is None or best_freq is None:
        return None

    # Refine around the winning grid point.
    for _ in range(40):
        step *= 0.5
        for candidate in (best_freq - step, best_freq + step):
            if candidate <= 0:
                continue
            result = _sinusoid_at(t, y, candidate)
            if result and result[1] > best[1]:
                best_freq, best = candidate, result

    (a, b, offset), r2, rmse = best
    amplitude = math.hypot(a, b)
    if amplitude < 1e-9:
        return None
    phase = math.atan2(b, a)

    omega = f"2\\pi \\cdot {fmt_number(best_freq)}{ind}"
    phase_text = _signed(phase)
    return FitResult(
        model="sinusoid",
        latex=(
            f"{dep}({ind}) = {fmt_number(amplitude)}"
            f"\\sin\\left({omega}{phase_text}\\right){_signed(offset)}"
        ),
        params={
            "amplitude": amplitude,
            "frequency_hz": best_freq,
            "phase_rad": phase,
            "offset": offset,
            "period_s": 1.0 / best_freq if best_freq else float("inf"),
        },
        r_squared=r2,
        rmse=rmse,
    )


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

_FITTERS: tuple[Callable[..., FitResult | None], ...] = (
    lambda t, y, d, i: _fit_polynomial(t, y, 1, d, i),
    lambda t, y, d, i: _fit_polynomial(t, y, 2, d, i),
    _fit_exponential,
    _fit_sinusoid,
)


def fit_series(
    timestamps: Sequence[float],
    values: Sequence[float],
    *,
    label: str = "y",
    unit: str = "",
    dependent: str | None = None,
    independent: str = "t",
) -> SeriesFit:
    """Fit every candidate model to one channel and rank them by R^2.

    Timestamps may be in any monotonic unit; they are shifted to start at zero.
    """
    if len(timestamps) != len(values):
        raise ValueError(
            f"timestamps and values differ in length: {len(timestamps)} vs {len(values)}"
        )
    if len(timestamps) < MIN_SAMPLES:
        raise ValueError(f"Need at least {MIN_SAMPLES} samples, got {len(timestamps)}.")
    if any(v != v for v in values):
        raise ValueError("Series contains NaN values.")

    paired = sorted(zip(timestamps, values), key=lambda p: p[0])
    t0 = paired[0][0]
    t = [p[0] - t0 for p in paired]
    y = [float(p[1]) for p in paired]

    dep = dependent or label
    candidates = [_fit_constant(t, y, dep, independent)]
    for fitter in _FITTERS:
        try:
            result = fitter(t, y, dep, independent)
        except (ValueError, OverflowError, ZeroDivisionError):
            result = None
        if result is not None and result.r_squared == result.r_squared:
            candidates.append(result)

    # Rank by fit, but make a more complex model earn its place: it must beat
    # the constant baseline by a real margin, not by numerical noise.
    candidates.sort(key=lambda c: (-c.r_squared, _COMPLEXITY.get(c.model, 9)))
    baseline = next(c for c in candidates if c.model == "constant")
    if candidates[0] is not baseline and candidates[0].r_squared - baseline.r_squared < 1e-6:
        candidates.remove(baseline)
        candidates.insert(0, baseline)

    return SeriesFit(
        label=label,
        unit=unit,
        sample_count=len(t),
        duration=t[-1] - t[0],
        candidates=candidates,
    )


_COMPLEXITY = {"constant": 0, "linear": 1, "quadratic": 2, "exponential": 3, "sinusoid": 4}


def magnitude(x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> list[float]:
    """Euclidean magnitude of a 3-axis channel."""
    return [math.sqrt(a * a + b * b + c * c) for a, b, c in zip(x, y, z)]


def fit_samples(samples: Sequence[dict], *, channel: str = "magnitude", unit: str = "") -> SeriesFit:
    """Fit a formula to `[{"t": .., "x": .., "y": .., "z": ..}, ...]` from the browser.

    Timestamps arrive in milliseconds; they are converted to seconds so the
    fitted frequencies come out in Hz.
    """
    if not samples:
        raise ValueError("No samples provided.")

    try:
        t = [float(s["t"]) / 1000.0 for s in samples]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Samples need a numeric 't' field in milliseconds: {exc}") from exc

    if channel == "magnitude":
        for axis in ("x", "y", "z"):
            if any(axis not in s for s in samples):
                raise ValueError("Magnitude needs x, y and z on every sample.")
        values = magnitude(
            [float(s["x"]) for s in samples],
            [float(s["y"]) for s in samples],
            [float(s["z"]) for s in samples],
        )
        label = "|a|"
    else:
        if any(channel not in s for s in samples):
            raise ValueError(f"Not every sample has a '{channel}' field.")
        values = [float(s[channel]) for s in samples]
        label = channel

    return fit_series(t, values, label=label, unit=unit)
