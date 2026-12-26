"""Periodic Korteweg-de Vries solver for u_t + 6 u u_x + u_xxx = 0."""
from dataclasses import dataclass
import math

import numpy as np


CASES = ("collision", "single", "gaussian")


@dataclass(frozen=True)
class Config:
    length: float = 100.0
    points: int = 512
    duration: float = 24.0
    dt: float = 0.005
    frames: int = 241
    speed: float = 1.0
    fast: float = 2.0
    slow: float = 0.65
    amplitude: float = 0.9
    width: float = 4.5

    def validate(self, case):
        if case not in CASES:
            raise ValueError(f"Unknown experiment: {case}")
        if not isinstance(self.points, int) or not 64 <= self.points <= 8192 or self.points % 2:
            raise ValueError("Use an even number of grid points from 64 to 8192.")
        if not isinstance(self.frames, int) or not 2 <= self.frames <= 2001:
            raise ValueError("Use 2 to 2001 saved frames.")
        for name in ("length", "duration", "dt", "speed", "fast", "slow", "amplitude", "width"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        if self.duration / self.dt > 2_000_000:
            raise ValueError("Too many time steps. Increase dt or shorten the simulation.")
        if case == "collision" and (self.fast <= self.slow or math.isclose(self.fast, self.slow)):
            raise ValueError("Choose distinct wave speeds with fast greater than slow.")
        if case == "gaussian":
            if 12 * self.width > self.length:
                raise ValueError("Use a domain at least 12 Gaussian widths long.")
            if self.width < 2 * self.length / self.points:
                raise ValueError("Increase the grid resolution for this Gaussian.")
        else:
            speeds = (self.speed,) if case == "single" else (self.fast, self.slow)
            phase_margin = 0.0
            if case == "collision":
                p, q = math.sqrt(self.fast), math.sqrt(self.slow)
                phase_margin = 2 * math.log((p+q) / (p-q))
            for c in speeds:
                # The reference lives on the real line. Keep its tails off the seam.
                if self.duration * c + (24 + phase_margin) / math.sqrt(c) > self.length:
                    raise ValueError("Increase length or reduce duration to keep waves away from the seam.")
                if self.length / self.points * math.sqrt(c) > 0.65:
                    raise ValueError("Increase grid points to resolve the narrowest wave.")

    @property
    def substeps(self):
        return max(1, math.ceil((self.duration / (self.frames - 1)) / self.dt - 1e-12))

    @property
    def step_size(self):
        return self.duration / ((self.frames - 1) * self.substeps)


@dataclass
class Run:
    case: str
    config: Config
    x: np.ndarray
    times: np.ndarray
    u: np.ndarray
    reference: np.ndarray | None
    mass: np.ndarray
    squared_norm: np.ndarray

    @property
    def error(self):
        if self.reference is None:
            return None
        return np.max(np.abs(self.u - self.reference), axis=1)


def soliton(x, t, speed):
    """Exact pulse on the line, centered at x=0 at time zero."""
    z = np.sqrt(speed) * (x - speed * t)
    decay = np.exp(-np.abs(z))
    return 2 * speed * decay / (1 + decay)**2


def collision(x, t, fast, slow):
    """Exact two-soliton interaction, centered in space and time.

    For tau = 1 + exp(a) + exp(b) + A exp(a+b), u = 2 d_x^2 log(tau).
    Its second log derivative is a weighted variance of the four slopes.
    Subtracting the largest exponent avoids overflow in the tails.
    """
    p, q = np.sqrt(fast), np.sqrt(slow)
    log_a = 2 * np.log((p - q) / (p + q))
    a = p * (x - fast * t) - 0.5 * log_a
    b = q * (x - slow * t) - 0.5 * log_a
    exponents = np.stack([np.zeros_like(a), a, b, a + b + log_a])
    weights = np.exp(exponents - exponents.max(axis=0))
    weights /= weights.sum(axis=0)
    slopes = np.array([0, p, q, p+q]).reshape((4,) + (1,) * np.ndim(a))
    mean = (weights * slopes).sum(axis=0)
    return 2 * (weights * (slopes - mean)**2).sum(axis=0)


def initial_and_reference(case, config, x, times):
    """Return the initial data and, when available, exact comparison frames."""
    if case == "gaussian":
        z = (x - config.length / 3) / config.width
        return config.amplitude * np.exp(-0.5 * z**2), None
    centered = x - config.length / 2
    reference = np.empty((len(times), len(x)))
    for i, t in enumerate(times - config.duration / 2):
        if case == "single":
            reference[i] = soliton(centered, t, config.speed)
        else:
            reference[i] = collision(centered, t, config.fast, config.slow)
    return reference[0], reference


class FourierStepper:
    """Real FFT in space and fourth-order integration in the rotating frame."""

    def __init__(self, config):
        self.n = config.points
        self.h = config.step_size
        k = 2 * np.pi * np.fft.rfftfreq(self.n, d=config.length / self.n)
        # Keep only |mode| < N/3, including after evaluating the quadratic term.
        self.keep = 3 * np.arange(len(k)) < self.n
        self.derivative = -3j * k * self.keep
        self.half = np.exp(0.5j * k**3 * self.h)
        self.full = self.half**2

    def nonlinear(self, spectrum):
        physical = np.fft.irfft(spectrum, n=self.n)
        return self.derivative * np.fft.rfft(physical * physical)

    def advance(self, spectrum):
        # Factor out exp(i k^3 t) over this step. Each stage is transformed
        # to physical time for the nonlinearity, then back to the step origin.
        h, half, full = self.h, self.half, self.full
        a = self.nonlinear(spectrum)
        b = half.conj() * self.nonlinear(half * (spectrum + 0.5*h*a))
        c = half.conj() * self.nonlinear(half * (spectrum + 0.5*h*b))
        d = full.conj() * self.nonlinear(full * (spectrum + h*c))
        return full * (spectrum + h/6 * (a + 2*b + 2*c + d))


def simulate(case="collision", config=Config()):
    """Integrate one experiment. The last sample is always at the requested time."""
    config.validate(case)
    dx = config.length / config.points
    x = np.arange(config.points) * dx
    times = np.linspace(0, config.duration, config.frames)
    initial, reference = initial_and_reference(case, config, x, times)
    method = FourierStepper(config)
    spectrum = np.fft.rfft(initial) * method.keep
    u = np.empty((config.frames, config.points))
    u[0] = np.fft.irfft(spectrum, n=config.points)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for frame in range(1, config.frames):
                for _ in range(config.substeps):
                    spectrum = method.advance(spectrum)
                u[frame] = np.fft.irfft(spectrum, n=config.points)
            mass = dx * u.sum(axis=1)
            squared_norm = dx * np.sum(u*u, axis=1)
            if not np.isfinite(squared_norm).all() or squared_norm[0] == 0:
                raise FloatingPointError
            if np.max(np.abs(squared_norm / squared_norm[0] - 1)) > 0.01:
                raise FloatingPointError
    except FloatingPointError as exc:
        raise ValueError("Unstable run. Reduce dt and check grid resolution.") from exc
    return Run(case, config, x, times, u, reference, mass, squared_norm)
