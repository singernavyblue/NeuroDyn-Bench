"""Bos et al. (eLife 99808), E/PV/SOM rates in Hz and time in ms."""

from dataclasses import astuple, dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import root

Structure = Literal["H0", "HP", "HE", "H_both"]
STRUCTURES = ("H0", "HP", "HE", "H_both")


def triple(value, name):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"{name} must be a finite E/PV/SOM vector")
    return v


@dataclass(frozen=True)
class Weights:
    """Unsigned magnitudes, receiver first. Feedback can be masked by Circuit."""

    ee: float = 0.8
    ep: float = 0.5
    pe: float = 1.0
    pp: float = 0.6
    es: float = 0.3
    ps: float = 0.8
    se: float = 0.2
    sp: float = 0.2

    def __post_init__(self):
        if any(not np.isfinite(x) or x < 0 for x in astuple(self)):
            raise ValueError("Weight magnitudes must be finite and nonnegative")


@dataclass(frozen=True)
class Circuit:
    structure: Structure
    weights: Weights = Weights()
    tau_ms: tuple[float, float, float] = (10.0, 10.0, 10.0)
    W: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.structure not in STRUCTURES:
            raise ValueError(f"Unknown structure {self.structure!r}")
        tau = triple(self.tau_ms, "tau_ms")
        if np.any(tau <= 0):
            raise ValueError("All time constants must be positive")
        object.__setattr__(self, "tau_ms", tuple(map(float, tau)))
        w = self.weights
        se = w.se if self.structure in ("HE", "H_both") else 0.0
        sp = w.sp if self.structure in ("HP", "H_both") else 0.0
        W = np.array([[w.ee, -w.ep, -w.es], [w.pe, -w.pp, -w.ps], [se, -sp, 0.0]])
        W.setflags(write=False)
        object.__setattr__(self, "W", W)

    def drive_for(self, rates):
        """Specify the positive fixed-point branch by its rates."""
        r = triple(rates, "rates")
        if np.any(r <= 0):
            raise ValueError("Inverse drive requires strictly positive rates")
        return 2 * np.sqrt(r) - self.W @ r

    def residual(self, rates, drive):
        return np.maximum(self.W @ rates + drive, 0.0) ** 2 / 4 - rates

    def rhs(self, rates, drive):
        return self.residual(rates, drive) / self.tau_ms

    def fixed_point(self, drive, guess):
        """Local equilibrium near guess, with no stability or uniqueness claim."""
        u, r = triple(drive, "drive"), triple(guess, "guess")
        if np.any(r < 0):
            raise ValueError("Negative firing-rate guess")
        result = root(lambda y: self.residual(y, u), r, tol=1e-12)
        if not result.success:
            raise ArithmeticError(f"Fixed point solver failed: {result.message}")
        candidate = triple(result.x, "fixed point")
        if np.min(candidate) < -1e-10:
            raise ArithmeticError("Negative firing rate at root")
        candidate = np.maximum(0.0, candidate)
        err = np.max(np.abs(self.residual(candidate, u)))
        if not np.isfinite(err) or err > 1e-9:
            raise ArithmeticError(f"Fixed point residual {err} Hz: {result.message}")
        return candidate

    def jacobian(self, rates, drive):
        """Time-domain derivative, in 1/ms. Rectification precedes squaring."""
        b = np.maximum(self.W @ triple(rates, "rates") + triple(drive, "drive"), 0.0) / 2
        return (b[:, None] * self.W - np.eye(3)) / np.asarray(self.tau_ms)[:, None]

    def paper_matrix(self, rates):
        """Eq. 18 at a positive fixed point. Its negative inverse is static response."""
        r = triple(rates, "rates")
        if np.any(r <= 0):
            raise ValueError("Eq. 18 requires an active working point")
        return self.W - np.diag(1 / np.sqrt(r))


def margin(jacobian):
    eigenvalues = np.linalg.eigvals(jacobian)
    if not np.isfinite(eigenvalues).all():
        raise ArithmeticError("Non-finite spectrum")
    return float(-eigenvalues.real.max())


@dataclass(frozen=True)
class Local:
    """Static responses are reported only on the stable branch."""

    margin: float
    e_mode: float
    response: np.ndarray | None = None
    gain_slope: float | None = None
    margin_slope: float | None = None

    @property
    def gain(self):
        return float(self.response[0, :2].sum()) if self.response is not None else None

    def labels(self):
        ok = self.margin > 0
        return {
            "unstable": self.margin < 0,
            "isn": ok and self.e_mode > 0,
            "pv_paradox": ok and bool(self.response[1, 1] < 0),
            "som_paradox": ok and bool(self.response[2, 2] < 0),
            "joint_increase": (
                ok
                and self.margin_slope is not None
                and self.gain_slope > 0
                and self.margin_slope > 0
            ),
        }


def analyze(net: Circuit, rates) -> Local:
    """Local responses to infinitesimal external input, without changing W."""
    r = triple(rates, "rates")
    J = net.jacobian(r, net.drive_for(r))
    m, e_mode = margin(J), float(J[0, 0])
    if m <= 0:
        return Local(m, e_mode)
    L = np.linalg.solve(-net.paper_matrix(r), np.eye(3))
    dr = L[:, 2]  # d r / d I_S
    dL = L @ np.diag(dr / (2 * r**1.5)) @ L
    dJ = (dr / (2 * np.sqrt(r) * net.tau_ms))[:, None] * net.W

    # A conjugate pair has a common real-part derivative. Do not assign
    # a derivative at a mode switch or a defective leading eigenvalue.
    eig, V = np.linalg.eig(J)
    lead = eig.real.argmax()
    tied = eig[np.isclose(eig.real, eig[lead].real, rtol=0, atol=1e-10)]
    simple = len(tied) == 1 or (len(tied) == 2 and abs(eig[lead].imag) > 1e-10)
    slope = None
    if simple and np.linalg.cond(V) < 1e10:
        slope = -float(np.linalg.solve(V, dJ @ V[:, lead])[lead].real)
    return Local(m, e_mode, L, float(dL[0, :2].sum()), slope)
