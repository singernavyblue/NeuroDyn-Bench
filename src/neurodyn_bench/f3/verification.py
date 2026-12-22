"""Numerical checks independent of the analytic Jacobian and its derivatives."""

import numpy as np
from scipy.optimize import root

from .integration import scalar_field
from .model import Circuit, Local, margin


def numerical_jacobian(net, rates, drive, h=1e-5):
    """Differentiate the scalar rate ODE at fixed drive, not along the scan."""
    f = scalar_field(net)
    return np.column_stack(
        [(f(rates + d, drive) - f(rates - d, drive)) / (2 * h) for d in h * np.eye(3)]
    )


def numerical_local(net: Circuit, rates, h=1e-4):
    """Re-solve perturbed equilibria and independently difference all responses."""
    u0 = net.drive_for(rates)
    J = numerical_jacobian(net, rates, u0)
    m, e_mode = margin(J), float(J[0, 0])
    if m <= 0:
        return Local(m, e_mode)
    f = scalar_field(net)

    def equilibrium(u):
        # Solve in total input coordinates, distinct from Circuit.fixed_point.
        q0 = 2 * np.sqrt(rates)
        sol = root(lambda q: net.W @ (0.25 * np.maximum(q, 0.0) ** 2) + u - q, q0, tol=1e-12)
        if not sol.success:
            raise ArithmeticError(f"Probe solver failed at {u}: {sol.message}")
        y = 0.25 * np.maximum(sol.x, 0.0) ** 2
        residual = np.max(np.abs(f(y, u) * net.tau_ms))
        if not np.isfinite(residual) or residual > 1e-9:
            raise ArithmeticError(f"Unresolved probe equilibrium at {u}")
        return y

    def change(u, d):
        return (equilibrium(u + d) - equilibrium(u - d)) / (2 * h)

    directions = h * np.eye(3)
    response = np.column_stack([change(u0, d) for d in directions])
    stim = directions[0] + directions[1]
    hi, lo = u0 + directions[2], u0 - directions[2]

    def at(u):
        return margin(numerical_jacobian(net, equilibrium(u), u))

    dg = float((change(hi, stim)[0] - change(lo, stim)[0]) / (2 * h))
    dm = (at(hi) - at(lo)) / (2 * h)
    return Local(m, e_mode, response, dg, dm)
