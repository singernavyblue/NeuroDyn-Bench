"""Static/cofactor root partition and characteristic-polynomial sensitivity.

Put t=sqrt(x). A=I-BW is affine in t. The spectrum used below is that of
-A=10J, never the spectrum of W-B^-1. Candidate transitions include real and
Hopf stability loss, eigenvalue collisions and switches, and both derivatives
of the joint criterion. Polynomial roots are found in double precision; this
is an independent numerical audit, not an interval-arithmetic proof.
"""
import numpy as np
from numpy.polynomial import Polynomial as Poly

from .nd09_public import LABELS


def _adj(m):
    return [[m[(j+1)%3][(i+1)%3]*m[(j+2)%3][(i+2)%3] -
             m[(j+1)%3][(i+2)%3]*m[(j+2)%3][(i+1)%3]
             for j in range(3)] for i in range(3)]


def _resultant(a, b, c, u, v, w):
    """det(q(C)) for C companion of z^3+a*z^2+b*z+c and q=u*z^2+v*z+w."""
    m = [[w, -c*u, c*(a*u-v)],
         [v, w-b*u, (a*b-c)*u-b*v],
         [u, v-a*u, (a*a-b)*u-a*v+w]]
    adj = _adj(m)
    return sum(m[0][j]*adj[j][0] for j in range(3))


def _critical(scan):
    if list(scan["tau_ms"]) != [10, 10, 10]:
        raise ValueError("only equal 10 ms time constants in this scan")
    w = scan["W"]
    t = [Poly([0, 1]), Poly([np.sqrt(scan["pv"])]), Poly([np.sqrt(scan["som"])])]
    m = [[int(i == j) - t[i]*w[i][j] for j in range(3)] for i in range(3)]
    adj = _adj(m)
    a = sum(m[i][i] for i in range(3))
    b = sum(adj[i][i] for i in range(3))
    c = sum(m[0][i]*adj[i][0] for i in range(3))
    # Coefficients of det(zI+A), cofactor signs and changes of leading mode.
    disc = a*a*b*b - 4*b**3 - 4*a**3*c - 27*c*c + 18*a*b*c
    roots = [m[0][0], adj[1][1], adj[2][2], c, a*b-c, disc, 2*a**3-9*a*b+27*c]
    # L=N/c. Calculate dG/dI_s and derivatives u,v,h of a,b,c after
    # clearing their positive denominators in the stable region.
    n = [[adj[i][j]*t[j] for j in range(3)] for i in range(3)]
    u = v = h = dg = 0
    for i in range(3):
        j, k = (i+1) % 3, (i+2) % 3
        other = t[j]*t[k]
        db = n[i][2]*other
        dg += n[0][i]*n[i][2]*(n[i][0]+n[i][1])*other**3
        u -= db*w[i][i]
        v += db*(-w[i][i]*(m[j][j]+m[k][k]) + w[i][j]*m[j][i] + w[i][k]*m[k][i])
        h -= db*sum(w[i][l]*adj[l][i] for l in range(3))
    roots.append(dg)
    if w[2][0] == 0 and w[2][1] == 0:
        # Fixed -1 mode is always shared with the derivative polynomial.
        # Strip z+1 before finding stationary real roots of the quadratic.
        roots += [u, h*h-(a-1)*u*h+c*u*u, a-2, 2-a+c]
    else:
        # For a conjugate leading pair, 2 Re z = -a - (third real root).
        roots += [_resultant(a, b, c, u, v, h),
                  _resultant(a, b, c, -2*u, v-2*a*u, h-b*u)]
    points = [scan["low"], scan["high"]]
    for poly in roots:
        for z in poly.roots():
            if z.real > 0 and abs(z.imag) < 1e-6:
                x = float(z.real**2)
                if scan["low"] < x < scan["high"]:
                    points.append(x)
    return sorted(set(points)), (a, b, c, u, v, h, dg)


def analytic(scan):
    points, polys = _critical(scan)
    out = {label: [] for label in LABELS}
    max_static_residual = 0
    w = np.array(scan["W"])
    previous = [False]*5
    for lo, hi in zip(points, points[1:]):
        x = (lo+hi)/2
        t = np.sqrt([x, scan["pv"], scan["som"]])
        a, b, c, u, v, h, dg = [p(t[0]) for p in polys]
        jac = (t[:, None]*w - np.eye(3)) / 10
        lam = 10*np.linalg.eigvals(jac)
        lead = lam[lam.real.argmax()]
        stable = lead.real < 0
        labels = [False, not stable, False, False, False]
        if stable:
            response = np.linalg.solve(-jac*10, np.diag(t))
            static = w-np.diag(1/t)
            residual = np.max(np.abs(static @ response + np.eye(3)))
            max_static_residual = max(max_static_residual, float(residual))
            # dm/dI_s has sign Re(q(z)/p'(z)), p = det(zI - 10J).
            den = (3*lead+2*a)*lead + b
            dm = (((u*lead+v)*lead+h)/den).real if abs(den)>1e-13 else 0
            if w[2, 0] == w[2, 1] == 0 and abs(lead+1) < 1e-10:
                dm = 0  # constant when the last diagonal dominates
            labels = [jac[0, 0] > 0, False, response[1, 1] < 0,
                      response[2, 2] < 0, dg > 0 and dm > 0]
        for key, last, flag in zip(LABELS, previous, labels):
            if flag:
                if last:
                    out[key][-1][1] = hi
                else:
                    out[key].append([lo, hi])
        previous = labels
    return out, len(points)-1, max_static_residual
