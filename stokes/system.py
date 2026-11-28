"""The strip-mapped, desingularized Babenko system in ball arithmetic, and the numerical
construction of Taylor polynomials of the branch (the numerics are not rigorous; the
rigorous checks are in verify.py).

Notation (see the paper):  h > 0 is the depth of the strip, d_k = |k| tanh(h|k|) is the
symbol of D, and r_k = (-1)^k sech(k h) are the Fourier coefficients of r = u_h'.  A disc
is given by its center Hc and radius delta, and H(t) = Hc + delta*t, |t| <= 1.

    F(v, lam; H) = lam*D v - r*v - H*Q(v),   Q(v) = v Dv + D(v^2)/2,
    ell(v)       = v(0) - v(pi) = 4*sum_{k odd >= 1} v_k.
"""
import numpy as np
from flint import arb, arb_poly, ctx

from .ft import FT
from . import numerics as num


def dvals(h, n):
    """Balls d_k = k tanh(h k), k = 0..n."""
    h = arb(h)
    return [arb(0)] + [k * (h * k).tanh() for k in range(1, n + 1)]


def r_FT(h, K):
    """(r truncated to |k| <= K) as an FT, and an upper bound for sum_{|k|>K} |r_k|."""
    h = arb(h)
    row = [arb(1)]
    for k in range(1, K + 1):
        s = 1 / (h * k).cosh()
        row.append(-s if k % 2 else s)
    q = (-h).exp()
    tail = 4 * q ** (K + 1) / (1 - q)          # sech(x) <= 2 exp(-x)
    return FT.from_even([row]), arb(tail.upper())


class Sys:
    """Precomputed data of the system for a given strip depth h and truncation K of r."""

    def __init__(self, h, K, nmax):
        self.h = arb(h)
        self.K = K
        self.d = dvals(h, nmax)
        self.r, self.rtail = r_FT(h, K)

    def D(self, f):
        return f.mul_symbol(self.d)

    def Q(self, v, deg=None):
        half = arb(1) / 2
        if deg is None:
            return v * self.D(v) + self.D(v * v).scale(half)
        return v.mul_trunc(self.D(v), deg) + self.D(v.mul_trunc(v, deg)).scale(half)

    def F(self, v, lam, Hc, delta, deg=None):
        """F(v(t), lam(t); Hc + delta t) with r truncated to |k| <= K, as an FT.
        lam is a list of balls (Taylor coefficients).  The neglected part is -(r - r_K)*v."""
        lamF = FT(0, [arb_poly([arb(c)]) for c in lam])
        HF = FT.affine(Hc, delta)
        if deg is None:
            return lamF * self.D(v) - self.r * v - HF * self.Q(v)
        return lamF.mul_trunc(self.D(v), deg) - self.r.mul_trunc(v, deg) - HF.mul_trunc(self.Q(v, deg), deg)


def ell_coeffs(v):
    """Taylor coefficients (in t) of ell(v(t)) for an even v."""
    out = []
    for r in v.even_rows():
        s = arb(0)
        for k in range(1, len(r), 2):
            s += r[k]
        out.append(4 * s)
    return out


# ----------------------------------------------------------------------------
# numerics (midpoints only)
# ----------------------------------------------------------------------------

def _to_float(x):
    return float(x.mid())


def _solve_factory(J, exact=False):
    """Return a function b -> J^{-1} b (double precision)."""
    Jinv = np.linalg.inv(J)
    return lambda b: Jinv @ b


def refine_center(v, lam, H, h, M, sweeps=8, sys=None):
    """Newton refinement of a float solution (v[0..M], lam) at height H in ball midpoints.
    Returns (v, lam, last residual, solver) where solver applies the inverse Jacobian."""
    if sys is None:
        sys = Sys(h, 2 * M + 2, 3 * M + 4)
    v = [arb(float(x)) for x in num.pad(np.asarray(v, float), M)]
    lam = arb(float(lam))
    J = num.jacobian(np.array([float(x.mid()) for x in v]), float(lam.mid()), float(H), float(h))
    solve = _solve_factory(J)
    rf = None
    for _ in range(sweeps):
        vF = FT.from_even([v])
        r = sys.F(vF, [lam], H, 0).even_rows()[0][: M + 1]
        r = r + [arb(0)] * (M + 1 - len(r))
        e = ell_coeffs(vF)[0] - 1
        rf = np.array([_to_float(x) for x in r] + [_to_float(e)])
        dx = -solve(rf)
        v = [(v[k] + float(dx[k])).mid() for k in range(M + 1)]
        lam = (lam + float(dx[M + 1])).mid()
    return v, lam, np.abs(rf).max(), solve


def taylor_branch(v0, lam0, Hc, delta, h, M, p, solve, extra=4, sys=None):
    """Taylor polynomial of degree p in t of the branch through (v0, lam0) at t = 0.

    Fixed-point sweeps x <- x - J0^{-1} Phi(x), coefficientwise in t; sweep s fixes the
    coefficient of t^s, and the extra sweeps refine all coefficients.
    """
    if sys is None:
        sys = Sys(h, 2 * M + 2, 3 * M + 4)
    rows = [list(v0)] + [[arb(0)] * (M + 1) for _ in range(p)]
    lam = [arb(lam0)] + [arb(0)] * p
    for s in range(p + extra):
        vF = FT.from_even(rows)
        Fr = sys.F(vF, lam, Hc, delta, deg=p).even_rows()
        el = ell_coeffs(vF)
        for j in range(p + 1):
            r = Fr[j][: M + 1]
            r = r + [arb(0)] * (M + 1 - len(r))
            e = el[j] - (1 if j == 0 else 0)
            rf = np.array([_to_float(x) for x in r] + [_to_float(e)])
            dx = -solve(rf)
            rows[j] = [(rows[j][k] + float(dx[k])).mid() for k in range(M + 1)]
            lam[j] = (lam[j] + float(dx[M + 1])).mid()
    return rows, lam


def reciprocal_taylor(rows, lam, Hc, delta, Dg, pg):
    """Float approximation of g(t) = 1/c(t), c = lam - 2 H v, as even coefficients
    garr[j][k], j = 0..pg, k = 0..Dg (computed pointwise on a grid and truncated)."""
    p = len(rows) - 1
    M = len(rows[0]) - 1
    n = 1 << int(np.ceil(np.log2(8 * max(M, Dg) + 64)))

    def grid(c):
        f = np.zeros(n // 2 + 1)
        f[: len(c)] = c
        return np.fft.irfft(f, n) * n

    vg = [grid(np.array([_to_float(x) for x in r])) for r in rows]
    lamf = [_to_float(x) for x in lam]
    Hc, delta = float(Hc), float(delta)
    cs = []
    for j in range(p + 2):
        cj = (lamf[j] if j <= p else 0.0) - 2 * Hc * (vg[j] if j <= p else 0.0)
        if j >= 1:
            cj = cj - 2 * delta * vg[j - 1]
        cs.append(cj)
    g = [1.0 / cs[0]]
    for m in range(1, pg + 1):
        s = 0.0
        for i in range(1, min(m, p + 1) + 1):
            s = s + cs[i] * g[m - i]
        g.append(-g[0] * s)
    out = []
    for gm in g:
        c = (np.fft.rfft(gm) / n).real
        out.append(c[: Dg + 1].copy())
    return out
