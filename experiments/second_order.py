"""Numerical check of the coefficient of second order in the proof of the instability theorem.
Double precision, not part of the proof.

At a wave that is not a fold the selfadjoint family A(alpha) of the paper,

    A(alpha)(x, y) = ([(B - alpha^2 |D|^-1) x + alpha N y]_0,  -(B - alpha^2 |D|^-1) y - alpha N x),

on pairs of an even function x of mean zero and an odd function y, has the kernel (0, w') at
alpha = 0, and the eigenvalue nu(alpha) that continues it satisfies

    nu(alpha) = nu_2 alpha^2 + O(alpha^4),      nu_2 <w', w'> = S + 2 lam S'/lam' = 2 E'/lam'.

The script computes the wave in the conformal variable u with the floating-point solver, builds
the matrices of B and N on cos(ku) and sin(ku), k = 1..n, and prints nu(alpha)/alpha^2 for a
sequence of alpha together with the extrapolation to alpha = 0 and the right side.

    python experiments/second_order.py [--H 0.80 0.864] [--n 1024] [--dH 2e-4]

Output of 2026-11-17 in data/logs/second_order.log (n = 2048): 4.914676 against 4.914678 at H = 0.80,
and -2.238758 against -2.238746 at H = 0.864 with dH = 5e-5.  At H = 0.864 the derivative E' changes
fast (the energy has its maximum at 0.8583), and the step dH = 2e-4 gives -2.238910 for the right side.
"""
import argparse

import numpy as np

from stokes import numerics as num


def wave(H, n, dH):
    """Waves at H - dH, H, H + dH in the variable u: list of (H, lam, c) with c[k] the two-sided
    Fourier coefficients of w, k = 0..n."""
    grid = list(np.linspace(0.05, H - 0.02, 18)) + [H - dH, H, H + dH]
    br = num.continue_branch(grid, np.inf, n)
    return [(h, lam, h * v) for h, lam, v in br[-3:]]


def toeplitz(f, n, sign):
    """Matrix of the multiplication by the even function with coefficients f[0..2n] on the functions
    cos(ku) (sign = +1) or sin(ku) (sign = -1), k = 1..n."""
    j = np.arange(1, n + 1)
    return f[np.abs(j[:, None] - j[None, :])] + sign * f[j[:, None] + j[None, :]]


def family(c, lam, n):
    cs = np.sqrt(lam)
    m = 8 * n
    u = 2 * np.pi * np.arange(m) / m
    k = np.arange(len(c))
    cosm = np.cos(np.outer(u, k[1:]))
    sinm = np.sin(np.outer(u, k[1:]))
    w = c[0] + 2 * cosm @ c[1:]
    wp = -2 * sinm @ (k[1:] * c[1:])
    dw = 2 * cosm @ (k[1:] * c[1:])                      # |D| w
    dwp = -2 * sinm @ (k[1:] ** 2 * c[1:])               # (|D| w)'
    wpp = -2 * cosm @ (k[1:] ** 2 * c[1:])
    chi = 1 + dw + 1j * wp
    chip = dwp + 1j * wpp
    q = lam - 2 * w
    a2 = np.abs(chi) ** 2
    bern = np.abs(q * a2 - lam).max()
    U = -cs / a2
    b = (1 + dw) / a2 + lam * (chip * np.conj(chi)).imag / a2 ** 3
    Uh = np.fft.rfft(U).real[: 2 * n + 1] / m
    bh = np.fft.rfft(b).real[: 2 * n + 1] / m
    K = np.diag(np.arange(1, n + 1).astype(float))
    Ue, Uo = toeplitz(Uh, n, 1), toeplitz(Uh, n, -1)
    Be = Ue @ K @ Ue - toeplitz(bh, n, 1)
    Bo = Uo @ K @ Uo - toeplitz(bh, n, -1)
    j = np.arange(1, n + 1)
    Neo = -2 * Uh[np.abs(j[:, None] - j[None, :])]
    Kinv = np.diag(1.0 / j)
    wps = -np.sqrt(2) * j * c[1: n + 1]                  # w' in the basis sqrt(2) sin(ku)
    res = np.linalg.norm(Bo @ wps) / np.linalg.norm(wps)

    def A(alpha):
        return np.block([[Be - alpha ** 2 * Kinv, alpha * Neo], [alpha * Neo.T, -(Bo - alpha ** 2 * Kinv)]])

    return A, bern, res, b.min()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--H", type=float, nargs="+", default=[0.80, 0.864])
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--dH", type=float, default=2e-4)
    a = ap.parse_args()
    for H in a.H:
        (h0, l0, c0), (h1, l1, c1), (h2, l2, c2) = wave(H, a.n, a.dH)
        k = np.arange(a.n + 1)
        S = [2 * (k * c ** 2).sum() for c in (c0, c1, c2)]
        dS = (S[2] - S[0]) / (h2 - h0)
        dlam = (l2 - l0) / (h2 - h0)
        dE = dlam * S[1] / 2 + l1 * dS
        ww = 2 * (k ** 2 * c1 ** 2).sum()
        exact = (S[1] + 2 * l1 * dS / dlam) / ww
        A, bern, res, bmin = family(c1, l1, a.n)
        print(f"H = {H}: lam = {l1:.12f}, tail of w = {np.abs(c1[-8:]).max():.1e}, Bernoulli residual {bern:.1e}, "
              f"|B w'|/|w'| = {res:.1e}, min b = {bmin:.4f}")
        print(f"  lam' = {dlam:.8f}, E' = {dE:.8f}, 2E'/(lam' <w',w'>) = {exact:.6f}")
        vals = []
        for alpha in (0.02, 0.01, 0.005, 0.0025, 0.00125):
            ev = np.linalg.eigvalsh(A(alpha))
            nu = ev[np.argmin(np.abs(ev))]
            vals.append(nu / alpha ** 2)
            print(f"  alpha = {alpha}: nu/alpha^2 = {nu / alpha ** 2:.6f}")
        # nu/alpha^2 = nu_2 + nu_4 alpha^2 + ...: eliminate the term alpha^2 from the last two values
        print(f"  extrapolated to alpha = 0: {(4 * vals[-1] - vals[-2]) / 3:.6f}")


if __name__ == "__main__":
    main()
