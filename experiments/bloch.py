"""Numerical look at the stability problem for Bloch perturbations (not part of the proofs).

Perturbations k(u) exp(alpha t) of a Stokes wave with k(u + 2 pi) = exp(2 pi i mu) k(u).  In the
conformal variable u the eigenvalue problem is (Dyachenko and Pelinovsky 2025, eq. (17))

    alpha M k = |D| phi,        alpha (M* phi + 2 c Hil k) = L k,

with M k = (1 + |D|w) k - w' Hil k and L the linearization of Babenko's equation.  On Bloch
functions the Fourier modes are exp(i kappa u) with kappa in mu + Z, |D| has the symbol |kappa| and
Hil the symbol -i sgn(kappa).  The waves are computed in the variable u itself (the strip map with a
large h), which is enough up to the first period doubling point.

    python experiments/bloch.py scan [n]         largest growth rate over mu on a grid of heights
    python experiments/bloch.py spec H mu [n]    the unstable eigenvalues at one height and mu
"""
import sys
import numpy as np
import scipy.linalg as sla

from stokes.numerics import continue_branch

HBIG = 60.0


def two_sided(c, n):
    out = np.zeros(2 * n + 1)
    m = min(len(c) - 1, n)
    out[n: n + m + 1] = c[: m + 1]
    out[n - m: n] = c[m:0:-1]
    return out


def matrices(v, lam, H, mu, n):
    c = np.sqrt(lam)
    kk = np.arange(-2 * n, 2 * n + 1).astype(float)
    om = H * two_sided(v, 2 * n)
    dom = np.abs(kk) * om
    domp = 1j * kk * om
    idx = np.arange(-n, n + 1)
    kap = idx + mu

    def C(f):
        return f[(idx[:, None] - idx[None, :]) + 2 * n]

    one = np.zeros(4 * n + 1)
    one[2 * n] = 1.0
    absk = np.abs(kap)
    hil = -1j * np.sign(kap)
    Dm = np.diag(absk)
    Hm = np.diag(hil)
    Cw = C(om)
    L = lam * Dm - np.eye(2 * n + 1) - C(dom) - Cw @ Dm - Dm @ Cw
    M = C(one + dom) - C(domp) @ Hm
    Z = np.zeros_like(L)
    A = np.block([[Z, Dm], [L, Z]])
    B = np.block([[M, Z], [2 * c * Hm, M.conj().T]])
    return A, B


def spectrum(v, lam, H, mu, n):
    A, B = matrices(v, lam, H, mu, n)
    al = sla.eigvals(A, B)
    # the truncation produces spurious eigenvalues of large modulus
    return al[np.isfinite(al) & (np.abs(al) < 4.0)]


def waves(Hs, n):
    return continue_branch(list(Hs), HBIG, n)


def cmd_scan():
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    Hs = np.concatenate([np.arange(0.02, 0.60, 0.04), np.arange(0.60, 0.821, 0.02)])
    mus = np.concatenate([np.arange(0.04, 0.5, 0.04), [0.5]])
    for H, lam, v in waves(Hs, n):
        best = (0.0, None, None)
        for mu in mus:
            al = spectrum(v, lam, H, mu, min(n, 64))
            j = np.argmax(al.real)
            if al[j].real > best[0]:
                best = (al[j].real, mu, al[j])
        print(f"H={H:.3f} s={H / (2 * np.pi):.5f} tail={np.abs(v[-4:]).max():.1e}  max growth "
              f"{best[0]:.3e} at mu={best[1]}  alpha={best[2]}", flush=True)


def cmd_spec():
    H, mu = float(sys.argv[2]), float(sys.argv[3])
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 128
    Hs = np.linspace(0.02, H, max(3, int(H / 0.02)))
    H, lam, v = waves(Hs, n)[-1]
    al = spectrum(v, lam, H, mu, n)
    al = al[al.real > 1e-7]
    for a in sorted(al, key=lambda x: -x.real)[:12]:
        print(f"  {a.real:.6e} {a.imag:+.6e} i")


if __name__ == "__main__":
    {"scan": cmd_scan, "spec": cmd_spec}[sys.argv[1]]()
