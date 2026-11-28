"""Floating-point numerics for Bloch perturbations of a Stokes wave (nothing here is rigorous).

A perturbation with k(u + 2 pi) = exp(2 pi i mu) k(u) has the Fourier modes exp(i (n + mu) u),
n in Z.  With alpha = i c sigma and phi = i c varphi the eigenvalue problem of the linearization,

    alpha M k = |D| phi,      alpha (M* phi + 2 c Hil k) = L k,

becomes a pencil with real matrices on the Fourier coefficients,

    sigma M k = |D| varphi,      sigma lam (2 S k - M* varphi) = L k,                      (*)

where for 0 < mu < 1 the multipliers are

    |D|:  a_n = |n| + s_n mu,        S = i Hil:  s_n = 1 for n >= 0 and -1 for n < 0,

and where, with om = w (two-sided real coefficients, even), d om = |D| om and K om = -i om',

    M k = k + d om * k - K om * (S k),      M* f = f + d om * f + S (K om * f),
    L k = lam |D| k - k - d om * k - om * |D| k - |D| (om * k).

An eigenvalue sigma that is not real gives the growth rate c |Im sigma|.

Two-sided sequences on the modes -N..N are stored as arrays of length 2N+1; a vector of the
pencil is (k, varphi), of length 2(2N+1).
"""
import numpy as np
import scipy.linalg as sla


def two_sided(c, n):
    """Two-sided array (modes -n..n) of an even sequence c[0..]."""
    out = np.zeros(2 * n + 1)
    m = min(len(c) - 1, n)
    out[n: n + m + 1] = c[: m + 1]
    out[n - m: n] = c[m:0:-1]
    return out


def symbols(mu, N):
    n = np.arange(-N, N + 1)
    s = np.where(n >= 0, 1.0, -1.0)
    return np.abs(n) + s * mu, s


def toep(f, nr, nc):
    """Matrix (f[i - j]) for rows i = -nr..nr and columns j = -nc..nc; f is two-sided."""
    c = (len(f) - 1) // 2
    if c < nr + nc:
        f = np.concatenate([np.zeros(nr + nc - c), f, np.zeros(nr + nc - c)])
        c = nr + nc
    i = np.arange(-nr, nr + 1)[:, None] - np.arange(-nc, nc + 1)[None, :]
    return f[i + c]


def pencil(om, lam, mu, N):
    """Matrices (A, B) of (*): A x = sigma B x for x = (k, varphi).  om[0..]: even coefficients of w."""
    f = two_sided(np.asarray(om, float), 2 * N)
    j = np.arange(-2 * N, 2 * N + 1)
    a, s = symbols(mu, N)
    T, Td, Tk = toep(f, N, N), toep(np.abs(j) * f, N, N), toep(j * f, N, N)
    n = 2 * N + 1
    L = np.diag(lam * a - 1.0) - Td - T * a[None, :] - a[:, None] * T
    Mm = np.eye(n) + Td - Tk * s[None, :]
    Z = np.zeros((n, n))
    A = np.block([[Z, np.diag(a)], [L, Z]])
    B = np.block([[Mm, Z], [2 * lam * np.diag(s), -lam * Mm.T]])
    return A, B


def spectrum(om, lam, mu, N, vectors=False, bound=4.0):
    """Eigenvalues sigma of (*) with |sigma| < bound (the truncation produces spurious large ones)."""
    A, B = pencil(om, lam, mu, N)
    if vectors:
        sig, Z = sla.eig(A, B)
        ok = np.isfinite(sig) & (np.abs(sig) < bound)
        return sig[ok], Z[:, ok]
    sig = sla.eigvals(A, B)
    return sig[np.isfinite(sig) & (np.abs(sig) < bound)]


def most_unstable(om, lam, mu, N):
    """The eigenvalue with the most negative imaginary part, and its eigenvector."""
    sig, Z = spectrum(om, lam, mu, N, vectors=True)
    j = np.argmin(sig.imag)
    return sig[j], Z[:, j]


def weights(N):
    w = np.maximum(np.abs(np.arange(-N, N + 1)), 1).astype(float)
    return np.concatenate([w, w])


def real_subspace(z, K=2):
    """Real basis (Re z, Im z) of the invariant subspace of a complex eigenvector, normalized so
    that K pinned coordinates form the identity.  Returns (V, pinned indices)."""
    N = (len(z) // 2 - 1) // 2
    Z = np.column_stack([z.real, z.imag])
    w = weights(N)
    # pinned coordinates: greedy choice of large, well conditioned rows in the weighted norm
    S = Z * w[:, None]
    p0 = int(np.argmax(np.abs(S).sum(axis=1)))
    det = np.abs(S[p0, 0] * S[:, 1] - S[p0, 1] * S[:, 0])
    p1 = int(np.argmax(det))
    P = sorted([p0, p1])
    V = Z @ np.linalg.inv(Z[P, :])
    return V, P
