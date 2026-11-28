"""Floating-point numerics for the mapped, desingularized Babenko system.

The conformal variable u of the Stokes wave is written as u = u_h(z), where

    u_h(z) = z + 2 sum_{n>=1} (-1)^n sech(n h) sin(n z)/n,      h > 0,

maps the strip -h < Im z < 0 conformally onto the lower half-plane cut along the
half-line below -i*v_h under the crest (it is 2 am(K(z+pi)/pi) - pi in terms of the Jacobi
amplitude with nome exp(-h)).  For even functions f the operator |D| in u becomes

    (|D| f) o u_h = (1/u_h') D (f o u_h),     D = |D| tanh(h|D|)  (symbol d_k).

Unknowns: an even 2*pi-periodic function v(z) and lam = c^2 (g = k = 1).  The wave
elevation measured from the mean level is w = H*v, with H the crest-to-trough height.
With r = u_h' (Fourier coefficients r_k = (-1)^k sech(k h)) the system is

    F(v, lam; H) = lam*D v - r*v - H*Q(v) = 0,     Q(v) = v Dv + D(v^2)/2,
    ell(v) - 1   = v(0) - v(pi) - 1 = 0.

Even sequences are stored as arrays c[0..N] of two-sided Fourier coefficients,
v(z) = c[0] + 2*sum_{k>=1} c[k] cos(k z).
"""
import numpy as np


def dsym(n, h):
    """Symbol d_k = k tanh(h k), k = 0..n."""
    k = np.arange(n + 1, dtype=float)
    if np.isinf(h):
        return k
    return k * np.tanh(h * k)


def rseq(n, h):
    """r_k = (-1)^k sech(k h), k = 0..n."""
    k = np.arange(n + 1, dtype=float)
    if np.isinf(h):
        return (k == 0).astype(float)
    x = np.minimum(k * h, 700.0)
    return (-1.0) ** np.arange(n + 1) / np.cosh(x)


def conv(a, b):
    """Convolution of two even sequences, returned on indices 0..len(a)+len(b)-2."""
    na, nb = len(a) - 1, len(b) - 1
    A = np.concatenate([a[:0:-1], a])
    B = np.concatenate([b[:0:-1], b])
    return np.convolve(A, B)[na + nb:]


def pad(a, n):
    out = np.zeros(n + 1, dtype=np.result_type(a, float))
    m = min(len(a), n + 1)
    out[:m] = a[:m]
    return out


def Dop(a, h):
    return dsym(len(a) - 1, h) * a


def Q(v, h):
    """Q(v) = v*Dv + D(v*v)/2 on indices 0..2N."""
    return conv(v, Dop(v, h)) + 0.5 * Dop(conv(v, v), h)


def F(v, lam, H, h, nout=None):
    """Residual of the first equation on indices 0..nout (default 2N)."""
    n = len(v) - 1
    if nout is None:
        nout = 2 * n
    out = lam * pad(Dop(v, h), nout) - pad(conv(rseq(nout + n, h), v), nout) - H * pad(Q(v, h), nout)
    return out


def ell(v):
    return 4.0 * v[1::2].sum()


def mult_matrix(f, nrow, ncol):
    """Matrix of g -> f*g (even sequences): rows 0..nrow, columns 0..ncol."""
    fe = pad(f, nrow + ncol + 1)
    k = np.arange(nrow + 1)[:, None]
    j = np.arange(ncol + 1)[None, :]
    M = fe[np.abs(k - j)] + fe[k + j]
    M[:, 0] = fe[: nrow + 1]
    return M


def jacobian(v, lam, H, h):
    """Bordered Jacobian of (F, ell) with respect to (v_0..v_N, lam); size (N+2)x(N+2)."""
    n = len(v) - 1
    d = dsym(n, h)
    Mv = mult_matrix(v, n, n)
    MDv = mult_matrix(Dop(v, h), n, n)
    Mr = mult_matrix(rseq(2 * n + 1, h), n, n)
    A = -Mr - H * (MDv + Mv * d[None, :] + d[:, None] * Mv)
    A[np.arange(n + 1), np.arange(n + 1)] += lam * d
    J = np.zeros((n + 2, n + 2))
    J[: n + 1, : n + 1] = A
    J[: n + 1, n + 1] = Dop(v, h)
    J[n + 1, 1: n + 1: 2] = 4.0
    return J


def newton(v, lam, H, h, tol=1e-14, maxit=40, verbose=False):
    n = len(v) - 1
    for it in range(maxit):
        r = np.concatenate([F(v, lam, H, h, nout=n), [ell(v) - 1.0]])
        J = jacobian(v, lam, H, h)
        d = np.linalg.solve(J, -r)
        v = v + d[: n + 1]
        lam = lam + d[n + 1]
        if verbose:
            print(it, np.abs(r).max(), np.abs(d).max())
        if np.abs(d).max() < tol:
            break
    return v, lam


def u_map(z, h, nterms=None):
    """u_h(z) and u_h'(z) on an array of real points."""
    if np.isinf(h):
        return z, np.ones_like(z)
    if nterms is None:
        nterms = int(40 / h) + 10
    nn = np.arange(1, nterms + 1)
    s = (-1.0) ** nn / np.cosh(nn * h)
    u = z + 2 * (s / nn) @ np.sin(np.outer(nn, z))
    du = 1 + 2 * s @ np.cos(np.outer(nn, z))
    return u, du


def start(h, n):
    """Solution at H = 0: v = cos(u_h(z))/2, lam = 1 (coefficients by FFT)."""
    M = 1 << int(np.ceil(np.log2(max(8 * n, 4096))))
    z = 2 * np.pi * np.arange(M) / M
    u, _ = u_map(z, h)
    c = np.fft.rfft(0.5 * np.cos(u)).real / M
    return c[: n + 1], 1.0


def continue_branch(Hs, h, n, v=None, lam=None, verbose=False):
    """Newton continuation in H with a secant predictor. Returns a list of (H, lam, v)."""
    if v is None:
        v, lam = start(h, n)
    v = pad(v, n)
    out = []
    prev = None
    cur = None
    for H in Hs:
        if prev is not None:
            t = (H - cur[0]) / (cur[0] - prev[0])
            vg, lg = cur[2] + t * (cur[2] - prev[2]), cur[1] + t * (cur[1] - prev[1])
        elif cur is not None:
            vg, lg = cur[2], cur[1]
        else:
            vg, lg = v, lam
        vn, ln = newton(vg, lg, H, h)
        prev, cur = cur, (H, ln, vn)
        out.append((H, ln, vn.copy()))
        if verbose:
            print(f"H={H:.8f} lam={ln:.14f} tail={np.abs(vn[-5:]).max():.2e}")
    return out


def norm_X(c):
    k = np.arange(len(c))
    return abs(c[0]) + 2 * np.sum(np.abs(c[1:]) * np.maximum(k, 1)[1:])


def norm_Y(c):
    return abs(c[0]) + 2 * np.sum(np.abs(c[1:]))
