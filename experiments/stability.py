"""Numerical look at the linear stability problem (not part of the proofs).

See the section Instability of the paper.  The eigenvalue problem for perturbations exp(sigma t) of
a Stokes wave (w, c) is, in the conformal variable (Dyachenko and Pelinovsky 2025, eq. (17)),

    |D| xi = sigma M a,        L a = sigma (M^T xi + 2 c Hil a),

with M a = (1 + |D|w) a - w' Hil a, Hil the Hilbert transform with d/du Hil = |D|, and L the
linearization of Babenko's equation.  In the strip variable z (u = u_h(z), r = u_h') a function a
becomes alpha = a o u_h, and

    r (|D| a) o u_h = Kt alpha,   Kt = D on even functions, Do on odd functions,
    (Hil a) o u_h   = Ht alpha,   symbols -i sgn(k) tanh(hk) on even and -i sgn(k) coth(hk) on odd
                                  functions, minus the mean with weight r.

The waves are computed here by continuation with a mild strip map (h = 0.4), for which the weight r
is harmless; this resolves the waves up to the second minimum of the speed.  Three commands:

    python experiments/stability.py eig      real eigenvalues, perturbations of period 2 pi and
                                             antiperiodic ones (eig FILE: all heights, written to
                                             FILE as JSON)
    python experiments/stability.py count    negative eigenvalues of the selfadjoint family A(sigma)
                                             relative to the flat state, and the indices of L
    python experiments/stability.py ident    the identities of the section Instability in the variable u
"""
import json
import sys
import numpy as np
import scipy.linalg as sla

from stokes.numerics import continue_branch, u_map

H_GRID = list(np.linspace(0.02, 0.84, 42)) + list(np.linspace(0.845, 0.8855, 82))


def two_sided(c, n):
    """Even sequence c[0..m] -> coefficients on -n..n."""
    out = np.zeros(2 * n + 1)
    m = min(len(c) - 1, n)
    out[n: n + m + 1] = c[: m + 1]
    out[n - m: n] = c[m:0:-1]
    return out


def operators(v, lam, H, h, n, anti=False):
    """Matrices on the Fourier modes k = -n..n of the strip variable (anti: k = -n+1/2..n-1/2)."""
    c = np.sqrt(lam)
    kk = np.arange(-2 * n, 2 * n + 1).astype(float)
    om = H * two_sided(v, 2 * n)
    r = (-1.0) ** np.abs(kk) / np.cosh(np.minimum(np.abs(kk) * h, 700.0))
    dom = np.abs(kk) * np.tanh(h * np.abs(kk)) * om
    domp = 1j * kk * om
    if anti:
        k = np.arange(-n, n) + 0.5
        idx = np.arange(-n, n)
    else:
        k = np.arange(-n, n + 1).astype(float)
        idx = np.arange(-n, n + 1)
    size = len(k)

    def C(f):
        return f[(idx[:, None] - idx[None, :]) + 2 * n]

    F = np.eye(size)[::-1]
    Pe, Po = (np.eye(size) + F) / 2, (np.eye(size) - F) / 2
    ak = np.abs(k)
    with np.errstate(divide="ignore", invalid="ignore"):
        dt = ak * np.tanh(h * ak)
        dc = np.where(ak == 0, 0.0, ak / np.tanh(h * ak))
        tt = -1j * np.sign(k) * np.tanh(h * ak)
        tc = np.where(ak == 0, 0.0, -1j * np.sign(k) / np.tanh(h * ak))
    Kt = np.diag(dt) @ Pe + np.diag(dc) @ Po
    Ht = np.diag(tt) @ Pe + np.diag(tc) @ Po
    Cr = C(r)
    if not anti:
        # remove the mean with weight r: the function 1 is the mode k = 0
        row = Cr[n, :] @ Ht
        Ht = Ht.copy()
        Ht[n, :] -= row
    Com = C(om)
    L = lam * Kt - Cr - C(dom) - Com @ Kt - Kt @ Com
    M = C(r + dom) - C(domp) @ Ht
    return dict(L=L, M=M, Kt=Kt, Ht=Ht, Cr=Cr, c=c, k=k, n=n, anti=anti)


def eigen(ops):
    """All eigenvalues sigma of the truncated problem."""
    L, M, Kt, Ht, Cr, c = (ops[x] for x in ("L", "M", "Kt", "Ht", "Cr", "c"))
    s = L.shape[0]
    Z = np.zeros((s, s))
    A = np.block([[Z, Kt], [L, Z]])
    B = np.block([[M, Z], [2 * c * Cr @ Ht, M.conj().T]])
    sig = sla.eigvals(A, B)
    return sig[np.isfinite(sig)]


def real_basis(n, anti):
    """Orthonormal even and odd real functions in the Fourier basis."""
    if anti:
        Te = np.zeros((2 * n, n), complex)
        To = np.zeros((2 * n, n), complex)
        for j in range(n):
            Te[n + j, j] = Te[n - 1 - j, j] = 1 / np.sqrt(2)
            To[n + j, j] = -1j / np.sqrt(2)
            To[n - 1 - j, j] = 1j / np.sqrt(2)
        return Te, To
    Te = np.zeros((2 * n + 1, n + 1), complex)
    To = np.zeros((2 * n + 1, n), complex)
    Te[n, 0] = 1
    for k in range(1, n + 1):
        Te[n + k, k] = Te[n - k, k] = 1 / np.sqrt(2)
        To[n + k, k - 1] = -1j / np.sqrt(2)
        To[n - k, k - 1] = 1j / np.sqrt(2)
    return Te, To


def family(ops):
    """The selfadjoint family A(sigma) of the section Instability of the paper, written with
    a = M^{-1} eta:
    A(sigma) = [[L_e - s^2 Q_e, s X], [s X^T, -(L_o - s^2 Q_o)]] with Q = M^T |D|^{-1} M and
    X = -2c Hil between odd and even functions, on the complement of m0 = M^T 1 in the periodic
    case.  Returns the function sigma -> matrix and the matrices of L on even (constrained in the
    periodic case) and odd functions with the mass matrices of the weight r."""
    L, M, Kt, Ht, Cr, c, n, anti = (ops[x] for x in ("L", "M", "Kt", "Ht", "Cr", "c", "n", "anti"))
    Te, To = real_basis(n, anti)
    Q = M.conj().T @ np.linalg.pinv(Kt) @ M
    X = -2 * c * Cr @ Ht
    Le, Lo = (Te.conj().T @ L @ Te).real, (To.conj().T @ L @ To).real
    Qe, Qo = (Te.conj().T @ Q @ Te).real, (To.conj().T @ Q @ To).real
    Xeo = (Te.conj().T @ X @ To).real
    Re, Ro = (Te.conj().T @ Cr @ Te).real, (To.conj().T @ Cr @ To).real
    if anti:
        V = np.eye(n)
    else:
        m0 = (Te.conj().T @ (M.conj().T[:, n])).real
        q, _ = np.linalg.qr(np.column_stack([m0, np.eye(n + 1)[:, 1:]]))
        V = q[:, 1:]

    def A(sig):
        Ge = V.T @ (Le - sig ** 2 * Qe) @ V
        Xs = sig * V.T @ Xeo
        return np.block([[Ge, Xs], [Xs.T, -(Lo - sig ** 2 * Qo)]])

    return A, (V.T @ Le @ V, V.T @ Re @ V), (Lo, Ro)


def cmd_eig(h=0.4, n=160, out_json=None):
    """With a file name as third argument: all heights of the grid, and the results are written to
    this file as JSON (used by paper/figures/make_figures.py)."""
    if len(sys.argv) > 2:
        out_json = sys.argv[2]
    grid = H_GRID
    if out_json:
        # equally spaced up to 0.80, then equally spaced in the logarithm of the distance to the
        # height 0.88632801 of the highest wave
        grid = list(np.linspace(0.02, 0.80, 40)) + list(0.88632801 - np.geomspace(0.085, 8.3e-4, 120))
    br = continue_branch(grid, h, n)
    res = []
    for (H, lam, v) in (br if out_json else br[10:42:8] + br[42::3]):
        if out_json and H < 0.68:
            continue
        out = []
        for anti in (False, True):
            sig = eigen(operators(v, lam, H, h, n, anti))
            out.append(np.sort(sig.real[(np.abs(sig.imag) < 1e-6) & (sig.real > 1e-4)]))
        res.append(dict(H=float(H), lam=float(lam), periodic=[float(x) for x in out[0]],
                        antiperiodic=[float(x) for x in out[1]]))
        print(f"H = {H:.6f}  steepness {H / (2 * np.pi):.6f}  lam = {lam:.10f}  real sigma > 0, same period: "
              + (" ".join(f"{x:.6f}" for x in out[0]) or "-") + "  antiperiodic: "
              + (" ".join(f"{x:.6f}" for x in out[1]) or "-"), flush=True)
    if out_json:
        with open(out_json, "w") as f:
            json.dump(dict(h=h, n=n, heights=res), f, indent=0)


def cmd_count(h=0.4, n=160):
    br = continue_branch(H_GRID, h, n)
    sigs = [1e-3, 1e-2, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2, 3, 5, 10, 30, 100]
    print("columns: n^-(A(sigma)) minus the number of odd modes, for sigma =", sigs)
    for idx in [10, 30, 41, 44, 47, 50, 54, 60, 70, 80, 90, 100, 110, 118, 123]:
        H, lam, v = br[idx]
        for anti in (False, True):
            A, (Le, Re), (Lo, Ro) = family(operators(v, lam, H, h, n, anti))
            ee = sla.eigh(Le, Re, eigvals_only=True) if anti else np.linalg.eigvalsh(Le)
            eo = sla.eigh(Lo, Ro, eigvals_only=True) if anti else np.linalg.eigvalsh(Lo)
            counts = [int((np.linalg.eigvalsh(A(s)) < 0).sum()) - n for s in sigs]
            print(f"H = {H:.5f} {'antiperiodic' if anti else 'same period '} n^-(L) even"
                  f"{'' if anti else ' on m0-perp'}: {int((ee < -1e-9).sum())}, odd: {int((eo < -1e-9).sum())} | "
                  f"{counts}", flush=True)


def cmd_ident(H=0.6, h=1.2, n=120, N=512):
    br = continue_branch(list(np.linspace(0.05, H, 12)), h, n)
    H, lam, v = br[-1]
    c = np.sqrt(lam)
    u = 2 * np.pi * np.arange(N) / N
    z = u.copy()
    for _ in range(60):
        uu, du = u_map(z, h)
        z = z - (uu - u) / du
    w = H * (v[0] + 2 * np.cos(np.outer(z, np.arange(1, len(v)))) @ v[1:])
    k = np.fft.fftfreq(N, 1.0 / N)
    F = np.fft.fft(np.eye(N), axis=0)

    def op(sym):
        return np.real(np.fft.ifft(sym[:, None] * F, axis=0))

    Dm, Hm, dm = op(np.abs(k)), op(-1j * np.sign(k)), op(1j * k)
    Dw, wp = Dm @ w, dm @ w
    X = 1 + Dw
    J = X ** 2 + wp ** 2
    print(f"H = {H}, lam = {lam:.12f}, {N} points")
    print("Babenko residual            ", np.abs(lam * Dw - w - w * Dw - 0.5 * Dm @ (w * w)).max())
    print("Bernoulli (lam - 2w) J - lam", np.abs((lam - 2 * w) * J - lam).max())
    dg = np.diag
    L = lam * Dm - dg(1 + Dw) - dg(w) @ Dm - Dm @ dg(w)
    M = dg(X) - dg(wp) @ Hm
    b1 = (1 + (lam / J) * (dm @ (wp / J))) / X
    b2 = X / J + lam * ((dm @ wp) * X - (dm @ X) * wp) / J ** 3
    vv = -c / J
    B = dg(vv) @ Dm @ dg(vv) - dg(b1)
    # the grid matrices of products of multipliers and multiplications are exact only on the modes
    # below N/6 or so; compare there
    Fm, Fi = F / N, np.fft.ifft(np.eye(N), axis=0) * N
    low = np.abs(k) <= N // 6

    def lowpart(R):
        return np.abs((Fm @ R @ Fi)[np.ix_(low, low)]).max()

    print("two formulas for b          ", np.abs(b1 - b2).max(), " min b", b1.min(), " max b", b1.max())
    print("(I1) L - M^T (v|D|v - b) M  ", lowpart(M.T @ B @ M - L))
    print("(I2) M^T (Hil v + v Hil) M + 2c Hil", lowpart(M.T @ (Hm @ dg(vv) + dg(vv) @ Hm) @ M + 2 * c * Hm))
    print("M w' - w'                   ", np.abs(M @ wp - wp).max())
    print("M^T 1 - (1 + 2|D|w)         ", np.abs(M.T @ np.ones(N) - (1 + 2 * Dw)).max())
    print("L 1 + m0                    ", np.abs(L @ np.ones(N) + 1 + 2 * Dw).max())
    print("L w'                        ", np.abs(L @ wp).max())
    Mi = dg(X / J) + dg(wp) @ Hm @ dg(1 / J)
    print("M^{-1} = X/J + w' Hil (1/J) ", lowpart(Mi @ M - np.eye(N)))


if __name__ == "__main__":
    {"eig": cmd_eig, "count": cmd_count, "ident": cmd_ident}[sys.argv[1]]()
