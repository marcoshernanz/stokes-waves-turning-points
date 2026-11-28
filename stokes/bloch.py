"""Invariant subspaces of the linearized problem for Bloch perturbations, with rigorous bounds.

Notation of bloch_num.py: a perturbation has the Fourier modes exp(i (n + mu) u), and with
alpha = i c sigma, phi = i c varphi the eigenvalue problem is the real pencil

    Acal x = sigma Bcal x,     x = (k, varphi),
    Acal (k, varphi) = (|D| varphi, L k),     Bcal (k, varphi) = (M k, lam (2 S k - M* varphi)).

On a disc H(t) = Hc + delta t, mu(t) = mu0 + mu1 t, |t| <= 1, the unknown is a pair (V, Lam): K
columns V_j = (k_j, varphi_j) and a K x K matrix Lam with

    F(V, Lam)_j = sum_i Bcal V_i Lam_ij - Acal V_j = 0,       V_j[pi_i] = delta_ij,

where pi_1..pi_K are K fixed ("pinned") coordinates.  The eigenvalues of Lam are eigenvalues of the
pencil.  The symbols a_n = |n| + s_n mu(t) and s_n are polynomials in t, so F is a polynomial in t
and in the wave (v, lam), and it is quadratic in (V, Lam).

`taylor_subspace` computes a polynomial approximation (Vbar(t), Lambar(t)) numerically, and
`verify_subspace` proves, by the Newton-Kantorovich argument of the paper with the preconditioner

    P (F1, F2) = (-Lambda^{-1} (abar F2), -Lambda^{-1} F1),      Lambda: max(1, |n|),

that for every |t| <= 1 there is a solution within a computed distance r of (Vbar(t), Lambar(t)),
for the true wave, which is known up to the errors e_v, e_lam.  Norms: ||f||_Y = sum |f_n|,
||f||_X = sum max(1,|n|) |f_n|, the norm of V_j is ||k_j||_X + ||varphi_j||_X, and the entry Lam_ij
has the weight theta_i = max(1, |n(pi_i)|).  The unknown Lam_ij is stored in the pinned slot pi_i of
the column j, so that the space of unknowns is (X x X)^K with its weighted l^1 norm.
"""
import math
import time
import numpy as np
import scipy.linalg as sla
from flint import arb, arb_poly, ctx

from .ft import FT
from . import mr
from .mr import U, ETA
from . import bloch_num as bn


def _up(x):
    return arb(arb(x).upper())


def _max(*xs):
    """An exact ball that is an upper bound of all the balls xs."""
    return arb(mr.fmax(*(float(arb(x).upper()) for x in xs))) * (1 + arb(2) ** -40)


def _sgn(n):
    return 1 if n >= 0 else -1


# ----------------------------------------------------------------------------
# The operators on Fourier-Taylor polynomials (ball arithmetic)
# ----------------------------------------------------------------------------

class Ops:
    """The operators of the pencil for the wave om = H(t) v(t), lam(t), and mu(t) = mu0 + mu1 t.
    With deg given, all products are truncated to the powers t^0..t^deg (numerics only)."""

    def __init__(self, v, lam, Hc, delta, mu0, mu1, deg=None):
        self.deg = deg
        self.om = self.mul(FT.affine(Hc, delta), v)
        self.dom = self.om.absD()
        self.kom = self.om.kmul()
        self.lamF = FT(0, [arb_poly([arb(c)]) for c in lam])
        self.muF = FT.affine(mu0, mu1)

    def mul(self, a, b):
        return a * b if self.deg is None else a.mul_trunc(b, self.deg)

    @staticmethod
    def S(f):
        return f._weighted(_sgn)

    def absD(self, f):
        return f.absD() + self.mul(self.muF, self.S(f))

    def M(self, k):
        return k + self.mul(self.dom, k) - self.mul(self.kom, self.S(k))

    def Mstar(self, f):
        return f + self.mul(self.dom, f) + self.S(self.mul(self.kom, f))

    def L(self, k):
        Dk = self.absD(k)
        return self.mul(self.lamF, Dk) - k - self.mul(self.dom, k) - self.mul(self.om, Dk) \
            - self.absD(self.mul(self.om, k))

    def Acal(self, k, phi):
        return self.absD(phi), self.L(k)

    def Bcal(self, k, phi):
        return self.M(k), self.mul(self.lamF, self.S(k).scale(2) - self.Mstar(phi))

    def F(self, Vk, Vp, Lam):
        """The K columns (F1_j, F2_j) of F for FT columns Vk[j], Vp[j] and FT scalars Lam[i][j]."""
        K = len(Vk)
        BV = [self.Bcal(Vk[i], Vp[i]) for i in range(K)]
        out = []
        for j in range(K):
            A1, A2 = self.Acal(Vk[j], Vp[j])
            F1, F2 = -A1, -A2
            for i in range(K):
                F1 = F1 + self.mul(BV[i][0], Lam[i][j])
                F2 = F2 + self.mul(BV[i][1], Lam[i][j])
            out.append((F1, F2))
        return out


def scalar_FT(coeffs):
    return FT(0, [arb_poly([arb(c)]) for c in coeffs])


def rows_two_sided(f, N):
    """Coefficient rows (modes -N..N) of an FT with f.n <= N, one row per power of t."""
    out = []
    for r in f.rows():
        pad = [arb(0)] * (N - f.n)
        out.append(pad + r + pad)
    return out


# ----------------------------------------------------------------------------
# Numerical construction of the subspace
# ----------------------------------------------------------------------------

def _slot(P, N):
    """Position in the vector (k_{-N..N}, varphi_{-N..N}) of a pinned coordinate (comp, n)."""
    comp, n = P
    return (0 if comp == "k" else 2 * N + 1) + n + N


def jacobian0(om0, lam0, mu0, N, V0, Lam0, pinned):
    """Float matrix of DF at the center in the coordinates of the unknown (pinned slots hold Lam)."""
    A, B = bn.pencil(om0, lam0, mu0, N)
    K = V0.shape[1]
    n = A.shape[0]
    slots = [_slot(P, N) for P in pinned]
    Ao, Bo = A.copy(), B.copy()
    Ao[:, slots] = 0.0
    Bo[:, slots] = 0.0
    J = np.kron(Lam0.T, Bo) - np.kron(np.eye(K), Ao)
    BV = B @ V0
    for j in range(K):
        for i, s in enumerate(slots):
            J[j * n: (j + 1) * n, j * n + s] = BV[:, i]
    return J


def taylor_subspace(vrows, lam, Hc, delta, mu0, mu1, N, pe, V0, Lam0, pinned, extra=3, log=None):
    """Taylor polynomial of degree pe in t of the invariant subspace through (V0, Lam0) at t = 0.

    vrows[l][k], lam[l]: balls, the wave on the disc;  V0: float array (2(2N+1), K) with the pinned
    rows equal to the identity;  Lam0: float (K, K).  Returns (Vk, Vp, Lam): Vk[j][m] and Vp[j][m]
    are lists of 2N+1 balls with zero radius, Lam[i][j][m] balls with zero radius.

    Sweeps x <- x - J0^{-1} F(x), coefficientwise in t, with F evaluated in ball arithmetic.
    """
    K = V0.shape[1]
    n1 = 2 * N + 1
    n = 2 * n1
    slots = [_slot(P, N) for P in pinned]
    v = FT.from_even(vrows)
    ops = Ops(v, lam, Hc, delta, mu0, mu1, deg=pe)
    om0 = np.array([float(x) for x in ops.om.even_rows()[0]])
    J = jacobian0(om0, float(arb(lam[0]).mid()), float(mu0), N, V0, Lam0, pinned)
    lu = sla.lu_factor(J)
    zero = arb(0)
    Vk = [[[arb(float(V0[i, j])) for i in range(n1)]] + [[zero] * n1 for _ in range(pe)] for j in range(K)]
    Vp = [[[arb(float(V0[n1 + i, j])) for i in range(n1)]] + [[zero] * n1 for _ in range(pe)] for j in range(K)]
    Lam = [[[arb(float(Lam0[i, j]))] + [zero] * pe for j in range(K)] for i in range(K)]
    for j in range(K):                       # pinned coordinates are exact
        for i, P in enumerate(pinned):
            tgt = Vk[j] if P[0] == "k" else Vp[j]
            tgt[0][P[1] + N] = arb(1 if i == j else 0)
    res = None
    for sweep in range(pe + extra):
        Fk = [FT.from_rows(Vk[j]) for j in range(K)]
        Fp = [FT.from_rows(Vp[j]) for j in range(K)]
        FL = [[scalar_FT(Lam[i][j]) for j in range(K)] for i in range(K)]
        Fs = ops.F(Fk, Fp, FL)
        res = 0.0
        rhs = np.zeros((pe + 1, K * n))
        for j in range(K):
            for comp in range(2):
                f = Fs[j][comp].trunc_k(N)
                rows = rows_two_sided(f, N)
                for m in range(min(pe, f.d) + 1):
                    rhs[m, j * n + comp * n1: j * n + (comp + 1) * n1] = [float(x.mid()) for x in rows[m]]
        for m in range(pe + 1):
            res = max(res, np.abs(rhs[m]).max())
            dx = -sla.lu_solve(lu, rhs[m])
            for j in range(K):
                d = dx[j * n: (j + 1) * n]
                for i, s in enumerate(slots):
                    Lam[i][j][m] = (Lam[i][j][m] + float(d[s])).mid()
                    d[s] = 0.0
                Vk[j][m] = [(Vk[j][m][q] + float(d[q])).mid() for q in range(n1)]
                Vp[j][m] = [(Vp[j][m][q] + float(d[n1 + q])).mid() for q in range(n1)]
        if log:
            log(f"    sweep {sweep}: max residual coefficient {res:.2e}")
    return Vk, Vp, Lam


# ----------------------------------------------------------------------------
# Midpoint-radius arrays
# ----------------------------------------------------------------------------

class MR:
    """Entrywise enclosure |A - m| <= r of a real array (see mr.py for the rounding model)."""
    __slots__ = ("m", "r")

    def __init__(self, m, r=None):
        self.m = np.asarray(m, dtype=float)
        self.r = np.zeros_like(self.m) if r is None else np.asarray(r, dtype=float)

    @staticmethod
    def from_arb(xs):
        return MR(*mr.from_arb(xs))

    def __add__(self, o):
        m = self.m + o.m
        return MR(m, (self.r + o.r + U * np.abs(m)) * (1 + 8 * U) + ETA)

    def __sub__(self, o):
        m = self.m - o.m
        return MR(m, (self.r + o.r + U * np.abs(m)) * (1 + 8 * U) + ETA)

    def __neg__(self):
        return MR(-self.m, self.r)

    def __mul__(self, o):
        """Entrywise product (with broadcasting)."""
        m = self.m * o.m
        r = np.abs(self.m) * o.r + self.r * (np.abs(o.m) + o.r)
        return MR(m, (r + U * np.abs(m)) * (1 + 8 * U) + ETA)

    def __matmul__(self, o):
        ar = self.r if self.r.any() else None
        br = o.r if o.r.any() else None
        return MR(*mr.matmul(self.m, ar, o.m, br))

    def __getitem__(self, idx):
        return MR(self.m[idx], self.r[idx])

    def sup(self):
        return np.abs(self.m) + self.r


def mr_toep(f, nr, nc):
    """Toeplitz matrix (f[i - j]), rows -nr..nr, columns -nc..nc, of a two-sided MR vector."""
    return MR(bn.toep(f.m, nr, nc), bn.toep(f.r, nr, nc))


def _two_sided_mr(rows, n, C):
    """MR vectors (modes -C..C) of the rows (modes -n..n) of an FT, one per power of t."""
    out = []
    for r in rows:
        m, rad = mr.from_arb(r)
        mm, rr = np.zeros(2 * C + 1), np.zeros(2 * C + 1)
        if n <= C:
            mm[C - n: C + n + 1] = m
            rr[C - n: C + n + 1] = rad
        else:
            assert all(x == 0 for x in r[: n - C]) and all(x == 0 for x in r[n + C + 1:])
            mm[:], rr[:] = m[n - C: n + C + 1], rad[n - C: n + C + 1]
        out.append(MR(mm, rr))
    return out


def _colnorm(A, wrow, wcol):
    """Upper bounds for the weighted l^1 norms of the columns of an MR matrix."""
    return mr.col_norms(A.m, A.r, wrow, wcol)


# ----------------------------------------------------------------------------
# The rigorous bounds
# ----------------------------------------------------------------------------

def verify_subspace(vrows, lam, garr, Hc, delta, e_v, e_lam, mu0, mu1, Vk, Vp, Lam, pinned, N,
                    pR=2, mcut=4, prec=128, eps_target=0.2, log=print, debug=False):
    """Newton-Kantorovich bounds for the invariant subspace on one disc.

    vrows[l][k] (even, k = 0..M), lam[l]: balls, the polynomial wave data vbar, lambar on the disc;
    garr[i][k]: doubles, an approximate reciprocal abar of lambar - 2 H vbar (even);
    e_v >= ||v - vbar||_X and e_lam >= |lam - lambar| for the true wave, for all |t| <= 1;
    Vk[j][m][q], Vp[j][m][q], Lam[i][j][m]: the approximate subspace (modes -NV..NV);
    pinned: list of K pairs (comp, n);  N >= max(M, NV): size of the finite block (None: the
    smallest size for which the constant eps of the tail estimate is about eps_target).

    Returns a dict with ok and, if ok, the radius r: for every |t| <= 1 the true problem has a solution
    (V, Lam) with sum_j ||V_j - Vbar_j|| + sum_ij theta_i |Lam_ij - Lambar_ij| <= r.
    """
    out = dict(ok=False)
    ctx.prec = prec
    t00 = time.time()
    Hc, delta = arb(Hc), arb(delta)
    K = len(Vk)
    v = FT.from_even(vrows)
    M = v.n
    g = FT.from_even([[arb(float(x)) for x in r] for r in garr])
    Dg = g.n
    NV = (len(Vk[0][0]) - 1) // 2
    ops = Ops(v, lam, Hc, delta, mu0, mu1)
    om, dom, kom, lamF = ops.om, ops.dom, ops.kom, ops.lamF
    Fk = [FT.from_rows(Vk[j]) for j in range(K)]
    Fp = [FT.from_rows(Vp[j]) for j in range(K)]
    FL = [[scalar_FT(Lam[i][j]) for j in range(K)] for i in range(K)]
    theta = [max(1, abs(P[1])) for P in pinned]
    theta_min = min(theta)

    # --- scalar quantities ------------------------------------------------------
    Hmax = _up(abs(Hc) + abs(delta))
    mu_sup = _up(abs(arb(mu0)) + abs(arb(mu1)))
    c_mu = 1 + mu_sup
    lam_sup = _up(sum((abs(arb(c)) for c in lam), arb(0)))
    ng = g.norm_Y()
    gl = g * lamF
    ngl = gl.norm_Y()
    qbar = lamF - om.scale(2)
    eps_a = (g * qbar - FT.const(1)).norm_Y()
    chi = FT.const(1) + dom + kom
    nchi = chi.norm_Y()                      # also the norm of 1 + dom - kom (its reflection)
    npsi = (g * chi).norm_Y()
    nM = _up(1 + dom.norm_Y() + kom.norm_Y())
    lam_rows = [sum((sum((abs(c) for c in Lam[i][j]), arb(0)) for j in range(K)), arb(0)) for i in range(K)]
    nLam = _max(*lam_rows)
    nVj = [_up(Fk[j].norm_X() + Fp[j].norm_X()) for j in range(K)]
    nV = _up(sum(nVj, arb(0)))
    maxV = _max(*nVj)
    e_v, e_lam = arb(e_v), arb(e_lam)
    e_om = Hmax * e_v
    epsBk = 2 * ngl + nchi
    epsBp = lam_sup * npsi
    if N is None:
        Cest = float((mu_sup + npsi + nLam * _max(epsBk, epsBp)).upper())
        N = max(M, NV, int(math.ceil(Cest / max(eps_target - float(eps_a.upper()), 0.02))))
    assert N >= M and N >= NV and all(abs(P[1]) <= N for P in pinned)
    out["N"] = N
    N1 = N + 1
    eps_A = _up(eps_a * (1 + mu_sup / N1) + (mu_sup + npsi) / N1)
    eps_B = _up(_max(epsBk, epsBp) / N1)
    eps = _up(eps_A + nLam * eps_B)
    # perturbation of the operators by the error of the wave
    p_A = _up(ng * c_mu * (e_lam + 4 * e_om))
    pBk = 2 * ng * e_lam + 2 * e_om
    pBp = ng * (e_lam * nM + 2 * (lam_sup + e_lam) * e_om)
    p_B = _max(pBk, pBp)
    etaV = p_A + p_B * nLam
    etaL = p_B * maxV / theta_min
    eta = _max(etaV, etaL)
    lam_t = lam_sup + e_lam
    bBk = 2 * lam_t * ng + nM + 2 * e_om
    bBp = ng * lam_t * (nM + 2 * e_om)
    gamma = _up(_max(bBk, bBp) / theta_min)
    out.update(eps_a=eps_a, eps=eps, eta=eta, gamma=gamma, ng=ng, npsi=npsi, nLam=nLam, nV=nV)

    # --- residual ------------------------------------------------------------------
    Fs = ops.F(Fk, Fp, FL)
    beta_c = arb(0)
    for F1, F2 in Fs:
        beta_c += (g * F2).norm_Y() + F1.norm_Y()
    beta = _up(beta_c + (p_A + nLam * p_B) * nV)
    out.update(beta_c=_up(beta_c), beta=beta)
    log(f"  [{time.time() - t00:.0f}s] beta_c={float(beta_c):.3e} beta={float(beta):.3e} eps_a={float(eps_a):.2e} "
        f"|a|={float(ng):.2f} |psi|={float(npsi):.2f} |Lam|={float(nLam):.3f} |V|={float(nV):.2f} "
        f"eps={float(eps):.4f} eta={float(eta):.2e} gamma={float(gamma):.1f}")
    if not (eps_a < 1):
        return out

    # --- finite block ---------------------------------------------------------------
    R1 = N + M                    # modes of L e_m, M e_m, M* e_m for |m| <= N
    R = R1 + Dg                   # modes after the multiplication by abar
    C = R + R1 + 2
    dw = om.d                     # degree of om in t
    om_v = _two_sided_mr(om.rows(), M, C)
    dom_v = _two_sided_mr(dom.rows(), M, C)
    kom_v = _two_sided_mr(kom.rows(), M, C)
    g_v = _two_sided_mr(g.rows(), Dg, C)
    gl_v = _two_sided_mr(gl.rows(), Dg, C)
    lam_s = [MR.from_arb([arb(c)]) for c in lam]
    zero_v = MR(np.zeros(2 * C + 1))

    def sym(nmax):
        n = np.arange(-nmax, nmax + 1)
        s = np.where(n >= 0, 1.0, -1.0)
        m0 = MR.from_arb([arb(float(mu0))])
        a0 = MR(np.abs(n).astype(float)) + MR(s) * m0          # |n| + s_n mu0
        a1 = MR(s * float(mu1))                                 # exact: s_n = +-1
        return a0, a1, MR(s)

    a0c, a1c, sc = sym(N)          # columns
    a0r, a1r, sr = sym(R1)         # rows of L, M*
    n1 = 2 * N + 1
    eyeN = np.zeros((2 * R1 + 1, n1))
    eyeN[np.arange(n1) + (R1 - N), np.arange(n1)] = 1.0
    eyeN = MR(eyeN)

    def vec(lst, l):
        return lst[l] if 0 <= l < len(lst) else zero_v

    def lam_c(l):
        return lam_s[l] if 0 <= l < len(lam_s) else MR(np.zeros(1))

    def col(x):                    # as a row vector acting on the columns
        return MR(x.m[None, :], x.r[None, :])

    def row(x):
        return MR(x.m[:, None], x.r[:, None])

    def L_order(l):
        To, To1 = mr_toep(vec(om_v, l), R1, N), mr_toep(vec(om_v, l - 1), R1, N)
        Lm = -mr_toep(vec(dom_v, l), R1, N) - To * (col(a0c) + row(a0r)) - To1 * (col(a1c) + row(a1r))
        d = col(a0c) * lam_c(l) + col(a1c) * lam_c(l - 1)
        if l == 0:
            d = d - MR(np.ones((1, n1)))
        return Lm + eyeN * d

    def Ms_order(l):               # M* = 1 + dom + S (kom *)
        X = mr_toep(vec(dom_v, l), R1, N) + mr_toep(vec(kom_v, l), R1, N) * row(sr)
        return X + eyeN if l == 0 else X

    wR = np.maximum(np.abs(np.arange(-R, R + 1)), 1).astype(float)
    wN = np.maximum(np.abs(np.arange(-N, N + 1)), 1).astype(float)
    ones_R1 = np.ones(2 * R1 + 1)
    lamw = MR((1.0 / wR)[:, None], (U / wR)[:, None])

    def scaled(X):                 # Lambda^{-1} on the rows -R..R
        return X * lamw

    def pad_rows(X, nmax):         # rows -nmax..nmax -> rows -R..R
        Z = np.zeros((2 * R + 1, X.m.shape[1]))
        Zr = np.zeros_like(Z)
        Z[R - nmax: R + nmax + 1] = X.m
        Zr[R - nmax: R + nmax + 1] = X.r
        return MR(Z, Zr)

    # orders of the factors
    Ls = [L_order(l) for l in range(dw + 2)]                  # l <= dw + 1 (om has degree dw; a1 adds one)
    Mss = [Ms_order(l) for l in range(dw + 1)]
    nL = [float(_colnorm(X, ones_R1, wN).max()) for X in Ls]      # norms X_N -> Y of the orders of L
    nMs = [float(_colnorm(X, ones_R1, wN).max()) for X in Mss]
    ngi = [float(x.upper()) for x in g.norm_Y_by_order()]
    ngli = [float(x.upper()) for x in gl.norm_Y_by_order()]
    remA = 0.0
    remB = 0.0
    T1 = [None] * (mcut + 1)
    T3 = [None] * (mcut + 1)

    def acc(lst, m, X):
        lst[m] = X if lst[m] is None else lst[m] + X

    for i in range(len(g_v)):
        G = None
        for l in range(len(Ls)):
            if i + l > mcut:
                remA += ngi[i] * nL[l]
                continue
            if G is None:
                G = mr_toep(g_v[i], R, R1)
            acc(T1, i + l, G @ Ls[l])
    for i in range(len(gl_v)):
        G = None
        for l in range(len(Mss)):
            if i + l > mcut:
                remB += ngli[i] * nMs[l]
                continue
            if G is None:
                G = mr_toep(gl_v[i], R, R1)
            acc(T3, i + l, G @ Mss[l])
    del Ls, Mss, G
    zeroT = MR(np.zeros((2 * R + 1, n1)))
    T1 = [scaled(X) if X is not None else zeroT for X in T1]
    T3 = [scaled(X) if X is not None else zeroT for X in T3]
    T2, T4 = [], []
    two = MR(np.full((1, n1), 2.0))
    for m in range(mcut + 1):
        if m < len(gl_v):
            T2.append(scaled(-(mr_toep(gl_v[m], R, N) * (col(sc) * two))))
        else:
            T2.append(zeroT)
        if m <= dw:
            X = mr_toep(vec(dom_v, m), R, N) - mr_toep(vec(kom_v, m), R, N) * col(sc)
            if m == 0:
                X = X + pad_rows(MR(np.eye(n1)), N)
            T4.append(scaled(-X))
        else:
            T4.append(zeroT)
    # orders above mcut of T2 and T4 (norms X_N -> X of Lambda^{-1} f, i.e. Y norms)
    for m in range(mcut + 1, len(gl_v)):
        remB += 2 * ngli[m]
    domY = [float(x.upper()) for x in dom.norm_Y_by_order()]
    komY = [float(x.upper()) for x in kom.norm_Y_by_order()]
    for m in range(mcut + 1, dw + 1):
        remB += domY[m] + komY[m]
    # the varphi-varphi block of W_A: diag(a_n / max(1,|n|)), orders 0 and 1
    Dp = [pad_rows(MR(np.diag(a0c.m / wN), np.diag((a0c.r + U * np.abs(a0c.m)) / wN * (1 + 8 * U))), N),
          pad_rows(MR(np.diag(a1c.m / wN), np.diag(U * np.abs(a1c.m) / wN * (1 + 8 * U))), N)]
    if mcut < 1:
        remA += float(mu_sup.upper())

    # pinned columns: P Bcal Vbar_i, exactly
    pin = []
    rem_pin = 0.0
    kpin = 0
    for i in range(K):
        B1, B2 = ops.Bcal(Fk[i], Fp[i])
        ck = -(g * B2)
        cp = -B1
        assert ck.n <= R and cp.n <= R
        rk = _two_sided_mr(ck.rows(), ck.n, R)
        rp = _two_sided_mr(cp.rows(), cp.n, R)
        cols = []
        for m in range(max(len(rk), len(rp))):
            a = rk[m] if m < len(rk) else MR(np.zeros(2 * R + 1))
            b = rp[m] if m < len(rp) else MR(np.zeros(2 * R + 1))
            cm = MR(np.concatenate([a.m / wR, b.m / wR]),
                    (np.concatenate([a.r / wR, b.r / wR]) + U * np.concatenate([np.abs(a.m), np.abs(b.m)]))
                    * (1 + 8 * U) + ETA)
            cols.append(cm)
        hi = 0.0
        ww = np.concatenate([wR, wR])
        for m in range(mcut + 1, len(cols)):
            hi += float((cols[m].sup() * ww).sum() * mr.up(4 * R + 16)) / theta[i]
        rem_pin = mr.fmax(rem_pin, hi)
        kpin = max(kpin, len(cols))
        pin.append(cols[: mcut + 1])

    # norms of the kept orders of W_B and of the orders of Lambar, for the products above mcut
    def WB_block(b):               # rows (k: -R..R, varphi: -R..R), columns (k, varphi)
        top = MR(np.hstack([T2[b].m, T3[b].m]), np.hstack([T2[b].r, T3[b].r]))
        bot = MR(np.hstack([T4[b].m, np.zeros((2 * R + 1, n1))]), np.hstack([T4[b].r, np.zeros((2 * R + 1, n1))]))
        return MR(np.vstack([top.m, bot.m]), np.vstack([top.r, bot.r]))

    def WA_block(m):
        top = MR(np.hstack([T1[m].m, np.zeros((2 * R + 1, n1))]), np.hstack([T1[m].r, np.zeros((2 * R + 1, n1))]))
        dp = Dp[m] if m < 2 else zeroT
        bot = MR(np.hstack([np.zeros((2 * R + 1, n1)), dp.m]), np.hstack([np.zeros((2 * R + 1, n1)), dp.r]))
        return MR(np.vstack([top.m, bot.m]), np.vstack([top.r, bot.r]))

    WB = [WB_block(b) for b in range(mcut + 1)]
    WA = [WA_block(m) for m in range(mcut + 1)]
    del T1, T2, T3, T4
    wrow_full = np.concatenate([wR, wR])
    wcol = np.concatenate([wN, wN])
    nWB = [float(_colnorm(X, wrow_full, wcol).max()) for X in WB]
    pe = max(len(Lam[i][j]) for i in range(K) for j in range(K)) - 1
    nLam_m = []
    for a in range(pe + 1):
        rows_a = [sum((abs(arb(Lam[i][j][a])) if a < len(Lam[i][j]) else arb(0) for j in range(K)), arb(0))
                  for i in range(K)]
        nLam_m.append(mr.fmax(*(float(x.upper()) for x in rows_a)))
    rem = remA + float(nLam.upper()) * remB + rem_pin
    for a in range(pe + 1):
        for b in range(mcut + 1):
            if a + b > mcut:
                rem += nLam_m[a] * nWB[b]
    # remA, remB, rem_pin and the sum above are accumulated in double precision.  No chain of
    # roundings through them is longer than nrem, and up(nrem) covers nrem roundings.
    nrem = (len(g_v) + len(gl_v) + 2) * (dw + 3) + kpin + (pe + 1) * (mcut + 1) + 16
    rem = rem * mr.up(nrem)
    out.update(rem=rem, remA=remA, remB=remB, rem_pin=rem_pin)

    # assemble the kept orders: finite rows (|n| <= N) and tail rows (N < |n| <= R)
    n = 2 * n1
    fin1 = np.arange(R - N, R + N + 1)
    fin = np.concatenate([fin1, 2 * R + 1 + fin1])
    tail1 = np.concatenate([np.arange(0, R - N), np.arange(R + N + 1, 2 * R + 1)])
    tl = np.concatenate([tail1, 2 * R + 1 + tail1])
    nt = len(tl)
    slots = [_slot(P, N) for P in pinned]
    LamMR = [[[MR.from_arb([arb(c)]) for c in Lam[i][j]] for j in range(K)] for i in range(K)]

    def assemble(m, rows_idx):
        nr = len(rows_idx)
        Wm = np.zeros((K * nr, K * n))
        Wr = np.zeros((K * nr, K * n))
        for j in range(K):                    # output column of the unknown
            for jp in range(K):               # input column
                blk = None
                if j == jp:
                    blk = WA[m][rows_idx]
                for a in range(min(m, len(LamMR[jp][j]) - 1) + 1):
                    X = WB[m - a][rows_idx] * LamMR[jp][j][a]
                    blk = X if blk is None else blk + X
                bm, br = blk.m.copy(), blk.r.copy()
                bm[:, slots] = 0.0
                br[:, slots] = 0.0
                if j == jp:
                    for i, s in enumerate(slots):
                        if m < len(pin[i]):
                            bm[:, s] = pin[i][m].m[rows_idx]
                            br[:, s] = pin[i][m].r[rows_idx]
                Wm[j * nr: (j + 1) * nr, jp * n: (jp + 1) * n] = bm
                Wr[j * nr: (j + 1) * nr, jp * n: (jp + 1) * n] = br
        return MR(Wm, Wr)

    wblk = wcol.copy()
    for i, s in enumerate(slots):
        wblk[s] = theta[i]
    w = np.tile(wblk, K)                                  # weights of the unknown (finite block)
    wt = np.tile(np.concatenate([wR[tail1], wR[tail1]]), K)
    hats = [assemble(m, fin) for m in range(mcut + 1)]
    if debug:        # for the tests in experiments/test_bloch.py
        out["debug"] = dict(hats=[h.m.copy() for h in hats], tails=[assemble(m, tl).m for m in range(mcut + 1)],
                            R=R, w=w.copy(), wt=wt.copy(), p_A=p_A, p_B=p_B)
    t1 = time.time()
    Rf = [np.linalg.inv(hats[0].m)]
    for m in range(1, pR + 1):
        S = np.zeros_like(Rf[0])
        for i in range(1, min(m, mcut) + 1):
            S += hats[i].m @ Rf[m - i]
        Rf.append(-Rf[0] @ S)
    nR = sum(float(mr.col_norms(Rm, None, w, w).max()) for Rm in Rf) * (1 + 64 * U)
    z = 0.0
    zs = []
    for m in range(pR + mcut + 1):
        Zm = None
        for i in range(max(0, m - mcut), min(m, pR) + 1):
            Cm = MR(*mr.matmul(Rf[i], None, hats[m - i].m, hats[m - i].r))
            Zm = Cm if Zm is None else Zm + Cm
        if m == 0:
            idx = np.arange(K * n)
            old = Zm.m[idx, idx].copy()
            Zm.m[idx, idx] = old - 1.0
            # as in blocks.finite_block_bounds: a deficit of u r from the rounding of this sum is
            # covered by the factor of the column norms
            Zm.r[idx, idx] += 2 * U * (np.abs(old) + 1.0)
        zm = float(_colnorm(Zm, w, w).max())
        zs.append(zm)
        z += zm
    z = (z + nR * rem) * (1 + 64 * U)
    del hats, Zm
    e21cols = np.zeros(K * n)
    n21R = 0.0
    for a in range(mcut + 1):
        Ta = assemble(a, tl)
        e21cols += _colnorm(Ta, wt, w)
        for i in range(pR + 1):
            Cm = MR(*mr.matmul(Ta.m, Ta.r, Rf[i], None))
            n21R += float(_colnorm(Cm, wt, w).max())
        del Ta
    e21 = (float(e21cols.max()) + rem) * (1 + 64 * U)
    n21R = (n21R + rem * nR) * (1 + 64 * U)
    log(f"  [{time.time() - t1:.0f}s] finite block {K * n}: rem={rem:.2e} z={z:.3e} "
        f"(z_m: {' '.join('%.0e' % x for x in zs)}) nR={nR:.2f} e21={e21:.3f} n21R={n21R:.3f}")
    mr.finite(z=z, nR=nR, e21=e21, n21R=n21R, rem=rem)
    out.update(z=z, nR=nR, e21=e21, n21R=n21R, size=K * n)
    if not (z < 1):
        return out
    z, nR, e21, n21R = arb(z), arb(nR), arb(e21), arb(n21R)
    b = _up(nR / (1 - z))
    e21p = _up(n21R + e21 * nR * z / (1 - z))
    sigma = _up(_max(e21p, 1) * eps)
    out.update(b=b, e21p=e21p, sigma=sigma)
    if not (sigma < 1):
        log(f"  sigma={float(sigma):.3f} >= 1 (b={float(b):.2f} e21'={float(e21p):.3f})")
        return out
    k1 = b + (1 + b * eps) * e21p / (1 - sigma)
    k2 = (1 + b * eps) / (1 - sigma)
    kappa_c = _max(k1, k2)
    if not (kappa_c * eta < 1):
        return out
    kappa = _up(kappa_c / (1 - kappa_c * eta))
    hNK = _up(2 * kappa * kappa * beta * gamma)
    out.update(kappa=kappa, hNK=hNK)
    if not (hNK < 1):
        log(f"  kappa={float(kappa):.2f} hNK={float(hNK):.3e} >= 1")
        return out
    r = _up((1 - (1 - hNK).sqrt()) / (kappa * gamma))
    r_max = arb(((arb(1) / (kappa * gamma)) * arb("0.999")).lower())
    out.update(r=r, r_max=r_max, ok=bool(r < r_max))
    log(f"  b={float(b):.2f} e21'={float(e21p):.3f} sigma={float(sigma):.4f} kappa={float(kappa):.2f} "
        f"hNK={float(hNK):.3e} r={float(r):.3e}")
    return out


# ----------------------------------------------------------------------------
# Wave data on a disc or on a part of it
# ----------------------------------------------------------------------------

def shift_poly(rows, t0, rho):
    """Coefficients of p(t0 + rho s) in s for p(t) = sum_j rows[j] t^j (rows of balls)."""
    t0, rho = arb(t0), arb(rho)
    d = len(rows) - 1
    width = len(rows[0])
    out = []
    for m in range(d + 1):
        acc = [arb(0)] * width
        binom = arb(1)
        pw = arb(1)
        for j in range(m, d + 1):
            c = binom * pw
            acc = [a + c * x for a, x in zip(acc, rows[j])]
            binom = binom * (j + 1) / (j + 1 - m)
            pw = pw * t0
        f = rho ** m
        out.append([a * f for a in acc])
    return out


def _normX_even(row):
    s = abs(row[0])
    for k in range(1, len(row)):
        s += 2 * k * abs(row[k])
    return s


def wave_on_part(cert, r_min, t0=0, rho=1, dw=None, pg=None, tolM=1e-13, tolT=None):
    """The data of a certified disc of the chain, restricted to the disc t = t0 + rho s, |s| <= 1.

    cert: the certificate (see cert.py);  r_min: its verified radius.  The polynomial is truncated to
    the degree dw in s and to the modes whose neglected part has an X norm below tolM; what is dropped
    is added to the error bounds.  Returns a dict with the fields used by verify_subspace.
    """
    from .cert import cert_rows
    rows, lam = cert_rows(cert)
    assert abs(arb(t0)) + abs(arb(rho)) <= 1
    Hc, delta = arb(cert["Hc"]), arb(cert["delta"])
    rows = shift_poly(rows, t0, rho)
    lam = [x[0] for x in shift_poly([[c] for c in lam], t0, rho)]
    garr = shift_poly([[arb(x) for x in r] for r in cert["g"]], t0, rho)
    theta = arb(cert["theta"])
    drop_v, drop_l = arb(0), arb(0)
    if tolT is not None:
        # the smallest degree for which the dropped part is below tolT
        dw = len(rows) - 1
        acc = arb(0)
        while dw > 1:
            acc = acc + _normX_even(rows[dw]) + abs(lam[dw])
            if not (acc < tolT):
                break
            dw -= 1
    if dw is not None and dw < len(rows) - 1:
        for l in range(dw + 1, len(rows)):
            drop_v += _normX_even(rows[l])
            drop_l += abs(lam[l])
        rows, lam = rows[: dw + 1], lam[: dw + 1]
    M = len(rows[0]) - 1
    tails = [arb(0)] * (M + 2)
    for k in range(M, 0, -1):
        tails[k] = tails[k + 1] + sum((2 * k * abs(r[k]) for r in rows), arb(0))
    Me = M
    while Me > 8 and tails[Me] < tolM:
        Me -= 1
    drop_v += tails[Me + 1]
    rows = [r[: Me + 1] for r in rows]
    if pg is not None:
        garr = garr[: pg + 1]
    garr = [[float(x.mid()) for x in r] for r in garr]
    e_v = _up(arb(r_min) + drop_v)
    e_lam = _up(arb(r_min) / theta + drop_l)
    return dict(vrows=rows, lam=lam, garr=garr, Hc=Hc + delta * arb(t0), delta=delta * arb(rho),
                e_v=e_v, e_lam=e_lam, M=Me)
