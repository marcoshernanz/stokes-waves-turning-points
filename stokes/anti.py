"""The linearization on antiperiodic functions: a bordered inverse bound on a disc and an
enclosure of a scalar function whose zeros are the heights at which the linearization is singular.

Antiperiodic functions, f(u + 2 pi) = -f(u), together with the periodic ones span the functions
of period 4 pi.  The even ones have the basis cos(kappa u) and the odd ones sin(kappa u) with
kappa = 1/2, 3/2, ...  They are symmetric about every crest, so the strip identity of the paper
holds with the same symbols at half-integers: for the linearization L of Babenko's equation at
w = H v o u_h^{-1} and antiperiodic k, with g = k o u_h and om = H v,

    G g = lam Ds g - r g - g D om - om Ds g - Ds(om g),        G(k o u_h) = r (L k) o u_h,

where D = |D| tanh(h|D|) acts on the periodic function om and Ds has the symbol
kappa tanh(h kappa) on even and kappa coth(h kappa) on odd antiperiodic functions.

Basis and norms.  Basis functions e_k = 2 cos(kappa_k z) or 2 sin(kappa_k z), kappa_k = k - 1/2,
k >= 1.  For g = sum_k b_k e_k:  ||g||_X = sum_k (2k - 1)|b_k| (two-sided sum of |kappa||g_kappa|),
||g||_Y = sum_k 2|b_k|, so that ||g||_Y <= 2 ||g||_X and Lambda = |D| has the symbol |kappa|.

An antiperiodic function is stored as an FT object for Gamma with g(z) = exp(iz/2) Gamma(z), that
is Gamma_m = g_{m+1/2}.  Odd functions are multiplied by i, which makes the coefficients real.

For a disc of the chain, with xbar(t) and the approximate reciprocal a(t) = gbar(t) of verify.py,
`verify_ap` treats the operator

    W(t)(g, mu) = ( Lambda^{-1}( a(t) (Ghat(t) g + mu nu) ),  ell(g) )

on X x C (norm ||g||_X + |mu|), where Ghat(t) is G at xbar(t), and nu (a trigonometric polynomial)
and ell (a functional on the modes 1..N of norm at most one) are numerical data computed here from
the singular vectors of the finite block.  It computes

  kappa   >= sup_t ||W(t)^{-1}||,
  pert    >= kappa ||a|| c_s max(6|H|, 1/theta) r_min, a bound for the change of W when xbar is
             replaced by the true solution (c_s = 1 for even, coth(h/2) for odd functions),
  a polynomial (gb(t), mub(t)) and a number err such that the solution of
             Wtrue(t)(g, mu) = (0, 1) satisfies ||g - gb||_X + |mu - mub| <= err for |t| <= 1.

If pert < 1 then Wtrue(t) is invertible.  For real t the equation says G g + mu nu = 0, ell(g) = 1,
so the kernel of G at the height H(t) is at most one-dimensional, and it is nontrivial exactly if
mu(t) = 0.  At such a point <G'g, g> = -mu' <nu, g>, where <,> is the mean of the product; this is
the derivative of the eigenvalue that vanishes, times a positive number.  The polynomial
sb(t) = <nu, gb(t)> is returned as well, and |<nu, g> - sb| <= 2 ||nu||_Y err.
"""
import argparse
import json
import os
import time

import numpy as np
from flint import arb, arb_poly, ctx

from .ft import FT
from .system import Sys
from .cert import load_cert, cert_rows, ball_to_json, tie, check_tie
from . import mr
from .mr import U, ETA
from .verify import _up, _sum_abs, arb_max, _mr_rows

ZERO = arb(0)


# ----------------------------------------------------------------------------
# antiperiodic functions as FT objects
# ----------------------------------------------------------------------------

def ap_symbols(h, n, sign):
    """Balls [0, s_1, ..., s_n] with s_k = kappa_k tanh(h kappa_k) (sign = 1) or
    kappa_k coth(h kappa_k) (sign = -1), kappa_k = k - 1/2."""
    h = arb(h)
    out = [arb(0)]
    for k in range(1, n + 1):
        kap = arb(2 * k - 1) / 2
        th = (h * kap).tanh()
        out.append(kap * th if sign > 0 else kap / th)
    return out


def ap_D(F, dl):
    """Ds applied to an antiperiodic function: the coefficient Gamma_m belongs to the frequency
    m + 1/2, that is to kappa_{m+1} for m >= 0 and to -kappa_{-m} for m < 0."""
    return F._weighted(lambda m: dl[m + 1] if m >= 0 else dl[-m])


def ap_from_coeffs(rows, sign):
    """rows[j][k-1], k = 1..J: basis coefficients of the Taylor coefficient j.  Returns the FT."""
    J = max(len(r) for r in rows)
    out = []
    for r in rows:
        r = list(r) + [ZERO] * (J - len(r))
        neg = [(-x if sign < 0 else x) for x in reversed(r)]
        out.append(arb_poly(neg + r))
    return FT(J, out)


def ap_mode(j, sign):
    """The basis function e_j."""
    return FT(j, [arb_poly([sign] + [0] * (2 * j - 2) + [1])])


def ap_coeffs(P, n, count):
    """The basis coefficients b_1..b_count of the arb_poly P of half-width n.  Coefficients
    beyond `count` are dropped."""
    cs = P.coeffs()[n: n + count]
    return cs + [ZERO] * (count - len(cs))


def ap_norm_X(F):
    """Upper bound for sup_t ||.||_X of an antiperiodic FT (sum over the Taylor orders)."""
    s = arb(0)
    n = F.n
    for r in F.rows():
        for i, c in enumerate(r):
            s += abs(c) * abs(arb(2 * (i - n) + 1) / 2)
    return arb(s.upper())


def poly_to_mr_ap(P, n, R):
    """Basis coefficients 1..R of P divided by kappa_k, as midpoint-radius doubles."""
    cs = P.coeffs()[n:]
    for c in cs[R:]:
        assert c.is_zero()
    cs = cs[:R]
    m = np.zeros(R)
    r = np.zeros(R)
    L = len(cs)
    if L:
        m[:L] = [float(c) for c in cs]
        r[:L] = [float(c.rad()) for c in cs]
    # valid together with the second line for r, as explained in blocks._poly_to_mr
    r = r * (1 + 2.0 ** -40) + U * np.abs(m) + ETA
    kap = np.arange(R) + 0.5
    m = m / kap
    r = (r / kap + U * np.abs(m)) * (1 + 8 * U) + ETA
    return m, r


# ----------------------------------------------------------------------------
# double precision matrices (numerics only)
# ----------------------------------------------------------------------------

def ap_matrices(v, lam, H, h, n, sign):
    """Double precision matrices of G, of the multiplication by r and by q = lam - 2 om in the
    basis e_1..e_n (numerics only).  v: coefficients v_0, v_1, ... of the even function v."""
    L = 2 * n + 2
    om = np.zeros(L)
    m = min(len(v), L)
    om[:m] = H * np.asarray(v[:m], dtype=float)
    kk = np.arange(L)
    Dom = kk * np.tanh(h * kk) * om
    r = (-1.0) ** kk / np.cosh(h * kk)
    kap = np.arange(n) + 0.5
    d = kap * np.tanh(h * kap) if sign > 0 else kap / np.tanh(h * kap)
    i = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    a, s = np.abs(i - j), i + j + 1
    G = -(r[a] + sign * r[s]) - (Dom[a] + sign * Dom[s]) - (d[:, None] + d[None, :]) * (om[a] + sign * om[s])
    G[np.arange(n), np.arange(n)] += lam * d
    q = -2.0 * om
    q[0] += lam
    return G, r[a] + sign * r[s], q[a] + sign * q[s]


def border_data(W0, q0, M, sign):
    """Numerical data for the bordering (numerics only).

    W0: the N x N matrix of Lambda^{-1} a Ghat at the center.  With the singular vectors of the
    smallest singular value of W0 in the coordinates in which the norm of X is the l^1 norm, the
    functional ell is the right vector (scaled to norm one on X) and nu = q0 * Lambda n, cut to the
    degree M, for the left vector n, so that Lambda^{-1}(a nu) is close to n.
    Returns (nu, ell): basis coefficients 1..M and 1..N.
    """
    N = W0.shape[0]
    w = 2.0 * np.arange(N) + 1.0
    C = (w[:, None] * W0) / w[None, :]
    Um, sv, Vt = np.linalg.svd(C)
    nstar = Um[:, -1] / w
    nstar = nstar / (w * np.abs(nstar)).sum()
    ell = Vt[-1] * w / np.abs(Vt[-1]).max()
    f = (np.arange(N) + 0.5) * nstar
    qe = np.zeros(M + N + 2)
    m = min(len(q0), len(qe))
    qe[:m] = q0[:m]
    i = np.arange(M)[:, None]
    j = np.arange(N)[None, :]
    nu = (qe[np.abs(i - j)] + sign * qe[i + j + 1]) @ f
    return nu, ell, sv[-3:]


# ----------------------------------------------------------------------------
# finite block: double precision with error bounds, or columns in ball arithmetic
# ----------------------------------------------------------------------------

def _ext(a, n):
    out = np.zeros(n)
    m = min(len(a), n)
    out[:m] = a[:m]
    return out


def mult_matrix_ap(f, nrow, ncol, sign):
    """Matrix of g -> f*g for an even periodic f in the basis e_k (rows 1..nrow, columns 1..ncol),
    with an entrywise error bound.  f: exact doubles."""
    fe = _ext(f, nrow + ncol + 1)
    i = np.arange(nrow)[:, None]
    j = np.arange(ncol)[None, :]
    Mx = fe[np.abs(i - j)] + sign * fe[i + j + 1]
    return Mx, U * np.abs(Mx)


def L_matrix_ap(om, Dom, lam, d, r, nr, N, sign):
    """Enclosure of one Taylor coefficient of Ghat: rows 1..nr, columns 1..N.  om, Dom: (mid, rad)
    arrays of this Taylor coefficient of omega and D omega;  lam: (mid, rad);  d: (mid, rad) arrays
    of the symbol at kappa_1, kappa_2, ...;  r: (mid, rad) arrays of r_k for the coefficient of t^0
    and None otherwise."""
    L = nr + N + 1
    om_m, om_r = _ext(om[0], L), _ext(om[1], L)
    Do_m, Do_r = _ext(Dom[0], L), _ext(Dom[1], L)
    d_m, d_r = d
    ki = np.arange(nr)[:, None]
    ji = np.arange(N)[None, :]
    a = np.abs(ki - ji)
    s = ki + ji + 1
    S1 = Do_m[a] + sign * Do_m[s]
    R1_ = Do_r[a] + Do_r[s]
    S2 = om_m[a] + sign * om_m[s]
    R2 = om_r[a] + om_r[s] + U * np.abs(S2)
    dd = d_m[:nr][:, None] + d_m[:N][None, :]
    Rd = d_r[:nr][:, None] + d_r[:N][None, :] + U * np.abs(dd)
    P = dd * S2
    RP = np.abs(dd) * R2 + Rd * (np.abs(S2) + R2)
    inner = -(S1 + P)
    rad = R1_ + RP + 4 * U * (np.abs(S1) + np.abs(P))
    if r is not None:
        r_m, r_r = _ext(r[0], L), _ext(r[1], L)
        T = r_m[a] + sign * r_m[s]
        RT = r_r[a] + r_r[s]
        old = inner
        inner = old - T
        # as in blocks.L_matrix: the rounding error u |T| of the sum T is part of the last term
        rad = rad + RT + 4 * U * (np.abs(old) + np.abs(T))
    idx = np.arange(N)
    lj = lam[0] * d_m[:N]
    old = inner[idx, idx].copy()
    inner[idx, idx] = old + lj
    rad[idx, idx] += abs(lam[0]) * d_r[:N] + lam[1] * (np.abs(d_m[:N]) + d_r[:N]) \
        + 4 * U * (np.abs(old) + np.abs(lj))
    rad = rad * (1 + 32 * U) + ETA
    return inner, rad


def build_W_ap(om, Dom, lam, d, r, garr, N, R1, lcut, mcut, sign):
    """Enclosures of the Taylor coefficients (orders 0..mcut) of the columns e_1..e_N of
    Lambda^{-1} M_a Ghat, for the pairs (i, l) of orders with l <= lcut and i + l <= mcut.
    Rows 1..R with R = R1 + deg(a)."""
    Dg = len(garr[0]) - 1
    R = R1 + Dg
    Wm = [np.zeros((R, N)) for _ in range(mcut + 1)]
    Wr = [np.zeros((R, N)) for _ in range(mcut + 1)]
    Ls = []
    for l in range(min(lcut, mcut) + 1):
        Ls.append(L_matrix_ap((om[0][l], om[1][l]), (Dom[0][l], Dom[1][l]), (lam[0][l], lam[1][l]), d,
                              r if l == 0 else None, R1, N, sign))
    for i in range(len(garr)):
        if i > mcut:
            break
        G_m, G_r = mult_matrix_ap(garr[i], R, R1, sign)
        for l in range(len(Ls)):
            if i + l > mcut:
                break
            C_m, C_r = mr.matmul(G_m, G_r, Ls[l][0], Ls[l][1])
            Wm[i + l], Wr[i + l] = mr.add(Wm[i + l], Wr[i + l], C_m, C_r)
        del G_m, G_r
    kap = (np.arange(R) + 0.5)[:, None]
    for m in range(mcut + 1):
        A = Wm[m] / kap
        Wr[m] = (Wr[m] / kap + U * np.abs(A)) * (1 + 8 * U) + ETA
        Wm[m] = A
    return Wm, Wr


def build_W_columns_ap(g, om, Dom, lam, sys, dl, N, R, lcut, mcut, sign, keep_target=1e-9, log=None):
    """The same enclosures as build_W_ap, computed column by column in ball arithmetic.

    Column j of M_a Ghat(t) is a * T_j with
        T_j = (lambar s_j - r_K - D om - s_j om) e_j - Ds(om e_j).
    The Taylor orders m <= m_keep are returned as midpoint-radius matrices; the orders
    m_keep < m <= mcut are bounded in operator norm, and the sum of these bounds is `extra`.
    """
    lamF = FT(0, [arb_poly([c]) for c in lam])
    base = -(sys.r + Dom)
    omt = om.trunc_t(lcut)

    def column(j):
        E = ap_mode(j, sign)
        br = (base + lamF.scale(dl[j]) - om.scale(dl[j])).trunc_t(lcut)
        T = br * E - ap_D(omt * E, dl)
        return g.mul_trunc(T, mcut)

    wfin = 2.0 * np.arange(R) + 1.0

    def order_norms(C, j):
        out = []
        for m in range(mcut + 1):
            if m > C.d or C.polys[m].length() == 0:
                out.append(0.0)
                continue
            mm, rr = poly_to_mr_ap(C.polys[m], C.n, R)
            out.append(float(((np.abs(mm) + rr) * wfin).sum() * mr.up(R + 8) / (2.0 * j - 1.0)))
        return out

    est = np.zeros(mcut + 1)
    for j in sorted(set([1, 2, 3, max(1, N // 4), max(1, N // 2), N])):
        est = np.maximum(est, order_norms(column(j), j))
    m_keep = mcut
    while m_keep > 1 and est[m_keep:].sum() * 10 <= keep_target:
        m_keep -= 1
    Wm = [np.zeros((R, N)) for _ in range(m_keep + 1)]
    Wr = [np.zeros((R, N)) for _ in range(m_keep + 1)]
    high = np.zeros(mcut + 1)
    for j in range(1, N + 1):
        C = column(j)
        for m in range(mcut + 1):
            if m > C.d or C.polys[m].length() == 0:
                continue
            mm, rr = poly_to_mr_ap(C.polys[m], C.n, R)
            if m <= m_keep:
                Wm[m][:, j - 1] = mm
                Wr[m][:, j - 1] = rr
            else:
                high[m] = mr.fmax(high[m], float(((np.abs(mm) + rr) * wfin).sum() * mr.up(R + 8) / (2.0 * j - 1.0)))
    extra = float(high.sum() * (1 + 64 * U))
    if log:
        log(f"    columns: m_keep={m_keep} of {mcut}, orders above bounded by {extra:.2e}")
    return Wm, Wr, extra


def finite_block_bounds_ap(Wm, Wr, col, ell, N, pR, rem, log=None):
    """Bounds for the finite block (modes 1..N and mu), as blocks.finite_block_bounds.

    Wm[m], Wr[m]: enclosures of the columns e_1..e_N of the Taylor coefficient m of W (rows 1..R);
    col[m] = (mid, rad): the column of mu;  ell: the last row (exact doubles, N entries).
    rem >= sum over all Taylor orders of the operator norms of the part of W(t) that is not
    contained in the enclosures.

    Returns upper bounds z >= sup ||I - R What||, nR >= sup ||R||, e21 >= sup ||W21||,
    n21R >= sup ||W21 R|| for a polynomial R(t) of degree pR computed here, and the matrix R(0).
    """
    mcut = len(Wm) - 1
    n = N + 1
    w = np.concatenate([2.0 * np.arange(N) + 1.0, [1.0]])
    Rtot = Wm[0].shape[0]
    wt = 2.0 * np.arange(N, Rtot) + 1.0

    def hat(m):
        A = np.zeros((n, n))
        Ar = np.zeros((n, n))
        A[:N, :N] = Wm[m][:N]
        Ar[:N, :N] = Wr[m][:N]
        A[:N, N] = col[m][0][:N]
        Ar[:N, N] = col[m][1][:N]
        if m == 0:
            A[N, :N] = ell
        return A, Ar

    hats = [hat(m) for m in range(mcut + 1)]
    Rf = [np.linalg.inv(hats[0][0])]
    for m in range(1, pR + 1):
        S = np.zeros((n, n))
        for i in range(1, min(m, mcut) + 1):
            S += hats[i][0] @ Rf[m - i]
        Rf.append(-Rf[0] @ S)
    nRs = [float(mr.col_norms(Rm, None, w, w).max()) for Rm in Rf]
    nR = sum(nRs) * (1 + 64 * U)
    z = 0.0
    zs = []
    for m in range(pR + mcut + 1):
        Zm = None
        for i in range(max(0, m - mcut), min(m, pR) + 1):
            C = mr.matmul(Rf[i], None, hats[m - i][0], hats[m - i][1])
            Zm = C if Zm is None else mr.add(Zm[0], Zm[1], C[0], C[1])
        if m == 0:
            Am, Ar = Zm
            idx = np.arange(n)
            old = Am[idx, idx].copy()
            Am[idx, idx] = old - 1.0
            # as in blocks.finite_block_bounds: a deficit of u Ar from the rounding of this sum is
            # covered by the factor of col_norms
            Ar[idx, idx] += 2 * U * (np.abs(old) + 1.0)
        zm = float(mr.col_norms(Zm[0], Zm[1], w, w).max())
        zs.append(zm)
        z += zm
    z = (z + nR * rem) * (1 + 64 * U)
    e21cols = np.zeros(n)
    tails = []
    for m in range(mcut + 1):
        Tm = np.hstack([Wm[m][N:], col[m][0][N:, None]])
        Tr = np.hstack([Wr[m][N:], col[m][1][N:, None]])
        tails.append((Tm, Tr))
        e21cols += mr.col_norms(Tm, Tr, wt, w)
    e21 = (float(e21cols.max()) + rem) * (1 + 64 * U)
    n21R = 0.0
    for m in range(pR + mcut + 1):
        Zm = None
        for i in range(max(0, m - mcut), min(m, pR) + 1):
            C = mr.matmul(tails[m - i][0], tails[m - i][1], Rf[i], None)
            Zm = C if Zm is None else mr.add(Zm[0], Zm[1], C[0], C[1])
        n21R += float(mr.col_norms(Zm[0], Zm[1], wt, w).max())
    n21R = (n21R + rem * nR) * (1 + 64 * U)
    if log:
        log(f"    z={z:.3e} (z_m: {' '.join('%.0e' % x for x in zs)}) nR={nR:.2f} e21={e21:.4f} n21R={n21R:.4f}")
    mr.finite(z=z, nR=nR, e21=e21, n21R=n21R, rem=rem)
    return dict(z=z, nR=nR, e21=e21, n21R=n21R, zs=zs, R0=Rf[0])


# ----------------------------------------------------------------------------
# the polynomial (gb, mub) (numerics; its residual is bounded in verify_ap)
# ----------------------------------------------------------------------------

def solve_mu(sys, dl, sign, g, om, Dom, lam, nu, ell, R0, N, M, pmu, log=None):
    """Taylor polynomial of degree pmu of the solution of Ghat(t) g + mu nu = 0, ell(g) = 1.

    The coefficient of t^s solves Ghat_0 g_s + mu_s nu = -sum_{l>=1} Ghat_l g_{s-l}; it is found
    by iterative refinement with the residual in ball arithmetic and the approximate inverse R0
    of the finite block at the center.  Returns the rows g_s (basis coefficients 1..M, exact
    balls) and the list mu_s.
    """
    nuP = ap_from_coeffs([[arb(float(x)) for x in nu]], sign)
    a0 = g.polys[0]
    na = g.n
    r0 = sys.r.polys[0]
    nr = sys.r.n
    p1 = om.d
    ellb = [float(x) for x in ell[:M]]
    kapN = np.arange(N) + 0.5

    def poly_of(row):
        return ap_from_coeffs([row], sign)

    def lift(P, n_from, n_to):
        return P if n_to == n_from else P.left_shift(n_to - n_from)

    def add(acc, P, n):
        """acc = (poly, n) or None."""
        if acc is None:
            return (P, n)
        Q, m = acc
        t = max(m, n)
        return (lift(Q, m, t) + lift(P, n, t), t)

    Gam, DGam = [], []          # FT objects of g_j and Ds g_j (half-width M)
    rows, mus = [], []
    for s in range(pmu + 1):
        # T = coefficient s of sum_{l>=1} Ghat_l g_{s-l}
        T = None
        P2 = None
        for l in range(1, min(s, p1) + 1):
            Gj, DGj = Gam[s - l], DGam[s - l]
            if l < len(lam):
                T = add(T, DGj.polys[0] * lam[l], M)
            T = add(T, -(Dom.polys[l] * Gj.polys[0]) - om.polys[l] * DGj.polys[0], om.n + M)
            P2 = add(P2, om.polys[l] * Gj.polys[0], om.n + M)
        if P2 is not None:
            T = add(T, -ap_D(FT(P2[1], [P2[0]]), dl).polys[0], P2[1])
        row = [arb(0)] * M
        mu = arb(0)
        last = None
        for it in range(40):
            Gs = poly_of(row)
            DGs = ap_D(Gs, dl)
            rho = add(T, DGs.polys[0] * lam[0], M)
            rho = add(rho, -(r0 * Gs.polys[0]), nr + M)
            rho = add(rho, -(Dom.polys[0] * Gs.polys[0]) - om.polys[0] * DGs.polys[0], om.n + M)
            rho = add(rho, -ap_D(FT(om.n + M, [om.polys[0] * Gs.polys[0]]), dl).polys[0], om.n + M)
            rho = add(rho, nuP.polys[0] * mu, nuP.n)
            pre = a0 * rho[0]
            cs = ap_coeffs(pre, na + rho[1], N)
            b = np.array([float(c) for c in cs] + [0.0])
            b[:N] /= kapN
            el = arb(0)
            for k in range(M):
                el += row[k] * ellb[k]
            b[N] = float(el - (1 if s == 0 else 0))
            size = float(np.abs(b[:N] * (2 * kapN)).sum() + abs(b[N]))
            if last is not None and size > 0.5 * last:
                break
            last = size
            dx = -(R0 @ b)
            row = [arb((row[k] + float(dx[k])).mid()) for k in range(M)]
            mu = arb((mu + float(dx[N])).mid())
        Gs = poly_of(row)
        Gam.append(Gs)
        DGam.append(ap_D(Gs, dl))
        rows.append(row)
        mus.append(mu)
        if log and (s < 3 or s == pmu):
            log(f"    order {s}: {it} refinements, residual {last:.2e}, mu_s = {float(mu):.6e}")
    return rows, mus


# ----------------------------------------------------------------------------
# verification
# ----------------------------------------------------------------------------

def verify_ap(rows, lam, garr, Hc, delta, h, N, r_min, sign, K=None, pR=5, theta=0.25, rem_target=1e-7,
              prec=128, backend="float", pmu=None, log=print):
    """Bounds for the bordered operator on even (sign = 1) or odd (sign = -1) antiperiodic
    functions on one disc.  See the module docstring.

    rows, lam, garr, Hc, delta, h, theta: the data of the disc as in verify.verify_disc;
    r_min: the radius of verify_disc (an upper bound).
    """
    out = {"ok": False}
    ctx.prec = prec
    Hc, delta, h, theta = arb(Hc), arb(delta), arb(h), arb(theta)
    vbar = FT.from_even([[arb(x) for x in r] for r in rows])
    lam = [arb(x) for x in lam]
    garr = [np.asarray(r, dtype=float) for r in garr]
    g = FT.from_even([[arb(float(x)) for x in r] for r in garr])
    M, p, pg = vbar.n, vbar.d, g.d
    if pmu is None:
        pmu = p
    if K is None:
        K = N
    assert K >= M and N > M
    kap0 = arb(2 * (N - M) + 1) / 2                 # N + 1/2 - M
    R1 = N + K
    nmax = R1 + 2 * M + 8
    sys = Sys(h, K, nmax)
    dl = ap_symbols(h, nmax + 1, sign)
    ch = arb(1) if sign > 0 else _up(1 / (h / 2).tanh())      # s_k <= ch kappa_k
    lamF = FT(0, [arb_poly([c]) for c in lam])
    HF = FT.affine(Hc, delta)
    Hmax = _up(abs(Hc) + abs(delta))
    ng = g.norm_Y()
    rtail = sys.rtail
    Nh = arb(2 * N + 1) / 2

    # --- tail estimate ---------------------------------------------------------
    om = HF * vbar
    Dom = sys.D(om)
    c = lamF - om.scale(2)
    eps_g = (g * c - FT.const(1)).norm_Y()
    psi = g * (sys.r + Dom + om.kmul())
    npsi = _up(psi.norm_Y() + ng * rtail)
    if sign > 0:
        assert 2 * h * kap0 > 1
        tau = 2 * kap0 * (-2 * h * kap0).exp()       # >= sup_{kappa >= kap0} kappa (1 - tanh(h kappa))
    else:
        tau = 2 * kap0 / ((2 * h * kap0).exp() - 1)  # >= sup_{kappa >= kap0} kappa (coth(h kappa) - 1)
    lam_sup = _up(_sum_abs(lam))
    eps = _up(eps_g + (npsi + ng * tau * (lam_sup + 2 * om.norm_Y())) / Nh)
    gam = _up(ng * arb_max([6 * Hmax, 1 / theta]))
    out.update(eps_g=eps_g, eps=eps, ng=ng)

    # --- Taylor pairs that are not multiplied out ---------------------------------
    nr_ = _up(sys.r.norm_Y() + rtail)
    omX = om.norm_X_by_order()
    gY = g.norm_Y_by_order()
    normL = []
    for l in range(p + 2):
        a = ch * ((abs(lam[l]) if l <= p else 0) + 6 * omX[l]) + (2 * nr_ if l == 0 else 0)
        normL.append(_up(a))
    fl = [float(x) for x in normL]
    fg = [float(x) for x in gY]
    lcut = p + 1
    while lcut > 0 and float(ng) * sum(fl[lcut:]) <= rem_target:
        lcut -= 1
    mcut = pg + lcut
    while mcut > 0 and sum(fg[i] * fl[l] for i in range(pg + 1) for l in range(lcut + 1)
                           if i + l >= mcut) <= rem_target:
        mcut -= 1
    rem = ng * rtail * 2
    for i in range(pg + 1):
        for l in range(p + 2):
            if l > lcut or i + l > mcut:
                rem += gY[i] * normL[l]
    rem = _up(rem)
    out.update(lcut=lcut, mcut=mcut)

    # --- columns of the modes ------------------------------------------------------
    t0 = time.time()
    remf = float(rem.upper()) * (1 + 2.0 ** -40)
    R = R1 + g.n
    if backend == "columns":
        Wm, Wr, extra = build_W_columns_ap(g, om, Dom, lam, sys, dl, N, R, lcut, mcut, sign, log=log)
        remf = (remf + extra) * (1 + 2.0 ** -40)
    else:
        om_mr = _mr_rows(om.even_rows(), M + 1)
        Dom_mr = _mr_rows(Dom.even_rows(), M + 1)
        lam_mr = mr.from_arb(lam + [arb(0)])
        d_mr = mr.from_arb(dl[1: R1 + 1])
        r_mr = mr.from_arb(sys.r.even_rows()[0])
        Wm, Wr = build_W_ap(om_mr, Dom_mr, lam_mr, d_mr, r_mr, garr, N, R1, lcut, mcut, sign)
    mkeep = len(Wm) - 1

    # --- bordering: numerical data, then the column of mu in ball arithmetic ------------
    q0 = [-2 * float(x) for x in om.even_rows()[0]]
    q0[0] += float(lam[0])
    nu, ell, svs = border_data(Wm[0][:N], np.array(q0), M, sign)
    nuF = ap_from_coeffs([[arb(float(x)) for x in nu]], sign)
    nuY = _up(nuF.norm_Y())
    C = g.mul_trunc(nuF, mkeep)
    col = []
    for m in range(mkeep + 1):
        if m <= C.d and C.polys[m].length() > 0:
            col.append(poly_to_mr_ap(C.polys[m], C.n, R))
        else:
            col.append((np.zeros(R), np.zeros(R)))
    remc = arb(0)
    for i in range(mkeep + 1, pg + 1):
        remc += gY[i] * nuY
    remf = (remf + float(_up(remc).upper())) * (1 + 2.0 ** -40)
    out.update(rem=arb(remf), svs=[float(x) for x in svs])

    # --- finite block ------------------------------------------------------------
    fb = finite_block_bounds_ap(Wm, Wr, col, ell, N, pR, remf, log=log)
    del Wm, Wr
    log(f"  [{time.time() - t0:.0f}s] finite block done")
    z, nR, e21, n21R = (arb(float(fb[k])) for k in ("z", "nR", "e21", "n21R"))
    out.update(z=z, nR=nR, e21=e21, n21R=n21R)
    if not (z < 1):
        return out
    b = _up(nR / (1 - z))
    e21p = _up(n21R + e21 * nR * z / (1 - z))
    sigma = _up(arb_max([arb(1), e21p]) * eps)
    out.update(b=b, e21p=e21p, sigma=sigma)
    if not (sigma < 1):
        return out
    kappa = arb_max([b + (1 + b * eps) * e21p / (1 - sigma), (1 + b * eps) / (1 - sigma)])
    pc = _up(ch * gam * arb(r_min))                  # ||Lambda^{-1} a (G - Ghat) g||_X <= pc ||g||_X
    pert = _up(kappa * pc)
    out.update(kappa=kappa, pert=pert)
    log(f"  b={float(b):.2f} e21'={float(e21p):.4f} sigma={float(sigma):.4f} kappa={float(kappa):.2f} "
        f"pert={float(pert):.3e}")
    if not (pert < 1):
        return out

    # --- the polynomial (gb, mub) and its residual ------------------------------------
    t0 = time.time()
    grows, mus = solve_mu(sys, dl, sign, g, om, Dom, lam, nu, ell, fb["R0"], N, M, pmu, log=log)
    gF = ap_from_coeffs(grows, sign)
    DgF = ap_D(gF, dl)
    muF = FT(0, [arb_poly([x]) for x in mus])
    T = lamF * DgF - sys.r * gF - Dom * gF - om * DgF - ap_D(om * gF, dl) + muF * nuF
    res = g * T
    beta_F = _up(res.norm_Y() + ng * rtail * gF.norm_Y())
    beta_l = arb(0)
    sb = []
    for s in range(pmu + 1):
        el = arb(0)
        sp = arb(0)
        for k in range(M):
            el += grows[s][k] * float(ell[k])
            sp += grows[s][k] * float(nu[k])
        beta_l += abs(el - (1 if s == 0 else 0))
        sb.append(2 * sp)
    gX = ap_norm_X(gF)
    err = _up(kappa / (1 - pert) * (beta_F + beta_l + pc * gX))
    out.update(beta_F=beta_F, beta_l=_up(beta_l), gX=gX, err=err, nuY=nuY, mu=mus, s=sb, ok=True)
    log(f"  [{time.time() - t0:.0f}s] mu: residual {float(beta_F):.2e} + {float(_up(beta_l)):.2e}, |g|_X <= "
        f"{float(gX):.2f}, err = {float(err):.2e}, mu(0) = {float(mus[0]):.6e}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("certdir")
    ap.add_argument("boundsdir", help="directory with disc_XXXX.json of verify_chain; ape_XXXX.json and "
                                      "apo_XXXX.json are written here")
    ap.add_argument("--sector", default="eo", choices=["e", "o", "eo"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=10 ** 9)
    ap.add_argument("--pR", type=int, default=5)
    ap.add_argument("--backend", default="auto", choices=["auto", "float", "columns"])
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if not __debug__:
        raise SystemExit("the checks of this program are assert statements; do not run it with -O")
    names = sorted(f for f in os.listdir(a.boundsdir) if f.startswith("disc_") and f.endswith(".json"))
    for name in names:
        i = int(name[5:9])
        if i % a.of != a.part or not (a.first <= i <= a.last):
            continue
        for sec in a.sector:
            target = os.path.join(a.boundsdir, f"ap{sec}_" + name[5:])
            if os.path.exists(target) and not a.redo:
                continue
            with open(os.path.join(a.boundsdir, name)) as f:
                bd = json.load(f)
            if not bd["ok"]:
                continue
            c = load_cert(os.path.join(a.certdir, name + ".gz"))
            check_tie(bd, c["sha256"], what=name)
            assert float(c["Hc"]).hex() == bd["Hc"] and float(c["delta"]).hex() == bd["delta"]
            assert [str(n) for n in c["lam"]] == bd["lam"], "the bounds belong to another certificate"
            ctx.prec = bd["prec"]
            rows, lam = cert_rows(c)
            backend = a.backend
            if backend == "auto":
                backend = "float" if 2 * sum(abs(x) for x in c["g"][0]) < 1e7 else "columns"
            t0 = time.time()
            out = verify_ap(rows, lam, c["g"], c["Hc"], c["delta"], c["h"], bd["N"], bd["r_min"],
                            1 if sec == "e" else -1, pR=a.pR, theta=c["theta"], prec=bd["prec"], backend=backend,
                            log=print if a.verbose else (lambda s: None))
            res = dict(index=i, sector=sec, Hc=bd["Hc"], delta=bd["delta"], N=bd["N"], r_min=bd["r_min"],
                       lam=bd["lam"], backend=backend, matmul=mr.kernel_id(), ok=bool(out["ok"]),
                       seconds=round(time.time() - t0, 1))
            res.update(tie(c, os.path.join(a.boundsdir, name)))
            for key in ("eps_g", "eps", "rem", "z", "nR", "b", "e21p", "sigma", "kappa", "pert", "beta_F", "beta_l",
                        "gX", "err", "nuY"):
                if key in out:
                    res[key] = float(arb(out[key]).upper()) * (1 + 2.0 ** -40) + 1e-320
            if out["ok"]:
                res["mu"] = [ball_to_json(x) for x in out["mu"]]
                res["s"] = [ball_to_json(x) for x in out["s"]]
            res["svs"] = out.get("svs")
            tmp = target + ".tmp"
            with open(tmp, "w") as f:
                json.dump(res, f, indent=0)
            os.replace(tmp, target)
            print(f"disc {i} {sec}: ok={res['ok']} z={res.get('z', float('nan')):.2e} "
                  f"kappa={res.get('kappa', float('nan')):.1f} pert={res.get('pert', float('nan')):.2e} "
                  f"err={res.get('err', float('nan')):.2e} mu0={float(out['mu'][0]) if out['ok'] else float('nan'):.4e} "
                  f"[{res['seconds']}s]", flush=True)


if __name__ == "__main__":
    main()
