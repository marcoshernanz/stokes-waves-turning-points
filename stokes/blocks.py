"""Finite-block part of the inverse bound, in midpoint-radius double arithmetic.

For H(t) = Hc + delta t and W(t) = A0(t) DPhi(xbar(t); H(t)) this module encloses the
Taylor coefficients (in t) of the columns j = 0..N (cosine modes) and mu of W(t),

    W(t) = Lambda^{-1} M_{gbar(t)} Lhat(t)  (first component),   ell (second component),

where Lhat(t) (g, mu) = lam D g - r_K*g - (g D om + om D g + D(om g)) + mu D vbar,
om = H vbar, D has the symbol d_k = |k| tanh(h|k|) and r_K is r truncated to |k| <= K.
Only the pairs (i, l) of Taylor orders of gbar and Lhat with l <= lcut and i + l <= mcut
are multiplied out; the others are bounded in norm by the caller (see verify.py).

Cosine coordinates: an even sequence g is stored as (g_0, g_1, ..., ); the basis vector
number j is 1 for j = 0 and exp(ijz) + exp(-ijz) for j >= 1.
"""
import numpy as np

from . import mr
from .mr import U, ETA


def mult_matrix(f, nrow, ncol):
    """Matrix of g -> f*g in cosine coordinates (rows 0..nrow, columns 0..ncol), with an
    entrywise error bound.  f = (f_0, f_1, ...) are exact doubles (zero beyond len(f))."""
    fe = np.zeros(nrow + ncol + 2)
    m = min(len(f), nrow + ncol + 2)
    fe[:m] = f[:m]
    k = np.arange(nrow + 1)[:, None]
    j = np.arange(ncol + 1)[None, :]
    M = fe[np.abs(k - j)] + fe[k + j]
    M[:, 0] = fe[: nrow + 1]
    R = U * np.abs(M)
    R[:, 0] = 0.0
    return M, R


def _ext(a, n):
    out = np.zeros(n)
    m = min(len(a), n)
    out[:m] = a[:m]
    return out


def L_matrix(om, Dom, lam, d, r, b, N, R1):
    """Enclosure of one Taylor coefficient of Lhat: rows 0..R1 (modes), columns 0..N and mu.

    om, Dom, b: (mid, rad) arrays of the coefficients (k = 0..M) of this Taylor coefficient
    of omega, D omega and D vbar;  lam: (mid, rad) of the coefficient of lambar;  d: (mid,
    rad) arrays of d_k, k = 0..R1;  r: (mid, rad) arrays of r_k (k = 0..K) for the
    coefficient of t^0 and None otherwise.
    """
    nr = R1 + 1
    L = nr + N + 2
    om_m, om_r = _ext(om[0], L), _ext(om[1], L)
    Do_m, Do_r = _ext(Dom[0], L), _ext(Dom[1], L)
    d_m, d_r = d
    ki = np.arange(nr)[:, None]
    ji = np.arange(N + 1)[None, :]
    a = np.abs(ki - ji)
    s = ki + ji
    S1 = Do_m[a] + Do_m[s]
    R1_ = Do_r[a] + Do_r[s]
    S2 = om_m[a] + om_m[s]
    R2 = om_r[a] + om_r[s] + U * np.abs(S2)
    dd = d_m[:nr][:, None] + d_m[: N + 1][None, :]
    Rd = d_r[:nr][:, None] + d_r[: N + 1][None, :] + U * np.abs(dd)
    P = dd * S2
    RP = np.abs(dd) * R2 + Rd * (np.abs(S2) + R2)
    inner = -(S1 + P)
    rad = R1_ + RP + 4 * U * (np.abs(S1) + np.abs(P))
    # column j = 0: g = 1 gives -(D om)_k - d_k om_k
    t0 = d_m[:nr] * om_m[:nr]
    inner[:, 0] = -(Do_m[:nr] + t0)
    rad[:, 0] = Do_r[:nr] + np.abs(d_m[:nr]) * om_r[:nr] + d_r[:nr] * (np.abs(om_m[:nr]) + om_r[:nr]) \
        + 4 * U * (np.abs(Do_m[:nr]) + np.abs(t0))
    if r is not None:
        r_m, r_r = _ext(r[0], L), _ext(r[1], L)
        T = r_m[a] + r_m[s]
        T[:, 0] = r_m[:nr]
        RT = r_r[a] + r_r[s]
        RT[:, 0] = r_r[:nr]
        old = inner
        inner = old - T
        # RT does not contain the rounding error u |T| of the sum T.  It is part of the last term:
        # the sum T and the difference old - T have errors of at most u |T| + u (|old| + |T|).
        rad = rad + RT + 4 * U * (np.abs(old) + np.abs(T))
    # + lam * d_j on the diagonal
    idx = np.arange(N + 1)
    lj = lam[0] * d_m[: N + 1]
    old = inner[idx, idx].copy()
    inner[idx, idx] = old + lj
    rad[idx, idx] += abs(lam[0]) * d_r[: N + 1] + lam[1] * (np.abs(d_m[: N + 1]) + d_r[: N + 1]) \
        + 4 * U * (np.abs(old) + np.abs(lj))
    rad = rad * (1 + 32 * U) + ETA
    out_m = np.zeros((nr, N + 2))
    out_r = np.zeros((nr, N + 2))
    out_m[:, : N + 1] = inner
    out_r[:, : N + 1] = rad
    nb = min(len(b[0]), nr)
    out_m[:nb, N + 1] = b[0][:nb]
    out_r[:nb, N + 1] = b[1][:nb]
    return out_m, out_r


def build_W(om, Dom, lam, d, r, b, garr, N, R1, lcut, mcut, log=None):
    """Enclosures of the Taylor coefficients W_m, m = 0..mcut, of the columns of W(t),
    using the pairs (i, l) with l <= lcut and i + l <= mcut.

    om, Dom, b: pairs (mid, rad) of arrays [l][k];  lam: pair of arrays [l];  d, r: pairs of
    arrays [k];  garr[i][k]: exact doubles.  Returns lists Wm, Wr of arrays with rows 0..R
    (modes, already divided by max(1,k)) and columns 0..N, mu.
    """
    Dg = len(garr[0]) - 1
    R = R1 + Dg
    Wm = [np.zeros((R + 1, N + 2)) for _ in range(mcut + 1)]
    Wr = [np.zeros((R + 1, N + 2)) for _ in range(mcut + 1)]
    Ls = []
    for l in range(min(lcut, mcut) + 1):
        Ls.append(L_matrix((om[0][l], om[1][l]), (Dom[0][l], Dom[1][l]), (lam[0][l], lam[1][l]), d,
                           r if l == 0 else None, (b[0][l], b[1][l]), N, R1))
    for i in range(len(garr)):
        if i > mcut:
            break
        G_m, G_r = mult_matrix(garr[i], R, R1)
        for l in range(len(Ls)):
            if i + l > mcut:
                break
            C_m, C_r = mr.matmul(G_m, G_r, Ls[l][0], Ls[l][1])
            Wm[i + l], Wr[i + l] = mr.add(Wm[i + l], Wr[i + l], C_m, C_r)
        del G_m, G_r
    # Lambda^{-1}
    lamw = np.maximum(np.arange(R + 1), 1).astype(float)[:, None]
    for m in range(mcut + 1):
        Wm[m] = Wm[m] / lamw
        Wr[m] = (Wr[m] / lamw + U * np.abs(Wm[m])) * (1 + 8 * U) + ETA
    return Wm, Wr


def finite_block_bounds(Wm, Wr, N, theta, pR, rem, log=None, first=0, ell=None):
    """Bounds for the finite block from the enclosures of W_m (m = 0..mcut).

    The finite block consists of the modes first..N and of mu.  For first = 0 (even functions) the
    matrices have the columns 0..N, mu and the last row of the block is ell(g) = g(0) - g(pi).  For
    first = 1 (odd functions, see odd.py) they have the columns 1..N, mu and the last row is given by
    `ell` (exact doubles, one entry for each mode).

    rem >= sum over all Taylor orders of the operator norms (X_N x C -> X x C) of the part
    of W(t) that is not contained in the enclosures.

    Returns upper bounds (z, nR, e21, n21R):
      z    >= sup_t || I - R(t) What(t) ||,   nR >= sup_t ||R(t)||,
      e21  >= sup_t || W21(t) ||,             n21R >= sup_t || W21(t) R(t) ||,
    for the polynomial R(t) of degree pR computed here numerically.
    """
    mcut = len(Wm) - 1
    n = N + 2 - first
    theta = float(theta)
    w = np.concatenate([[1.0][first:], 2.0 * np.arange(1, N + 1), [theta]])   # finite block
    assert Wm[0].shape[1] == n
    Rtot = Wm[0].shape[0] - 1
    wt = 2.0 * np.arange(N + 1, Rtot + 1)                                      # tail rows
    # finite block: rows 0..N of W plus the ell-row
    def hat(m):
        A = np.zeros((n, n)); Ar = np.zeros((n, n))
        A[: n - 1] = Wm[m][first: N + 1]; Ar[: n - 1] = Wr[m][first: N + 1]
        if m == 0:
            if ell is None:
                A[n - 1, 1: N + 1: 2] = 4.0
            else:
                A[n - 1, : n - 1] = ell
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
    nWs = [float(mr.col_norms(hats[m][0], hats[m][1], w, w).max()) for m in range(mcut + 1)]
    # z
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
            # The subtraction has an error of at most u (|old| + 1).  The sum on the next line is
            # rounded, so it can fall short of Ar + u (|old| + 1) by u Ar if Ar exceeds |old| + 1.
            # col_norms multiplies by up(n + 8) = 1 + 4 (n + 16) u, of which it needs (n + 4) u for
            # its own sum, so a relative deficit of u in the entries is covered there.
            Ar[idx, idx] += 2 * U * (np.abs(old) + 1.0)
        zm = float(mr.col_norms(Zm[0], Zm[1], w, w).max())
        zs.append(zm)
        z += zm
    z = (z + nR * rem) * (1 + 64 * U)
    # W21 and W21 R
    e21cols = np.zeros(n)
    tails = []
    for m in range(mcut + 1):
        Tm, Tr = Wm[m][N + 1:], Wr[m][N + 1:]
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
    return dict(z=z, nR=nR, e21=e21, n21R=n21R, zs=zs, nWs=nWs, nRs=nRs)


# ----------------------------------------------------------------------------
# Columns of W(t) in ball arithmetic
# ----------------------------------------------------------------------------

def _poly_to_mr(P, n, kmax):
    """Even part (k = 0..kmax) of the Laurent polynomial P centered at n, divided by
    max(1, k), as midpoint-radius doubles."""
    cs = P.coeffs()[n:]
    m = np.zeros(kmax + 1)
    r = np.zeros(kmax + 1)
    L = min(len(cs), kmax + 1)
    assert len(cs) <= kmax + 1
    if L:
        m[:L] = [float(c) for c in cs[:L]]
        r[:L] = [float(c.rad()) for c in cs[:L]]
    # The two lines for r are valid together, not one by one.  The first must give at least
    # rad (1 + u) + u |m|: the radius was rounded to a double and the midpoint to m.  As computed it
    # can fall short by u^2 |m| when rad is tiny, because the sum is rounded.  The second line needs
    # u |m / k| for the division and three rounding errors of its own operations, and its factor
    # (1 + 8u) leaves more than 4 u^2 |m / k| beyond that, which covers the deficit of the first.
    r = r * (1 + 2.0 ** -40) + U * np.abs(m) + ETA
    k = np.maximum(np.arange(kmax + 1), 1).astype(float)
    m = m / k
    r = (r / k + U * np.abs(m)) * (1 + 8 * U) + ETA
    return m, r


def build_W_columns(g, om, Dom, lam, sys, Dv, N, R, lcut, mcut, theta, keep_target=1e-9, log=None):
    """The same enclosures as build_W, computed column by column in ball arithmetic.

    g, om, Dom, Dv: FT objects (gbar, omega, D omega, D vbar);  lam: list of balls.
    Column j of M_gbar Lhat(t) is gbar * T_j with

        T_j = (lambar d_j - r_K - D om - d_j om) e_j - D(om e_j),     e_j = cosine mode j,

    and the last column is gbar * D vbar.  The Taylor orders m <= m_keep are returned as
    midpoint-radius matrices (rows 0..R, divided by max(1,k)); the orders m_keep < m <= mcut
    are only bounded in operator norm, and the sum of these bounds is returned as `extra`.
    The rounding errors of this construction do not grow with the size of gbar.
    """
    from flint import arb, arb_poly
    from .ft import FT
    d = sys.d
    lamF = FT(0, [arb_poly([c]) for c in lam])
    base = -(sys.r + Dom)                     # -(r_K + D om), all Taylor orders
    gl = g

    def column(j):
        if j == N + 1:
            T = Dv.trunc_t(lcut)
        else:
            if j == 0:
                E = FT.const(1)
            else:
                E = FT(j, [arb_poly([1] + [0] * (2 * j - 1) + [1])])
            br = (base + lamF.scale(d[j]) - om.scale(d[j])).trunc_t(lcut)
            T = br * E - sys.D(om.trunc_t(lcut) * E)
        return gl.mul_trunc(T, mcut)

    wfin = np.concatenate([[1.0], 2.0 * np.arange(1, R + 1)])
    colw = np.concatenate([[1.0], 2.0 * np.arange(1, N + 1), [float(theta)]])

    def order_norms(C, j):
        out = []
        for m in range(mcut + 1):
            if m > C.d or C.polys[m].length() == 0:
                out.append(0.0)
                continue
            mm, rr = _poly_to_mr(C.polys[m], C.n, R)
            out.append(float(((np.abs(mm) + rr) * wfin).sum() * mr.up(R + 8) / colw[j]))
        return out

    # choice of m_keep from a few sample columns
    est = np.zeros(mcut + 1)
    for j in sorted(set([0, 1, 2, N // 4, N // 2, N, N + 1])):
        est = np.maximum(est, order_norms(column(j), j))
    m_keep = mcut
    while m_keep > 1 and est[m_keep:].sum() * 10 <= keep_target:
        m_keep -= 1
    Wm = [np.zeros((R + 1, N + 2)) for _ in range(m_keep + 1)]
    Wr = [np.zeros((R + 1, N + 2)) for _ in range(m_keep + 1)]
    high = np.zeros(mcut + 1)
    for j in range(N + 2):
        C = column(j)
        assert C.n <= R
        for m in range(mcut + 1):
            if m > C.d or C.polys[m].length() == 0:
                continue
            mm, rr = _poly_to_mr(C.polys[m], C.n, R)
            if m <= m_keep:
                Wm[m][:, j] = mm
                Wr[m][:, j] = rr
            else:
                high[m] = mr.fmax(high[m], float(((np.abs(mm) + rr) * wfin).sum() * mr.up(R + 8) / colw[j]))
    extra = float(high.sum() * (1 + 64 * U))
    if log:
        log(f"    columns: m_keep={m_keep} of {mcut}, orders above bounded by {extra:.2e}")
    return Wm, Wr, extra
