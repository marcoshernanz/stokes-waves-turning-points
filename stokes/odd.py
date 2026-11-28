"""The linearization on odd functions: rigorous bound for a bordered operator on a disc.

In the strip variable the linearization L of Babenko's equation at a wave w = H v o u_h^{-1},
restricted to odd functions k, becomes (g = k o u_h, om = H v)

    G_o g = lam Do g - r g - g D om - om Do g - Do(om g),

with D = |D| tanh(h|D|) and Do = |D| coth(h|D|):  G_o(k o u_h) = r (L k) o u_h.  Odd functions
are written in the basis 2 sin(jz), j >= 1; multiplied by i they have real antisymmetric Fourier
coefficients, which is how they are stored in FT objects.  The norms are
||g||_X = sum_j 2j |b_j| and ||f||_Y = sum_j 2 |b_j| for g = sum_j b_j 2 sin(jz).

For a disc of the chain with the approximate branch xbar(t) and the approximate reciprocal
gbar(t) of verify.py, `verify_odd` bounds the inverse of

    W_o(t) (g, mu) = ( Lambda^{-1}( gbar(t) Ghat_o(t) g ) + mu n,  ell_o(g) )

on X_o x C (norm ||g||_X + |mu|) for all |t| <= 1, where Ghat_o(t) is G_o at xbar(t), and n
(an odd trigonometric polynomial) and ell_o (a functional on the modes 1..M) are numerical data
computed here (see kernel_data).  If the bound kappa_o satisfies

    kappa_o coth(h) gamma r_min < 1

with gamma and r_min of verify.py, then W_o(t) with the true solution x(t) in place of xbar(t) is
invertible, so the kernel of G_o, and of L on odd functions, is at most one-dimensional for
every real height in the disc.  It is spanned by w', which is in the kernel by translation
invariance.
"""
import argparse
import json
import os
import time

import numpy as np
from flint import arb, arb_mat, arb_poly, ctx

from .ft import FT
from .system import Sys
from .cert import load_cert, cert_rows, tie, check_tie
from . import mr, blocks
from .mr import U, ETA
from .verify import _up, _sum_abs, arb_max, _mr_rows


def odd_matrices(v, lam, H, h, n):
    """Double precision matrices of G_o and of the multiplication by r in the basis
    2 sin(jz), j = 1..n (numerics only).  v: coefficients v_0, v_1, ... of the even function v."""
    L = 2 * n + 2
    om = np.zeros(L)
    m = min(len(v), L)
    om[:m] = H * np.asarray(v[:m], dtype=float)
    kk = np.arange(L)
    Dom = kk * np.tanh(h * kk) * om
    r = (-1.0) ** kk / np.cosh(h * kk)
    do = np.zeros(L)
    do[1:] = kk[1:] / np.tanh(h * kk[1:])
    k = np.arange(1, n + 1)[:, None]
    j = np.arange(1, n + 1)[None, :]
    a, s = np.abs(k - j), k + j
    G = -(r[a] - r[s]) - (Dom[a] - Dom[s]) - (do[k] + do[j]) * (om[a] - om[s])
    G[np.arange(n), np.arange(n)] += lam * do[1: n + 1]
    R = r[a] - r[s]
    return G, R


def kernel_vector(v0, lam0, H, h, M, prec=320):
    """A kernel vector of the M x M matrix of G_o in multiprecision arithmetic (numerics only):
    one step of inverse iteration.  v0, lam0, H, h: arb."""
    old = ctx.prec
    ctx.prec = prec
    try:
        L = 2 * M + 2
        om = [arb(0)] * L
        for i in range(min(len(v0), L)):
            om[i] = H * v0[i]
        th = [(h * k).tanh() for k in range(L)]
        Dom = [k * th[k] * om[k] for k in range(L)]
        r = [(-1) ** k / (h * k).cosh() for k in range(L)]
        do = [arb(0)] + [k / th[k] for k in range(1, L)]
        rows = []
        for k in range(1, M + 1):
            row = []
            for j in range(1, M + 1):
                a, s = abs(k - j), k + j
                e = -(r[a] - r[s]) - (Dom[a] - Dom[s]) - (do[k] + do[j]) * (om[a] - om[s])
                if k == j:
                    e += lam0 * do[k]
                row.append(arb(e.mid()))
            rows.append(row)
        b = arb_mat(M, 1, [arb((-1) ** j) / (j * j) for j in range(1, M + 1)])
        x = arb_mat(rows).solve(b, algorithm="approx")
        x = [x[i, 0].mid() for i in range(M)]
        top = max(abs(t) for t in x)
        return np.array([float((t / top).mid()) for t in x])
    finally:
        ctx.prec = old


def kernel_data(v0, lam0, H, h, M):
    """Numerical data for the bordering of G_o at the center (numerics only).
    v0, lam0, H, h: arb (midpoints), the coefficients of v and the parameters at the center.

    Returns (n, ell), sine coefficients 1..M.  With k a numerical kernel vector of G_o,
    ell_o(g) = sum_j 2j sign(k_j) b_j is a functional of norm one on X_o that does not vanish on
    k.  The column n has to lie outside the range of Lambda^{-1} gbar G_o.  Since
    G_o(f o u_h) = r (L f) o u_h with L symmetric, the functionals that vanish on the range of
    G_o are the multiples of the L^2 pairing with k, so those that vanish on the range of
    Lambda^{-1} gbar G_o are the multiples of the pairing with Lambda(q k), q = lam - 2 om being
    the reciprocal of gbar.  We take n = Lambda^{-1}(q k), normalized to ||n||_X = 1 up to
    rounding, whose pairing with Lambda(q k) is the squared L^2 norm of q k.  (The kernel vector
    itself is a bad choice: its pairing with Lambda(q k) changes sign along the branch.)

    Close to the highest wave q is small at the crest and G_o has further singular values of the
    order of the minimum of q.  When the second smallest singular value of the double precision
    matrix is below 1e-12 times the largest one, the singular vector of the smallest one is no
    longer the kernel, and k is computed in multiprecision arithmetic instead.
    """
    v0f = [float(x) for x in v0]
    lam0f, Hf, hf = float(lam0), float(H), float(h)
    G, _ = odd_matrices(v0f, lam0f, Hf, hf, M)
    _, sv, vt = np.linalg.svd(G)
    if sv[-2] >= 1e-12 * sv[0]:
        k = vt[-1]
    else:
        k = kernel_vector(v0, lam0, H, h, M)
    w = 2.0 * np.arange(1, M + 1)
    ell = w * np.where(k >= 0, 1.0, -1.0)
    q = np.zeros(2 * M + 2)
    m = min(len(v0f), 2 * M + 2)
    q[:m] = -2.0 * Hf * np.asarray(v0f[:m], dtype=float)
    q[0] += lam0f
    i = np.arange(1, M + 1)[:, None]
    j = np.arange(1, M + 1)[None, :]
    qk = (q[np.abs(i - j)] - q[i + j]) @ k
    n = qk / np.arange(1, M + 1)
    n = n / (w * np.abs(n)).sum()
    return n, ell


def mult_matrix_odd(f, nrow, ncol):
    """Matrix of g -> f*g for even f in sine coordinates (rows 0..nrow, columns 0..ncol; the index 0
    is a dummy with zero entries), with an entrywise error bound.  f: exact doubles."""
    fe = np.zeros(nrow + ncol + 2)
    m = min(len(f), nrow + ncol + 2)
    fe[:m] = f[:m]
    k = np.arange(nrow + 1)[:, None]
    j = np.arange(ncol + 1)[None, :]
    M = fe[np.abs(k - j)] - fe[k + j]
    R = U * np.abs(M)
    return M, R


def L_matrix_odd(om, Dom, lam, d, r, N, R1):
    """Enclosure of one Taylor coefficient of Ghat_o in sine coordinates: rows 0..R1, columns
    0..N (index 0 is a dummy).  om, Dom: (mid, rad) arrays of this Taylor coefficient of omega and
    D omega;  lam: (mid, rad);  d: (mid, rad) arrays of k coth(hk) (0 for k = 0);  r: (mid, rad)
    arrays of r_k for the coefficient of t^0 and None otherwise."""
    nr = R1 + 1
    L = nr + N + 2
    ext = blocks._ext
    om_m, om_r = ext(om[0], L), ext(om[1], L)
    Do_m, Do_r = ext(Dom[0], L), ext(Dom[1], L)
    d_m, d_r = d
    ki = np.arange(nr)[:, None]
    ji = np.arange(N + 1)[None, :]
    a = np.abs(ki - ji)
    s = ki + ji
    S1 = Do_m[a] - Do_m[s]
    R1_ = Do_r[a] + Do_r[s]
    S2 = om_m[a] - om_m[s]
    R2 = om_r[a] + om_r[s] + U * np.abs(S2)
    dd = d_m[:nr][:, None] + d_m[: N + 1][None, :]
    Rd = d_r[:nr][:, None] + d_r[: N + 1][None, :] + U * np.abs(dd)
    P = dd * S2
    RP = np.abs(dd) * R2 + Rd * (np.abs(S2) + R2)
    inner = -(S1 + P)
    rad = R1_ + RP + 4 * U * (np.abs(S1) + np.abs(P))
    if r is not None:
        r_m, r_r = ext(r[0], L), ext(r[1], L)
        T = r_m[a] - r_m[s]
        RT = r_r[a] + r_r[s]
        old = inner
        inner = old - T
        # as in blocks.L_matrix: the rounding error u |T| of the sum T is part of the last term
        rad = rad + RT + 4 * U * (np.abs(old) + np.abs(T))
    idx = np.arange(N + 1)
    lj = lam[0] * d_m[: N + 1]
    old = inner[idx, idx].copy()
    inner[idx, idx] = old + lj
    rad[idx, idx] += abs(lam[0]) * d_r[: N + 1] + lam[1] * (np.abs(d_m[: N + 1]) + d_r[: N + 1]) \
        + 4 * U * (np.abs(old) + np.abs(lj))
    rad = rad * (1 + 32 * U) + ETA
    return inner, rad


def build_W_odd(om, Dom, lam, d, r, garr, N, R1, lcut, mcut):
    """Enclosures of the Taylor coefficients (orders 0..mcut) of the columns j = 1..N of
    Lambda^{-1} M_gbar Ghat_o, for the pairs (i, l) of orders with l <= lcut and i + l <= mcut.
    Rows 0..R (row 0 is zero), columns 1..N."""
    Dg = len(garr[0]) - 1
    R = R1 + Dg
    Wm = [np.zeros((R + 1, N + 1)) for _ in range(mcut + 1)]
    Wr = [np.zeros((R + 1, N + 1)) for _ in range(mcut + 1)]
    Ls = []
    for l in range(min(lcut, mcut) + 1):
        Ls.append(L_matrix_odd((om[0][l], om[1][l]), (Dom[0][l], Dom[1][l]), (lam[0][l], lam[1][l]), d,
                               r if l == 0 else None, N, R1))
    for i in range(len(garr)):
        if i > mcut:
            break
        G_m, G_r = mult_matrix_odd(garr[i], R, R1)
        for l in range(len(Ls)):
            if i + l > mcut:
                break
            C_m, C_r = mr.matmul(G_m, G_r, Ls[l][0], Ls[l][1])
            Wm[i + l], Wr[i + l] = mr.add(Wm[i + l], Wr[i + l], C_m, C_r)
        del G_m, G_r
    lamw = np.maximum(np.arange(R + 1), 1).astype(float)[:, None]
    for m in range(mcut + 1):
        A = Wm[m] / lamw
        Ar = (Wr[m] / lamw + U * np.abs(A)) * (1 + 8 * U) + ETA
        Wm[m], Wr[m] = A[:, 1:], Ar[:, 1:]
    return Wm, Wr


def build_W_columns_odd(g, om, Dom, lam, sys, do, N, R, lcut, mcut, keep_target=1e-9, log=None):
    """The same enclosures as build_W_odd, computed column by column in ball arithmetic.

    Column j of M_gbar Ghat_o(t) is gbar * T_j with
        T_j = (lambar do_j - r_K - D om - do_j om) s_j - Do(om s_j),    s_j = e^{ijz} - e^{-ijz}.
    The Taylor orders m <= m_keep are returned as midpoint-radius matrices; the orders
    m_keep < m <= mcut are bounded in operator norm, and the sum of these bounds is `extra`.
    """
    lamF = FT(0, [arb_poly([c]) for c in lam])
    base = -(sys.r + Dom)
    omt = om.trunc_t(lcut)

    def column(j):
        E = FT(j, [arb_poly([-1] + [0] * (2 * j - 1) + [1])])
        br = (base + lamF.scale(do[j]) - om.scale(do[j])).trunc_t(lcut)
        T = br * E - (omt * E).mul_symbol(do)
        return g.mul_trunc(T, mcut)

    wfin = np.concatenate([[1.0], 2.0 * np.arange(1, R + 1)])

    def order_norms(C, j):
        out = []
        for m in range(mcut + 1):
            if m > C.d or C.polys[m].length() == 0:
                out.append(0.0)
                continue
            mm, rr = blocks._poly_to_mr(C.polys[m], C.n, R)
            out.append(float(((np.abs(mm) + rr) * wfin).sum() * mr.up(R + 8) / (2.0 * j)))
        return out

    est = np.zeros(mcut + 1)
    for j in sorted(set([1, 2, 3, max(1, N // 4), max(1, N // 2), N])):
        est = np.maximum(est, order_norms(column(j), j))
    m_keep = mcut
    while m_keep > 1 and est[m_keep:].sum() * 10 <= keep_target:
        m_keep -= 1
    Wm = [np.zeros((R + 1, N)) for _ in range(m_keep + 1)]
    Wr = [np.zeros((R + 1, N)) for _ in range(m_keep + 1)]
    high = np.zeros(mcut + 1)
    for j in range(1, N + 1):
        C = column(j)
        assert C.n <= R
        for m in range(mcut + 1):
            if m > C.d or C.polys[m].length() == 0:
                continue
            mm, rr = blocks._poly_to_mr(C.polys[m], C.n, R)
            if m <= m_keep:
                Wm[m][:, j - 1] = mm
                Wr[m][:, j - 1] = rr
            else:
                high[m] = mr.fmax(high[m], float(((np.abs(mm) + rr) * wfin).sum() * mr.up(R + 8) / (2.0 * j)))
    extra = float(high.sum() * (1 + 64 * U))
    if log:
        log(f"    columns: m_keep={m_keep} of {mcut}, orders above bounded by {extra:.2e}")
    return Wm, Wr, extra


def verify_odd(rows, lam, garr, Hc, delta, h, N, r_min, K=None, pR=4, theta=0.25, rem_target=1e-7,
               prec=128, backend="float", log=print):
    """Bound for the inverse of W_o(t), |t| <= 1 (see the module docstring).

    rows, lam, garr, Hc, delta, h, theta: the data of the disc as in verify.verify_disc;
    r_min: the radius of verify_disc (an upper bound).  Returns a dictionary with kappa_o and
    `ok`, which is True if kappa_o coth(h) gamma r_min < 1.
    """
    out = {"ok": False}
    ctx.prec = prec
    Hc, delta, h, theta = arb(Hc), arb(delta), arb(h), arb(theta)
    vbar = FT.from_even([[arb(x) for x in r] for r in rows])
    lam = [arb(x) for x in lam]
    garr = [np.asarray(r, dtype=float) for r in garr]
    g = FT.from_even([[arb(float(x)) for x in r] for r in garr])
    M, p, pg = vbar.n, vbar.d, g.d
    if K is None:
        K = N
    k0 = N + 1 - M
    assert K >= M and k0 >= 1
    R1 = N + K
    sys = Sys(h, K, R1 + 2 * M + 8)
    nmax = R1 + 2 * M + 8
    do = [arb(0)] + [k / (h * k).tanh() for k in range(1, nmax + 1)]       # k coth(hk)
    ch = _up(1 / h.tanh())                                                   # coth(h) >= coth(hk)
    lamF = FT(0, [arb_poly([c]) for c in lam])
    HF = FT.affine(Hc, delta)
    Hmax = _up(abs(Hc) + abs(delta))
    ng = g.norm_Y()
    rtail = sys.rtail

    # --- tail estimate ---------------------------------------------------------
    om = HF * vbar
    Dom = sys.D(om)
    c = lamF - om.scale(2)
    eps_g = (g * c - FT.const(1)).norm_Y()
    psi = g * (sys.r + Dom + om.kmul())
    npsi = _up(psi.norm_Y() + ng * rtail)
    tau = 2 * k0 / ((2 * h * k0).exp() - 1)          # >= sup_{k >= k0} k (coth(hk) - 1)
    lam_sup = _up(_sum_abs(lam))
    eps = _up(eps_g + (npsi + ng * tau * (lam_sup + 2 * om.norm_Y())) / (N + 1))
    gamma = _up(ng * arb_max([4 * Hmax, 1 / theta]))
    out.update(eps_g=eps_g, eps=eps, ng=ng)

    # --- Taylor pairs that are not multiplied out ---------------------------------
    nr_ = _up(sys.r.norm_Y() + rtail)
    omX = om.norm_X_by_order()
    gY = g.norm_Y_by_order()
    normL = []
    for l in range(p + 2):
        a = ch * ((abs(lam[l]) if l <= p else 0) + 4 * omX[l]) + (nr_ if l == 0 else 0)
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
    rem = ng * rtail
    for i in range(pg + 1):
        for l in range(p + 2):
            if l > lcut or i + l > mcut:
                rem += gY[i] * normL[l]
    rem = _up(rem)
    out.update(lcut=lcut, mcut=mcut, rem=rem)

    # --- numerical kernel and functional -------------------------------------------
    v0 = [arb(x.mid()) for x in vbar.even_rows()[0]]
    nvec, ellv = kernel_data(v0, arb(lam[0].mid()), Hc, h, M)
    ell = np.zeros(N)
    ell[:M] = ellv

    # --- finite block ------------------------------------------------------------
    t0 = time.time()
    remf = float(rem.upper()) * (1 + 2.0 ** -40)
    if backend == "columns":
        Wm, Wr, extra = build_W_columns_odd(g, om, Dom, lam, sys, do, N, R1 + g.n, lcut, mcut, log=log)
        remf = (remf + extra) * (1 + 2.0 ** -40)
    else:
        om_mr = _mr_rows(om.even_rows(), M + 1)
        Dom_mr = _mr_rows(Dom.even_rows(), M + 1)
        lam_mr = mr.from_arb(lam + [arb(0)])
        d_mr = mr.from_arb(do[: R1 + 1])
        r_mr = mr.from_arb(sys.r.even_rows()[0])
        Wm, Wr = build_W_odd(om_mr, Dom_mr, lam_mr, d_mr, r_mr, garr, N, R1, lcut, mcut)
    # the column of mu: the vector n at order 0 (exact), nothing at the other orders
    for m in range(len(Wm)):
        col = np.zeros((Wm[m].shape[0], 1))
        if m == 0:
            col[1: M + 1, 0] = nvec
        Wm[m] = np.hstack([Wm[m], col])
        Wr[m] = np.hstack([Wr[m], np.zeros_like(col)])
    fb = blocks.finite_block_bounds(Wm, Wr, N, 1.0, pR, remf, log=log, first=1, ell=ell)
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
    # the operator at the true solution differs from the one at xbar by at most coth(h) gamma r_min
    pert = _up(kappa * ch * gamma * arb(r_min))
    out.update(kappa=kappa, pert=pert, ok=bool(pert < 1))
    log(f"  odd: b={float(b):.2f} e21'={float(e21p):.4f} sigma={float(sigma):.4f} kappa={float(kappa):.2f} "
        f"pert={float(pert):.3e}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("certdir")
    ap.add_argument("boundsdir", help="directory with disc_XXXX.json of verify_chain; odd_XXXX.json is written here")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=10 ** 9)
    ap.add_argument("--pR", type=int, default=5)
    ap.add_argument("--backend", default="auto", choices=["auto", "float", "columns"])
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    names = sorted(f for f in os.listdir(a.boundsdir) if f.startswith("disc_") and f.endswith(".json"))
    for name in names:
        i = int(name[5:9])
        if i % a.of != a.part or not (a.first <= i <= a.last):
            continue
        target = os.path.join(a.boundsdir, "odd_" + name[5:])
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
        out = verify_odd(rows, lam, c["g"], c["Hc"], c["delta"], c["h"], bd["N"], bd["r_min"], pR=a.pR,
                         theta=c["theta"], prec=bd["prec"], backend=backend, log=lambda s: None)
        res = dict(index=i, Hc=bd["Hc"], delta=bd["delta"], N=bd["N"], r_min=bd["r_min"], lam=bd["lam"],
                   backend=backend, matmul=mr.kernel_id(), ok=bool(out["ok"]),
                   seconds=round(time.time() - t0, 1))
        res.update(tie(c, os.path.join(a.boundsdir, name)))
        for key in ("eps_g", "eps", "rem", "z", "nR", "b", "e21p", "sigma", "kappa", "pert"):
            if key in out:
                res[key] = float(arb(out[key]).upper()) * (1 + 2.0 ** -40) + 1e-320
        tmp = target + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, indent=0)
        os.replace(tmp, target)
        print(f"disc {i}: ok={res['ok']} z={res.get('z', float('nan')):.2e} b={res.get('b', float('nan')):.1f} "
              f"kappa={res.get('kappa', float('nan')):.1f} pert={res.get('pert', float('nan')):.2e} "
              f"[{res['seconds']}s]", flush=True)


if __name__ == "__main__":
    main()
