"""Rigorous verification of one disc of the branch.

Input: an approximate branch on the disc |H - Hc| <= delta, H = Hc + delta*t,
    vbar(t) = sum_j vbar_j t^j   (even trigonometric polynomials of degree M),
    lambar(t) = sum_j lambar_j t^j,
and an approximate reciprocal gbar(t) of c(t) = lambar - 2 H vbar.  These are arbitrary
numerical data.  `verify_disc` computes upper bounds, valid for all complex t with
|t| <= 1, for the quantities of the Newton-Kantorovich argument of the paper:

  beta0  >= || A0 Phi(xbar) ||_{X x C},        A0 = diag(Lambda^{-1} M_gbar, 1)
  kappa  >= || (A0 DPhi(xbar))^{-1} ||_{B(X x C)}
  gamma  >= || A0 D^2 Phi ||

and returns radii r_min < r_max such that for every |t| <= 1 the system has exactly one
solution x with ||x - xbar(t)|| <= r_max, and this solution satisfies ||x - xbar(t)|| <= r_min.

Norms: ||g||_X = sum_k max(1,|k|) |g_k|, ||f||_Y = sum_k |f_k| (two-sided sums), and
||(g, mu)|| = ||g||_X + theta*|mu| on X x C.

Scalar quantities are computed in ball arithmetic (Arb).  The finite matrices are
handled in blocks.py in double precision with rigorous error bounds.
"""
import time
import numpy as np
from flint import arb, arb_poly, ctx

from .ft import FT
from .system import Sys, ell_coeffs
from . import mr, blocks


def _up(x):
    """An exact ball equal to an upper bound of the ball x."""
    return arb(x.upper())


def _sum_abs(coeffs):
    s = arb(0)
    for c in coeffs:
        s += abs(c)
    return s


def arb_max(xs):
    """An exact ball that is an upper bound for all the balls in xs (and for 0)."""
    best = arb(0)
    for x in xs:
        u = _up(x)
        if u.is_nan():                 # a comparison with NaN is false, so it would be dropped
            raise FloatingPointError("NaN in a maximum of bounds")
        if u > best:
            best = u
    return best


def _mr_rows(rows, width):
    m = np.zeros((len(rows), width))
    r = np.zeros((len(rows), width))
    for l, row in enumerate(rows):
        row = list(row)[:width]
        mm, rr = mr.from_arb(row)
        m[l, : len(row)] = mm
        r[l, : len(row)] = rr
    return m, r


def verify_disc(rows, lam, garr, Hc, delta, h, N, K=None, pR=4, theta=0.25, lcut=None, mcut=None,
                rem_target=1e-7, prec=128, backend="float", log=print):
    """Rigorous bounds for one disc.  See the module docstring.

    rows[j][k] (k = 0..M): coefficients of vbar_j;  lam[j]: coefficients of lambar;
    garr[j][k]: coefficients of gbar_j (doubles);  Hc, delta, h, theta: exact numbers.
    K: truncation of r (default N).  lcut, mcut: Taylor orders of Lhat and of W that are
    multiplied out in the finite block (default: chosen so that the rest is below rem_target).
    backend: "float" builds the matrices of the finite block in double precision (blocks.build_W),
    "columns" builds them column by column in ball arithmetic (blocks.build_W_columns).
    """
    out = {}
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
    assert K >= M and k0 >= 1 and 2 * h * k0 > 1, "need K >= M and N + 1 - M > 1/(2h)"
    R1 = N + K
    sys = Sys(h, K, R1 + 2 * M + 8)
    lamF = FT(0, [arb_poly([c]) for c in lam])
    HF = FT.affine(Hc, delta)
    Hmax = _up(abs(Hc) + abs(delta))
    ng = g.norm_Y()
    rtail = sys.rtail

    # --- residual -------------------------------------------------------------
    t0 = time.time()
    Fres = sys.F(vbar, lam, Hc, delta)
    el = ell_coeffs(vbar)
    beta_F = _up((g * Fres).norm_Y() + ng * rtail * vbar.norm_Y())
    beta_l = _up(_sum_abs([el[0] - 1] + el[1:]))
    beta0 = _up(beta_F + theta * beta_l)
    out.update(beta_F=beta_F, beta_l=beta_l, beta0=beta0)

    # --- scalar quantities of the tail estimate -------------------------------
    om = HF * vbar                               # omega = H(t) vbar(t)
    Dom = sys.D(om)
    c = lamF - om.scale(2)
    eps_g = (g * c - FT.const(1)).norm_Y()
    psi = g * (sys.r + Dom + om.kmul())
    npsi = _up(psi.norm_Y() + ng * rtail)
    tau = 2 * k0 * (-2 * h * k0).exp()           # >= sup_{k >= k0} k (1 - tanh(h k))
    lam_sup = _up(_sum_abs(lam))
    eps_tau = ng * tau * (lam_sup + 2 * om.norm_Y())
    eps = _up(eps_g + (npsi + 2 * theta + eps_tau) / (N + 1))
    gamma = _up(ng * arb_max([4 * Hmax, 1 / theta]))
    out.update(eps_g=eps_g, npsi=npsi, eps=eps, gamma=gamma, ng=ng, eps_tau=_up(eps_tau))
    log(f"  [{time.time() - t0:.0f}s] beta0={float(beta0):.3e} eps_g={float(eps_g):.3e} |g|={float(ng):.1f} "
        f"|psi|={float(npsi):.2f} eps={float(eps):.4f} gamma={float(gamma):.1f}")

    # --- norms of the Taylor coefficients of Lhat (for the pairs that are not multiplied out)
    nr_ = _up(sys.r.norm_Y() + rtail)
    omX = om.norm_X_by_order()                  # orders 0..p+1
    vX = vbar.norm_X_by_order()                 # orders 0..p
    gY = g.norm_Y_by_order()                    # orders 0..pg
    normL = []
    for l in range(p + 2):
        a = (abs(lam[l]) if l <= p else 0) + 4 * omX[l] + (nr_ if l == 0 else 0)
        bb = (vX[l] if l <= p else 0) / theta
        normL.append(arb_max([a, bb]))
    if lcut is None or mcut is None:
        # smallest cut-offs for which the part that is not multiplied out is below rem_target
        fl = [float(x) for x in normL]
        fg = [float(x) for x in gY]
        if lcut is None:
            lcut = p + 1
            while lcut > 0 and float(ng) * sum(fl[lcut:]) <= rem_target:
                lcut -= 1
        if mcut is None:
            mcut = pg + lcut
            while mcut > 0 and sum(fg[i] * fl[l] for i in range(pg + 1) for l in range(lcut + 1)
                                   if i + l >= mcut) <= rem_target:
                mcut -= 1
    out.update(lcut=lcut, mcut=mcut)
    rem = ng * rtail                            # the part of r that is not in the matrices
    for i in range(pg + 1):
        for l in range(p + 2):
            if l > lcut or i + l > mcut:
                rem += gY[i] * normL[l]
    rem = _up(rem)
    out.update(rem=rem)

    # --- finite block (double precision with error bounds) ---------------------
    t0 = time.time()
    om_mr = _mr_rows(om.even_rows(), M + 1)
    Dom_mr = _mr_rows(Dom.even_rows(), M + 1)
    lam_mr = mr.from_arb(lam + [arb(0)])
    b_rows = sys.D(vbar).even_rows() + [[arb(0)] * (M + 1)]
    b_mr = _mr_rows(b_rows, M + 1)
    d_mr = mr.from_arb(sys.d[: R1 + 1])
    r_mr = mr.from_arb(sys.r.even_rows()[0])
    thf = float(theta.mid())
    assert arb(thf) == theta
    remf = float(rem.upper()) * (1 + 2.0 ** -40)
    if backend == "columns":
        Wm, Wr, extra = blocks.build_W_columns(g, om, Dom, lam, sys, sys.D(vbar), N, R1 + g.n, lcut, mcut,
                                               thf, log=log)
        remf = (remf + extra) * (1 + 2.0 ** -40)
        out.update(extra=extra)
    else:
        Wm, Wr = blocks.build_W(om_mr, Dom_mr, lam_mr, d_mr, r_mr, b_mr, garr, N, R1, lcut, mcut, log=log)
    fb = blocks.finite_block_bounds(Wm, Wr, N, thf, pR, remf, log=log)
    del Wm, Wr
    log(f"  [{time.time() - t0:.0f}s] finite block done")
    z, nR, e21, n21R = (arb(float(fb[k])) for k in ("z", "nR", "e21", "n21R"))
    out.update(z=z, nR=nR, e21=e21, n21R=n21R, zs=fb["zs"])
    out["ok"] = False
    if not (z < 1):
        return out
    b = _up(nR / (1 - z))                              # sup_t ||What(t)^{-1}||
    e21p = _up(n21R + e21 * nR * z / (1 - z))          # sup_t ||W21(t) What(t)^{-1}||

    # --- block inverse -------------------------------------------------------
    sigma = _up(arb_max([arb(1), e21p]) * eps)
    out.update(b=b, e21p=e21p, sigma=sigma)
    if not (sigma < 1):
        return out
    k1 = b + (1 + b * eps) * e21p / (1 - sigma)
    k2 = (1 + b * eps) / (1 - sigma)
    kappa = arb_max([k1, k2])

    # --- Newton-Kantorovich ------------------------------------------------------
    hNK = _up(2 * kappa * kappa * beta0 * gamma)
    out.update(kappa=kappa, hNK=hNK)
    if not (hNK < 1):
        return out
    r_min = _up((1 - (1 - hNK).sqrt()) / (kappa * gamma))
    r_max = arb(((arb(1) / (kappa * gamma)) * arb("0.999")).lower())
    # c = lam - 2 H v does not vanish for the true solution if gbar*c is close to 1
    cdev = _up(eps_g + ng * (r_min / theta + 2 * Hmax * r_min))
    out.update(r_min=r_min, r_max=r_max, cdev=cdev, ok=bool(r_min < r_max) and bool(cdev < 1))
    log(f"  b={float(b):.2f} e21'={float(e21p):.4f} sigma={float(sigma):.4f} kappa={float(kappa):.2f} "
        f"hNK={float(hNK):.3e} r_min={float(r_min):.3e} r_max={float(r_max):.3e}")
    return out
