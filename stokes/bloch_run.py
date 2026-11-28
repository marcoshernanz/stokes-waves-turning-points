"""Instability of the waves below the first period doubling point, for Bloch perturbations.

Uses a verified chain in the variable u itself (strip depth h = infinity, see chain.py and
verify_chain.py) and the bounds of bloch.py.

    small   the four eigenvalues near zero on a disc |H| <= rho around H = 0, with mu = m H: an
            enclosure of the 4 x 4 matrix Lam(H) and the sign of the discriminant of its
            characteristic polynomial for 0 < H <= rho (with the exact coefficients of bloch_exact.py)
    cover   a two-dimensional invariant subspace with a pair of complex conjugate eigenvalues on
            intervals of heights that cover [from, to], with a constant mu on each interval
    chain   checks that the verified discs of the chains carry one curve that starts at H = 0
    check   reads the results and checks that the intervals cover the range

Results are written as JSON (one file for `small`, one line per interval for `cover`).  All numbers
that enter the statements are upper or lower bounds as indicated by their names.
"""
import argparse
import json
import math
import os
import time
from fractions import Fraction as Fr

import numpy as np
import scipy.linalg as sla
from flint import arb, arb_poly, ctx

from .cert import load_cert, file_sha256, check_tie, code_stamp
from . import bloch, bloch_num as bn, bloch_exact as bx, mr


def _hi(x):
    return float(arb(x).upper()) * (1 + 2.0 ** -40) + 1e-320


def _lo(x):
    v = float(arb(x).lower())
    return v * (1 - 2.0 ** -40) if v > 0 else v * (1 + 2.0 ** -40) - 1e-320


def load_chain(certdir, bounddir):
    out = []
    for name in sorted(os.listdir(bounddir)):
        if not (name.startswith("disc_") and name.endswith(".json")):
            continue
        b = json.load(open(os.path.join(bounddir, name)))
        if not b["ok"]:
            continue
        c = load_cert(os.path.join(certdir, name + ".gz"))
        check_tie(b, c["sha256"], what=name)
        c["disc_sha256"] = file_sha256(os.path.join(bounddir, name))
        assert float.fromhex(b["Hc"]) == c["Hc"] and float.fromhex(b["delta"]) == c["delta"]
        assert math.isinf(c["h"]), "the chain must be in the variable u (h = inf)"
        out.append((c, b))
    return out


def pick_disc(chain, lo, hi):
    """The disc of the chain that contains [lo, hi] with the largest margin."""
    best, bm = None, 0.0
    for c, b in chain:
        m = 1.0 - max(abs(lo - c["Hc"]), abs(hi - c["Hc"])) / c["delta"]
        if m > bm:
            best, bm = (c, b), m
    return best


# ----------------------------------------------------------------------------
# numerics at the center
# ----------------------------------------------------------------------------

def eig_near(A, B, sigma0, iters=12):
    """Eigenpair of A x = sigma B x near the complex number sigma0 (inverse iteration)."""
    lu = sla.lu_factor(A - sigma0 * B)
    rng = np.random.default_rng(1)
    x = rng.standard_normal(A.shape[0]) + 1j * rng.standard_normal(A.shape[0])
    sig = sigma0
    for _ in range(iters):
        y = sla.lu_solve(lu, B @ x)
        x = y / np.linalg.norm(y)
        Bx = B @ x
        sig = np.vdot(Bx, A @ x) / np.vdot(Bx, Bx)
    return sig, x


def center_pair(om0, lam0, mu, N, guess=None):
    """The unstable eigenvalue (Im sigma < 0) and its eigenvector at the center, on the modes |n| <= N."""
    A, B = bn.pencil(om0, lam0, mu, N)
    if guess is not None:
        sig, z = eig_near(A, B, guess)
        if abs(sig - guess) < 0.3 * abs(guess.imag) + 1e-3 and sig.imag < 0:
            res = np.linalg.norm(A @ z - sig * (B @ z)) / np.linalg.norm(A @ z)
            if res < 1e-9:
                return sig, z
    sig, Z = bn.spectrum(om0, lam0, mu, N, vectors=True)
    j = np.argmin(sig.imag)
    return sig[j], Z[:, j]


def mu_table(H):
    """A Bloch exponent inside the unstable band at the height H (a multiple of 1/64)."""
    pts = [(0.0, 0.0), (0.1, 0.09), (0.2, 0.17), (0.3, 0.24), (0.4, 0.32), (0.5, 0.38), (0.6, 0.47),
           (0.64, 0.47), (0.66, 0.44), (0.70, 0.40), (0.72, 0.36), (0.74, 0.32), (0.76, 0.28),
           (0.78, 0.22), (0.80, 0.16), (0.82, 0.12), (0.9, 0.12)]
    xs, ys = zip(*pts)
    return max(1, round(64 * float(np.interp(H, xs, ys)))) / 64.0


# ----------------------------------------------------------------------------
# sign of the discriminant
# ----------------------------------------------------------------------------

def _horner(coeffs, t):
    acc = arb(0)
    for c in reversed(coeffs):
        acc = acc * t + c
    return acc


def disc2_upper(Lam, r, pieces=32, depth=8):
    """Upper bound for (L11 - L22)^2 + 4 L12 L21 over real t in [-1, 1], for every real matrix L(t)
    whose entries are within r of the polynomials Lam[i][j]."""
    err = arb(0, 1) * arb(r)

    def val(a, b):
        t = arb((a + b) / 2) + arb(0, 1) * arb((b - a) / 2)
        L = [[_horner(Lam[i][j], t) + err for j in range(2)] for i in range(2)]
        d = L[0][0] - L[1][1]
        return float((d * d + 4 * L[0][1] * L[1][0]).upper())

    def rec(a, b, lev):
        u = val(a, b)
        if u < 0 or lev == 0:
            return u
        m = (a + b) / 2
        return mr.fmax(rec(a, m, lev - 1), rec(m, b, lev - 1))

    best = -math.inf
    for q in range(pieces):
        best = mr.fmax(best, rec(-1 + 2 * q / pieces, -1 + 2 * (q + 1) / pieces, depth))
    return best


class Dual:
    """a + da eps with eps^2 = 0, over a commutative ring (balls or polynomials with ball coefficients)."""
    __slots__ = ("a", "da")

    def __init__(self, a, da):
        self.a, self.da = a, da


def _dmul(x, y):
    return Dual(x.a * y.a, x.a * y.da + x.da * y.a)


def _dadd(x, y):
    return Dual(x.a + y.a, x.da + y.da)


def _dscale(x, s):
    return Dual(x.a * s, x.da * s)


def _l1(P):
    s = arb(0)
    for c in P.coeffs():
        s += abs(c)
    return arb(s.upper())


def charpoly4(L):
    """Coefficients (b, c, d, e) of det(x - L) for a 4 x 4 matrix of arb_poly (Faddeev-LeVerrier)."""
    n = 4
    zero, one = arb_poly([]), arb_poly([1])
    Mk = [[one if i == j else zero for j in range(n)] for i in range(n)]
    out = []
    for k in range(1, n + 1):
        AM = [[sum((L[i][l] * Mk[l][j] for l in range(n)), zero) for j in range(n)] for i in range(n)]
        tr = sum((AM[i][i] for i in range(n)), zero)
        ck = tr * (arb(-1) / k)
        out.append(ck)
        Mk = [[AM[i][j] + ck if i == j else AM[i][j] for j in range(n)] for i in range(n)]
    return out


def small_sign(Lam, r, order=9, prec=512, log=print):
    """Sign of the discriminant of the characteristic polynomial of Lam(t) for real 0 < t <= 1.

    Lam[i][j]: coefficients (balls) of the polynomial entries of the approximate 4 x 4 matrix;
    r: bound for the sum over i, j of |Lam_ij(t) - Lambar_ij(t)| for |t| <= 1, where Lam(t) is analytic
    in the disc.  It is assumed (and proved by bloch_exact.py) that the Taylor coefficients of the
    discriminant of Lam(t) at t = 0 vanish up to the order `order` - 1.  Returns a dict; if ok, then
    discriminant(t) <= t^order * upper < 0 for 0 < t <= 1.
    """
    old = ctx.prec
    ctx.prec = prec
    try:
        r = arb(r)
        L = [[arb_poly([arb(c) for c in Lam[i][j]]) for j in range(4)] for i in range(4)]
        cs = charpoly4(L)
        P = bx.quartic_disc(*cs, lambda x, y: x * y, lambda x, y: x + y, lambda x, s: x * s)
        # perturbation of the coefficients: |det(A + E) - det A| <= sum_s r^s rhoA^(k-s) for a k x k
        # matrix whose rows have l^1 norms <= rhoA (A) and whose perturbation has total l^1 norm r
        # The conversion to a double rounds to nearest, and the factor 1 + 2^-40 makes up for it.
        rows = [sum((_l1(L[i][j]) for j in range(4)), arb(0)) for i in range(4)]
        rhoA = arb(mr.fmax(*(float(s.upper()) for s in rows))) * (1 + arb(2) ** -40)

        def ddet(k):
            return sum((r ** s * rhoA ** (k - s) for s in range(1, k + 1)), arb(0))

        dl = [ddet(1), 6 * ddet(2), 4 * ddet(3), ddet(4)]
        dl = [arb(x.upper()) for x in dl]
        # first order: sup over the disc of the partial derivatives at the approximate coefficients
        first = arb(0)
        grads = []
        zero = arb_poly([])
        one = arb_poly([1])
        for k in range(4):
            args = [Dual(cs[q], one if q == k else zero) for q in range(4)]
            g = bx.quartic_disc(*args, _dmul, _dadd, _dscale).da
            G = _l1(g)
            grads.append(G)
            first += G * dl[k]
        # second order: majorant of the discriminant as a polynomial in (b, c, d, e)
        X = [_l1(c) for c in cs]

        def maj(xs, k=None):
            args = [Dual(xs[q], arb(1) if q == k else arb(0)) for q in range(4)]
            return bx.quartic_disc(*args, _dmul, _dadd, _dscale, majorant=True)

        m0 = maj(X).a
        m1 = maj([X[q] + dl[q] for q in range(4)]).a
        second = m1 - m0
        for k in range(4):
            second -= maj(X, k).da * dl[k]
        err = arb((first + second).upper())
        pc = P.coeffs()
        low = sum((abs(c) for c in pc[:order]), arb(0))
        E = arb((err + low).upper())
        Q = pc[order:]

        def val(a, b):
            t = arb((a + b) / 2) + arb(0, 1) * arb((b - a) / 2)
            return float((_horner(Q, t) + E).upper())

        def rec(a, b, lev):
            u = val(a, b)
            if u < 0 or lev == 0:
                return u
            m = (a + b) / 2
            return mr.fmax(rec(a, m, lev - 1), rec(m, b, lev - 1))

        upper = mr.fmax(*(rec(q / 16, (q + 1) / 16, 10) for q in range(16)))
        out = dict(ok=bool(upper < 0), upper=upper, lead=float(Q[0].mid()), err=_hi(err), low=_hi(low),
                   grads=[_hi(g) for g in grads], dcoef=[_hi(x) for x in dl], second=_hi(second),
                   rhoA=_hi(rhoA))
        log(f"  discriminant: leading coefficient {out['lead']:.6e}, error {out['err']:.2e} + {out['low']:.2e}, "
            f"upper bound of D(t)/t^{order} on (0,1]: {upper:.3e}")
        return out
    finally:
        ctx.prec = old


# ----------------------------------------------------------------------------
# runs
# ----------------------------------------------------------------------------

def run_small(chain, rho, m, N, pe, mcut=5, pR=3, log=print):
    c, b = chain[0]
    assert c["Hc"] == 0.0
    ctx.prec = 256
    r_min = float.fromhex(b["r_min"]) if isinstance(b["r_min"], str) else b["r_min"]
    W = bloch.wave_on_part(c, r_min, 0, arb(rho) / arb(c["delta"]), tolM=1e-30)
    n1 = 2 * N + 1
    pinned = [("k", 0), ("p", 0), ("k", 1), ("k", -1)]
    V0 = np.zeros((2 * n1, 4))
    for j, P in enumerate(pinned):
        V0[bloch._slot(P, N), j] = 1.0
    Lam0 = np.zeros((4, 4))
    Lam0[1, 0] = 1.0
    mu1 = float(m) * rho
    assert arb(mu1) == arb(float(m)) * arb(rho), "choose rho and m such that m * rho is a double"
    t0 = time.time()
    Vk, Vp, Lam = bloch.taylor_subspace(W["vrows"], W["lam"], W["Hc"], W["delta"], 0.0, mu1, N, pe, V0, Lam0,
                                        pinned)
    log(f"  Taylor polynomial of the subspace: degree {pe}, {time.time() - t0:.0f}s, wave modes {W['M']}")
    # the coefficient of t^0 is the exact subspace at H = 0: unit vectors and the nilpotent block
    assert all(Lam[i][j][0] == (1 if (i, j) == (1, 0) else 0) for i in range(4) for j in range(4))
    for j, P in enumerate(pinned):
        s = bloch._slot(P, N)
        col0 = list(Vk[j][0]) + list(Vp[j][0])
        assert all(col0[q] == (1 if q == s else 0) for q in range(2 * n1)), "V(0) is not the exact subspace"
    out = bloch.verify_subspace(W["vrows"], W["lam"], W["garr"], W["Hc"], W["delta"], W["e_v"], W["e_lam"],
                                0.0, mu1, Vk, Vp, Lam, pinned, N, pR=pR, mcut=mcut, prec=256, log=log)
    res = dict(kind="small", rho=rho, m=float(m), N=N, pe=pe, ok=bool(out["ok"]), disc=c["index"],
               matmul=mr.kernel_id(), cert_sha256=c["sha256"], disc_sha256=c["disc_sha256"], **code_stamp(),
               Lam=[[[str(x) for x in Lam[i][j]] for j in range(4)] for i in range(4)])
    for key in ("beta", "eps", "eta", "gamma", "z", "nR", "kappa", "hNK", "r"):
        if key in out:
            res[key] = _hi(out[key])
    if "r_max" in out:
        res["r_max"] = _lo(out["r_max"])
    if not out["ok"]:
        return res
    # exact coefficients of the discriminant at H = 0
    D, _, LamX = bx.discriminant_series(9, Fr(m))
    assert all(x == 0 for x in D[:9]) and D[9] < 0
    res["D9"] = str(D[9])
    # the numerical Taylor coefficients agree with the exact ones (a check of the programs only)
    dev = 0.0
    for i in range(4):
        for j in range(4):
            for q in range(min(9, pe) + 1):
                ex = float(LamX[i][j][q]) * rho ** q
                dev = max(dev, abs(float(Lam[i][j][q].mid()) - ex))
    res["taylor_dev"] = dev
    sg = small_sign(Lam, out["r"], log=log)
    res["sign"] = sg
    res["ok"] = bool(sg["ok"])
    return res


def run_part(chain, xc, rad, mu, guess=None, pe=8, mcut=4, pR=2, eps_target=0.2, tolV=1e-11, log=print):
    """One interval [xc - rad, xc + rad] with the constant Bloch exponent mu."""
    ctx.prec = 192
    pd = pick_disc(chain, xc - rad, xc + rad)
    if pd is None:
        return dict(ok=False, reason="no disc")
    c, b = pd
    r_min = float.fromhex(b["r_min"]) if isinstance(b["r_min"], str) else b["r_min"]
    t0 = (arb(xc) - arb(c["Hc"])) / arb(c["delta"])
    rho = arb(rad) / arb(c["delta"])
    W = bloch.wave_on_part(c, r_min, t0, rho, tolT=1e-13, tolM=1e-13)
    om0 = np.array([float((W["Hc"] * x).mid()) for x in W["vrows"][0]])
    lam0 = float(W["lam"][0].mid())
    Nn = max(40, int(1.2 * W["M"]) + 16)
    while True:
        sig, z = center_pair(om0, lam0, mu, Nn, guess)
        n1 = 2 * Nn + 1
        wv = bn.weights(Nn) * np.abs(z)
        tot = wv.sum()
        nn = np.abs(np.arange(-Nn, Nn + 1))
        nn2 = np.concatenate([nn, nn])
        NV = Nn
        while NV > 12 and wv[nn2 >= NV].sum() < tolV * tot:
            NV -= 1
        if NV < 0.85 * Nn or Nn >= 900:
            break
        Nn = int(1.4 * Nn)
    if not (sig.imag < -1e-6):
        return dict(ok=False, reason="no unstable eigenvalue at the center", sigma=[sig.real, sig.imag])
    keep = np.concatenate([np.arange(Nn - NV, Nn + NV + 1), n1 + np.arange(Nn - NV, Nn + NV + 1)])
    zt = z[keep]
    V0, P = bn.real_subspace(zt)
    m1 = 2 * NV + 1
    pinned = [("k" if p < m1 else "p", (p if p < m1 else p - m1) - NV) for p in P]
    A, B = bn.pencil(om0, lam0, mu, NV)
    Lam0 = np.linalg.lstsq(B @ V0, A @ V0, rcond=None)[0]
    t1 = time.time()
    Vk, Vp, Lam = bloch.taylor_subspace(W["vrows"], W["lam"], W["Hc"], W["delta"], mu, 0.0, NV, pe, V0, Lam0,
                                        pinned)
    log(f"  H in [{xc - rad:.6f}, {xc + rad:.6f}] disc {c['index']} mu={mu} sigma={sig:.6f} wave modes {W['M']} "
        f"degree {len(W['vrows']) - 1} NV={NV} pinned={pinned} [{time.time() - t1:.0f}s]")
    out = bloch.verify_subspace(W["vrows"], W["lam"], W["garr"], W["Hc"], W["delta"], W["e_v"], W["e_lam"],
                                mu, 0.0, Vk, Vp, Lam, pinned, None, pR=pR, mcut=mcut, eps_target=eps_target,
                                log=log)
    res = dict(kind="pair", xc=float(xc).hex(), rad=float(rad).hex(), lo=xc - rad, hi=xc + rad, mu=mu,
               disc=c["index"], M=c["M"], NV=NV, N=out.get("N"), pe=pe, ok=bool(out["ok"]), sigma=[sig.real, sig.imag],
               pinned=[[p[0], p[1]] for p in pinned], matmul=mr.kernel_id(),
               cert_sha256=c["sha256"], disc_sha256=c["disc_sha256"], **code_stamp())
    for key in ("beta", "eps", "eta", "gamma", "z", "nR", "kappa", "hNK", "r"):
        if key in out:
            res[key] = _hi(out[key])
    if not out["ok"]:
        return res
    up = disc2_upper(Lam, out["r"])
    res["disc_upper"] = up
    res["ok"] = bool(up < 0)
    if res["ok"]:
        lam_lo = _lo(sum((-abs(x) for x in W["lam"][1:]), W["lam"][0]) - W["e_lam"])
        res["growth_lower"] = math.sqrt(mr.fmax(lam_lo, 0.0)) * math.sqrt(-up) / 2 * (1 - 1e-12)
        res["Lam"] = [[[str(x) for x in Lam[i][j]] for j in range(2)] for i in range(2)]
    return res


def redo(chain, name, infile, outfile, count=None, log=print, **kw):
    """Verify again the intervals of an earlier covering run, with the same centers, radii, exponents
    and first guesses, and append the results to outfile.  Intervals already in outfile are skipped.
    At most `count` intervals are treated in one call."""
    old = sorted((d for d in map(json.loads, open(infile)) if d.get("ok")), key=lambda d: d["lo"])
    have = set()
    if os.path.exists(outfile):
        have = set((d["xc"], d["rad"]) for d in map(json.loads, open(outfile)))
    failed = 0
    for d in old:
        if (d["xc"], d["rad"]) in have:
            continue
        if count is not None and count <= 0:
            log("stopped by --count; run again to continue")
            return
        if count is not None:
            count -= 1
        xc, rad = float.fromhex(d["xc"]), float.fromhex(d["rad"])
        t0 = time.time()
        res = run_part(chain, xc, rad, d["mu"], guess=complex(*d["sigma"]), pe=d["pe"], log=log, **kw)
        res["seconds"] = round(time.time() - t0, 1)
        res["chain"] = name
        if res["ok"]:
            with open(outfile, "a") as f:
                f.write(json.dumps(res) + "\n")
            log(f"ok   [{res['lo']:.6f}, {res['hi']:.6f}] mu={res['mu']} N={res['N']} kappa={res['kappa']:.1f} "
                f"r={res['r']:.2e} growth >= {res['growth_lower']:.5f} (before {d['growth_lower']:.5f}) "
                f"[{res['seconds']}s]")
        else:
            failed += 1
            log(f"fail [{xc - rad:.6f}, {xc + rad:.6f}] {res.get('reason', '')} "
                f"{ {k: res[k] for k in ('z', 'kappa', 'hNK', 'beta', 'eps') if k in res} } [{res['seconds']}s]")
    log(f"redo of {infile}: {len(old)} intervals, {failed} failed")


def cover(chain, Ha, Hb, outfile, width=0.01, min_width=1e-5, log=print, name=None, **kw):
    """Intervals that cover [Ha, Hb], appended to outfile (JSON lines)."""
    x = Ha
    done = []
    guess = None
    if os.path.exists(outfile):
        for line in open(outfile):
            d = json.loads(line)
            if d.get("ok"):
                done.append(d)
        if done:
            last = max(done, key=lambda d: d["hi"])
            x = last["hi"]
            guess = complex(*last["sigma"])      # the numerical eigenvalue of the last interval, as a first guess
            log(f"resuming at H = {x}")
    while x < Hb:
        hi = min(x + width, Hb + 0.25 * width)
        lo = x - 0.02 * (hi - x)                 # overlap with the previous interval
        xc, rad = (lo + hi) / 2, (hi - lo) / 2 * (1 + 1e-12)
        t0 = time.time()
        try:
            res = run_part(chain, xc, rad, mu_table(xc), guess=guess, log=log, **kw)
        except (np.linalg.LinAlgError, AssertionError) as ex:
            res = dict(ok=False, reason=repr(ex))
        res["seconds"] = round(time.time() - t0, 1)
        res["chain"] = name
        if res["ok"]:
            with open(outfile, "a") as f:
                f.write(json.dumps(res) + "\n")
            log(f"ok   [{res['lo']:.6f}, {res['hi']:.6f}] mu={res['mu']} N={res['N']} kappa={res['kappa']:.1f} "
                f"r={res['r']:.2e} growth >= {res['growth_lower']:.5f} [{res['seconds']}s]")
            x = xc + rad
            guess = complex(*res["sigma"])
            width *= 1.3
        else:
            log(f"fail [{xc - rad:.6f}, {xc + rad:.6f}] {res.get('reason', '')} "
                f"{ {k: res[k] for k in ('z', 'kappa', 'hNK', 'beta', 'eps') if k in res} } [{res['seconds']}s]")
            width /= 2
            if width < min_width:
                raise RuntimeError("the intervals became too short")


def chain_links(chains, log=print):
    """The discs of the chains in the variable u carry one curve of solutions that starts at H = 0.

    chains: list of (certdir, bounddir).  The first one has to contain the disc 0.  Checks, in ball
    arithmetic, the conditions (i) to (iii) of the proposition on chains of the paper: the solution of
    the disc 0 at H = 0 is (cos(u)/2, 1); every other verified disc B has a neighbor A, among the discs
    linked before, with |xbar_A - xbar_B| + r_min(A) <= r_max(B) at a real height inside both discs; and
    lam - 2 w > 0 on every disc.  Returns the list of linked discs."""
    from .cert import cert_rows
    ctx.prec = 256
    discs = []
    for certdir, bounddir in chains:
        for c, b in load_chain(certdir, bounddir):
            rows, lam = cert_rows(c)
            discs.append(dict(c=c, b=b, rows=rows, lam=lam, name=os.path.basename(os.path.normpath(certdir)),
                              Hc=c["Hc"], delta=c["delta"], r_min=arb(b["r_min"]), r_max=arb(b["r_max"])))
    D0 = discs[0]
    theta = arb(D0["c"]["theta"])
    assert D0["Hc"] == 0.0
    assert all(d["c"]["theta"] == D0["c"]["theta"] for d in discs)
    assert all(d["b"]["cdev"] < 1 for d in discs), "positivity of lam - 2 w"
    assert abs(D0["lam"][0] - 1) + D0["r_min"] / theta < arb(1) / 2

    def value(d, H):
        t = (arb(H) - arb(d["Hc"])) / arb(d["delta"])
        assert abs(t) < 1
        v = [arb(0)] * len(d["rows"][0])
        for row in reversed(d["rows"]):
            v = [x * t + y for x, y in zip(v, row)]
        return v, _horner(d["lam"], t)

    def dist(A, B, H):
        (vA, lA), (vB, lB) = value(A, H), value(B, H)
        n = max(len(vA), len(vB))
        vA = vA + [arb(0)] * (n - len(vA))
        vB = vB + [arb(0)] * (n - len(vB))
        s = abs(vA[0] - vB[0]) + theta * abs(lA - lB)
        for k in range(1, n):
            s += 2 * k * abs(vA[k] - vB[k])
        return s

    linked = [D0]
    out = [dict(chain=D0["name"], disc=0, Hc=D0["Hc"], delta=D0["delta"],
                cert_sha256=D0["c"]["sha256"], disc_sha256=D0["c"]["disc_sha256"])]
    rest = sorted(discs[1:], key=lambda d: (d["Hc"], d["name"]))
    for B in rest:
        best = None
        for A in linked:
            lo = max(A["Hc"] - A["delta"], B["Hc"] - B["delta"])
            hi = min(A["Hc"] + A["delta"], B["Hc"] + B["delta"])
            if hi - lo <= 0:
                continue
            Hm = (lo + hi) / 2
            d = dist(A, B, Hm)
            if d + A["r_min"] <= B["r_max"]:
                best = (A, Hm, d)
                break
        assert best is not None, f"disc {B['c']['index']} of {B['name']} is not linked"
        A, Hm, d = best
        linked.append(B)
        out.append(dict(chain=B["name"], disc=B["c"]["index"], Hc=B["Hc"], delta=B["delta"],
                        cert_sha256=B["c"]["sha256"], disc_sha256=B["c"]["disc_sha256"],
                        linked_to=[A["name"], A["c"]["index"]], Hm=float(Hm).hex(), dist=_hi(d),
                        r_min_A=_hi(A["r_min"]), r_max=_lo(B["r_max"])))
        log(f"  {B['name']} disc {B['c']['index']} linked to {A['name']} disc {A['c']['index']} at H = {Hm:.6f}: "
            f"distance {float(d.upper()):.2e} + {float(A['r_min'].upper()):.2e} <= {float(B['r_max'].lower()):.2e}")
    return out


def check(outdir, Hto, summary, log=print):
    """Exact check that the disc of `small` and the intervals of `cover` reach the height Hto, and that
    every interval lies in a disc of the chain that `chain` has linked to the disc 0.  The linked discs
    must lie below the end H_end of the main chain (read from its summary) and, except for the disc 0,
    in H > 0; these are the hypotheses of the lemma of the paper on the waves in the variable u."""
    small = json.load(open(os.path.join(outdir, "small.json")))
    assert small["ok"]
    links = json.load(open(os.path.join(outdir, "chain.json")))
    assert small["disc"] == 0 and (small["cert_sha256"], small["disc_sha256"]) == \
        (links[0]["cert_sha256"], links[0]["disc_sha256"]), "the small heights were computed with other data"
    # the chain of each interval: recorded with the interval, or (older files) in run.json
    chain_of = {}
    if os.path.exists(os.path.join(outdir, "run.json")):
        chain_of = json.load(open(os.path.join(outdir, "run.json"))).get("chains", {})
    assert all(l["Hc"] - l["delta"] > 0 for l in links[1:]) and links[0]["Hc"] == 0.0
    H_end = Fr(float.fromhex(json.load(open(summary))["H_end"]))
    assert all(Fr(l["Hc"]) + Fr(l["delta"]) < H_end for l in links)
    parts = []
    for name in sorted(os.listdir(outdir)):
        if name.startswith("pairs") and name.endswith(".jsonl"):
            for line in open(os.path.join(outdir, name)):
                d = json.loads(line)
                if d["ok"] and d["disc_upper"] < 0:
                    d["file"] = name
                    if d.get("chain") is None:
                        d["chain"] = chain_of[name]
                    parts.append(d)
    ivs = []
    for d in parts:
        xc, rad = Fr(float.fromhex(d["xc"])), Fr(float.fromhex(d["rad"]))
        inside = [l for l in links if (l["chain"], l["disc"]) == (d["chain"], d["disc"])
                  and abs(xc - Fr(l["Hc"])) + rad <= Fr(l["delta"])]
        assert inside, "an interval that is not in the linked disc that was used for it"
        # the interval and the link were computed with the same certificate and the same bounds of the disc
        assert all((l["cert_sha256"], l["disc_sha256"]) == (d["cert_sha256"], d["disc_sha256"]) for l in inside)
        ivs.append((xc - rad, xc + rad, d))
    ivs.sort(key=lambda x: (x[0], x[1]))
    reach = Fr(small["rho"])
    gmin = math.inf
    used = []
    for lo, hi, d in ivs:
        if lo <= reach and hi > reach:
            reach = hi
            used.append(d)
            assert d["growth_lower"] > 0            # false for NaN as well
            gmin = min(gmin, d["growth_lower"])
    ok = reach >= Fr(Hto)
    log(f"small disc: rho = {small['rho']}, r = {small['r']:.3e}, D(t)/t^9 <= {small['sign']['upper']:.3e}")
    log(f"{len(used)} intervals of {len(ivs)} reach H = {float(reach):.12f} (target {Hto}): "
        f"{'ok' if ok else 'NOT COVERED'}")
    log(f"smallest lower bound of the growth rate on the intervals: {gmin:.3e}")
    summary = dict(ok=bool(ok), rho=small["rho"], reach=float(reach), target=Hto, n_intervals=len(used),
                   growth_min=gmin, kappa_max=max(d["kappa"] for d in used), r_max=max(d["r"] for d in used),
                   N_max=max(d["N"] for d in used), seconds=sum(d.get("seconds", 0) for d in used),
                   intervals=[dict(xc=d["xc"], rad=d["rad"], mu=d["mu"], disc=d["disc"], file=d["file"], N=d["N"],
                                   kappa=d["kappa"], eps=d["eps"], r=d["r"], growth_lower=d["growth_lower"],
                                   sigma=d["sigma"],
                                   seconds=d.get("seconds", 0)) for d in used])
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=0)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["small", "cover", "redo", "chain", "check"])
    ap.add_argument("certdir")
    ap.add_argument("bounddir")
    ap.add_argument("outdir")
    ap.add_argument("--also", nargs=2, action="append", default=[], metavar=("CERTDIR", "BOUNDDIR"),
                    help="a second chain (for the command chain)")
    ap.add_argument("--rho", type=float, default=0.09375)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--N", type=int, default=40)
    ap.add_argument("--pe", type=int, default=None)
    ap.add_argument("--from", dest="Ha", type=float, default=0.09)
    ap.add_argument("--to", dest="Hb", type=float, default=0.812)
    ap.add_argument("--width", type=float, default=0.01)
    ap.add_argument("--tag", default="")
    ap.add_argument("--intervals", help="file of intervals of an earlier run (for the command redo)")
    ap.add_argument("--count", type=int, default=None, help="number of intervals per call of redo")
    ap.add_argument("--summary", default="data/summary_b.json",
                    help="summary of the main chain (for the command check)")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    log = lambda s: print(s, flush=True)
    if a.cmd == "check":
        check(a.outdir, a.Hb, a.summary, log)
        return
    if a.cmd == "chain":
        links = chain_links([(a.certdir, a.bounddir)] + [tuple(x) for x in a.also], log)
        with open(os.path.join(a.outdir, "chain.json"), "w") as f:
            json.dump(links, f, indent=0)
        log(f"chain: {len(links)} discs carry one curve that starts at H = 0")
        return
    chain = load_chain(a.certdir, a.bounddir)
    name = os.path.basename(os.path.normpath(a.certdir))
    if a.cmd == "small":
        t0 = time.time()
        res = run_small(chain, a.rho, a.m, a.N, a.pe or 40, log=log)
        res["seconds"] = round(time.time() - t0, 1)
        with open(os.path.join(a.outdir, "small.json"), "w") as f:
            json.dump(res, f, indent=0)
        log(f"small: ok={res['ok']} r={res.get('r')}")
    elif a.cmd == "redo":
        redo(chain, name, a.intervals, os.path.join(a.outdir, f"pairs{a.tag}.jsonl"), count=a.count, log=log)
    else:
        cover(chain, a.Ha, a.Hb, os.path.join(a.outdir, f"pairs{a.tag}.jsonl"), width=a.width, log=log,
              pe=a.pe or 8, name=name)


if __name__ == "__main__":
    main()
