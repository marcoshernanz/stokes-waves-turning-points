"""Rigorous check that the surface of every wave of a chain is a graph.

Let v(t) be the solution of the system of system.py at the height H(t) = Hc + delta*t that
verify.py encloses on a disc, ||v(t) - vbar(t)||_X <= r_min for |t| <= 1, and let
w = (H v) o u_h^{-1} be the wave.  The identity of the strip variable (the lemma on the strip
variable in the paper) gives

    ((1 + |D| w) o u_h)(z) * r(z) = r(z) + H * (D v)(z),      D = |D| tanh(h |D|),  r = u_h' > 0.

For a number 0 < kappa < 1 this program proves that

    (1 - kappa) * r(z) + H(t) * (D v(t))(z) > 0      for all real z and all real t in [-1, 1],

which is the inequality 1 + |D| w > kappa on the real line for every wave of the disc.  The
abscissa of the surface in the conformal variable has the derivative 1 + |D| w, so the surface
is then the graph of a function.

What is computed.  Let Gbar(z, t) = (1 - kappa) r_K(z) + H(t) (D vbar(t))(z), a trigonometric
polynomial in z whose coefficients are polynomials in t, in ball arithmetic.  Then

    |(1 - kappa) r + H D v - Gbar| <= rtail + (|Hc| + |delta|) * r_min =: err,

because |r - r_K| <= rtail and sup |D g| <= ||g||_X.  The interval [0, pi] is cut into cells
[z0 - d, z0 + d].  On a cell, Taylor's formula in z of order m gives

    Gbar(z0 + s, t) >= A_0(t) - sum_{j=1}^{m} d^j |A_j(t)| - d^(m+1)/(m+1)! * B,   |s| <= d,

where A_j(t) = (d/dz)^j Gbar(z0, t) / j! is a polynomial in t with ball coefficients and B is the
sum of 2 |c_k| k^(m+1) over all coefficients c_k of Gbar, a bound for the derivative of order
m + 1 for |t| <= 1.  The right side is bounded from below on subintervals of [-1, 1] in t, which
are bisected until the bound exceeds err.  The function is even and 2 pi-periodic in z, so
[0, pi] suffices.  r is exponentially small near z = 0, which is why the expansion in z is of
high order and nothing is evaluated on wide balls of z.

Usage:
    python -m stokes.graph run certdir boundsdir outdir [--kappa 0.75] [--first i --last j]
    python -m stokes.graph summary outdir summary.json [--bounds boundsdir]
"""
import argparse
import json
import math
import os
import time

from flint import arb, acb, arb_poly, ctx

from .cert import load_cert, cert_rows, tie, check_tie, file_sha256
from .ft import FT
from .system import Sys


def _up(x):
    return arb(arb(x).upper())


def _taylor_at(rows, xs, mm):
    """rows[j][k], k = 0..n: coefficients of even trigonometric polynomials F_j = c_0 + 2 sum c_k cos(k z).
    xs: balls exp(i z0) for the points z0.  Returns a with a[i][m][j] = F_j^(m)(z0_i) / m!  for m <= mm,
    and an upper bound of sum_j sum_k 2 |c_jk| k^(mm+1)."""
    a = [[[None] * len(rows) for _ in range(mm + 1)] for _ in xs]
    B = arb(0)
    for j, row in enumerate(rows):
        Q = arb_poly([arb(0)] + list(row[1:]))            # sum_{k>=1} c_k x^k
        fact = arb(1)
        for m in range(mm + 1):
            if m > 0:
                Q = Q.derivative().left_shift(1)          # coefficients c_k k^m
                fact = fact * m
            for i, x in enumerate(xs):
                E = Q(x)
                part = (E.real, -E.imag, -E.real, E.imag)[m % 4]      # Re(i^m E)
                val = 2 * part
                if m == 0:
                    val = val + row[0]
                a[i][m][j] = val / fact
        Q = Q.derivative().left_shift(1)
        s = arb(0)
        for c in Q.coeffs():
            s += abs(c)
        B += 2 * s
    return a, _up(B)


def _cell_ok(A, d, rem, err, depth=14):
    """A[m]: list over j of the coefficients of A_m(t).  True if the lower bound of the module
    docstring exceeds err for all real t in [-1, 1].  Also returns the smallest lower bound found."""
    polys = [arb_poly(list(c)) for c in A]
    dpow = [arb(1)]
    for m in range(1, len(polys)):
        dpow.append(dpow[-1] * d)
    worst = None
    stack = [(arb(-1) + arb(2 * i + 1) / 8, arb(1) / 8, 0) for i in range(8)]
    while stack:
        tc, tau, lev = stack.pop()
        T = tc + arb(0, 1) * tau
        # A_0 on the ball T in centred form: the polynomial s -> A_0(tc + s) at |s| <= tau
        c0 = polys[0](arb_poly([tc, arb(1)])).coeffs()
        lb = c0[0] if c0 else arb(0)
        tp = arb(1)
        for c in c0[1:]:
            tp = tp * tau
            lb = lb - abs(c) * tp
        for m in range(1, len(polys)):
            lb = lb - dpow[m] * abs(polys[m](T))
        lb = lb - rem - err
        if lb > 0:
            lo = arb(lb.lower())
            if worst is None or lo < worst:
                worst = lo
            continue
        if lev >= depth:
            return False, None
        stack.append((tc - tau / 2, tau / 2, lev + 1))
        stack.append((tc + tau / 2, tau / 2, lev + 1))
    return True, worst


def check_disc(c, r_min, kappa=0.75, cells=64, order=40, prec=None, log=print):
    """Proves (1 - kappa) r + H D v > 0 on the disc of the certificate c, where r_min is the verified
    radius of verify.py.  Returns a dictionary with ok = True if the proof succeeded."""
    if prec is None:
        prec = max(c["B"] + 32, 160)
    ctx.prec = prec
    h, Hc, delta = arb(c["h"]), arb(c["Hc"]), arb(c["delta"])
    kappa = arb(kappa)
    assert 0 < kappa < 1 and r_min >= 0 and math.isfinite(r_min)
    rows, _ = cert_rows(c)
    vbar = FT.from_even([[arb(x) for x in r] for r in rows])
    M = vbar.n
    K = M + int(math.ceil(24.0 / c["h"]))
    sys = Sys(h, K, K + 2)
    G = sys.r.scale(1 - kappa) + sys.D(FT.affine(Hc, delta) * vbar)
    err = _up(sys.rtail + (abs(Hc) + abs(delta)) * arb(r_min))
    t0 = time.time()
    pi = arb.pi()
    d = _up(pi / (2 * cells))
    z0 = [pi * (2 * i + 1) / (2 * cells) for i in range(cells)]
    xs = [acb(0, z).exp() for z in z0]
    a, B = _taylor_at(G.even_rows(), xs, order)
    rem = B
    for m in range(1, order + 2):
        rem = rem * d / m
    rem = _up(rem)
    worst, rel, bad = None, None, []
    for i in range(cells):
        ok, lo = _cell_ok(a[i], d, rem, err)
        if not ok:
            bad.append(i)
            continue
        mid = abs(arb_poly(list(a[i][0]))(arb(0)))            # Gbar(z0, 0), for the report only
        q = float((lo / mid).lower()) if mid > 0 else 0.0
        if worst is None or lo < worst:
            worst = lo
        if rel is None or q < rel:
            rel = q
    res = dict(index=c["index"], h=float(c["h"]).hex(), Hc=float(c["Hc"]).hex(), delta=float(c["delta"]).hex(),
               kappa=float(kappa.mid()), K=K, cells=cells, order=order, prec=prec, ok=not bad,
               err=float(err.upper()), rem=float(rem.upper()), bad_cells=bad,
               seconds=round(time.time() - t0, 1))
    if not bad:
        res["lower"] = float(worst.lower())          # lower bound of the left side minus err
        res["lower_rel"] = rel                       # the same divided by the value at the cell centre, t = 0
    log(f"disc {c['index']}: ok={res['ok']} err={res['err']:.2e} rem={res['rem']:.2e} "
        f"lower={res.get('lower', float('nan')):.3e} rel={res.get('lower_rel', float('nan')):.3f} "
        f"[{res['seconds']}s]")
    return res


def run(certdir, boundsdir, outdir, kappa, first, last, cells, order, redo=False, log=print):
    os.makedirs(outdir, exist_ok=True)
    names = sorted(f for f in os.listdir(certdir) if f.startswith("disc_") and f.endswith(".json.gz"))
    for name in names:
        i = int(name[5:9])
        if not (first <= i <= last):
            continue
        target = os.path.join(outdir, name[:-3])
        if os.path.exists(target) and not redo:
            continue
        c = load_cert(os.path.join(certdir, name))
        with open(os.path.join(boundsdir, name[:-3])) as f:
            b = json.load(f)
        assert b["ok"] and b["index"] == i
        check_tie(b, c["sha256"], what=name)
        for key in ("h", "Hc", "delta"):
            assert float.fromhex(b[key]) == c[key], "bounds and certificate do not belong together"
        res = None
        for nc in (cells, 2 * cells, 4 * cells):
            res = check_disc(c, b["r_min"], kappa=kappa, cells=nc, order=order, log=log)
            if res["ok"]:
                break
        res["r_min"] = b["r_min"]
        res.update(tie(c, os.path.join(boundsdir, name[:-3])))
        tmp = target + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, indent=0)
        os.replace(tmp, target)


def summary(outdir, path, boundsdir=None, log=print):
    """Collects the results of all discs; fails unless every disc of the chain is ok."""
    names = sorted(f for f in os.listdir(outdir) if f.startswith("disc_") and f.endswith(".json"))
    recs = []
    for name in names:
        with open(os.path.join(outdir, name)) as f:
            recs.append(json.load(f))
    idx = [r["index"] for r in recs]
    assert idx == list(range(len(recs))), "discs missing"
    if boundsdir is not None:
        # every check has to be the one that was made with the bound file of its disc
        nb = len([f for f in os.listdir(boundsdir) if f.startswith("disc_") and f.endswith(".json")])
        assert nb == len(recs), "not all discs of the chain were checked"
        for r in recs:
            bpath = os.path.join(boundsdir, "disc_%04d.json" % r["index"])
            with open(bpath) as f:
                b = json.load(f)
            check_tie(r, b.get("cert_sha256"), bpath, what="disc %d" % r["index"])
            assert b["ok"] is True and all(b[key] == r[key] for key in ("h", "Hc", "delta"))
            assert b["r_min"] == r["r_min"]
    assert all(r["ok"] is True for r in recs)
    kap = {r["kappa"] for r in recs}
    assert len(kap) == 1
    out = dict(discs=len(recs), kappa=kap.pop(), ok=True,
               lower_rel_min=min(r["lower_rel"] for r in recs),
               seconds=round(sum(r["seconds"] for r in recs), 1))
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    log(f"{out['discs']} discs: 1 + |D|w > {out['kappa']} on every disc "
        f"(smallest relative margin {out['lower_rel_min']:.3f}), {out['seconds']} s")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("certdir")
    p.add_argument("boundsdir")
    p.add_argument("outdir")
    p.add_argument("--kappa", type=float, default=0.75)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--last", type=int, default=10 ** 9)
    p.add_argument("--cells", type=int, default=64)
    p.add_argument("--order", type=int, default=40)
    p.add_argument("--redo", action="store_true")
    p = sub.add_parser("summary")
    p.add_argument("outdir")
    p.add_argument("path")
    p.add_argument("--bounds", default=None)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.certdir, a.boundsdir, a.outdir, a.kappa, a.first, a.last, a.cells, a.order, redo=a.redo,
            log=lambda s: print(s, flush=True))
    else:
        summary(a.outdir, a.path, boundsdir=a.bounds)


if __name__ == "__main__":
    main()
