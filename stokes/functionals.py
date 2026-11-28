"""Integral quantities of the waves on a verified disc.

With w = H v the elevation in the conformal variable u and v o u_h written again as v,

    S = (1/2pi) int w |D| w du   = H^2 A(v),   A(v) = (v Dv)_0,
    G = (1/2pi) int w^2 |D| w du = H^3 B(v),   B(v) = (v^2 Dv)_0,

where (.)_0 is the mean over z and D = |D| tanh(h|D|).  In units with g = k = 1 and unit
density, and per unit horizontal length divided by... see the paper: kinetic energy
T = lam S/2, potential energy V = T - G/4, total energy E = lam S - G/4, momentum
P = sqrt(lam) S.

For every disc this script writes the Taylor polynomials (in t) of S and G evaluated on the
approximate branch, as balls, and bounds epsS, epsG for the difference to the true branch,
valid for all complex |t| <= 1:  if ||v - vbar||_X <= r then

    |A(v) - A(vbar)| <= 2 r ||vbar||_X + r^2,
    |B(v) - B(vbar)| <= r (2||vbar||_Y + r)(||vbar||_X + r) + ||vbar||_Y^2 r.
"""
import argparse
import json
import os
import time

from flint import arb, arb_mat, ctx

from .cert import load_cert, cert_rows, ball_to_json, tie, check_tie
from .ft import FT
from .system import dvals


def _hi(x):
    return float(arb(x).upper()) * (1 + 2.0 ** -40) + 1e-320


def polymul(a, b):
    out = [arb(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def mean_product(F, G):
    """Taylor coefficients (in t) of the mean over the period of the product of two FT objects.

    The mean of f g is sum_k f_k g_{-k}.  The sums for all pairs of Taylor orders are the
    entries of one matrix product in ball arithmetic.
    """
    n = min(F.n, G.n)
    A = arb_mat([[F.coeff(a, k) for k in range(-n, n + 1)] for a in range(F.d + 1)])
    B = arb_mat([[G.coeff(b, -k) for b in range(G.d + 1)] for k in range(-n, n + 1)])
    C = A * B
    out = [arb(0)] * (F.d + G.d + 1)
    for a in range(F.d + 1):
        for b in range(G.d + 1):
            out[a + b] += C[a, b]
    return out


def functionals(c, b):
    rows, lam = cert_rows(c)
    vbar = FT.from_even(rows)
    d = dvals(c["h"], vbar.n)
    Dv = vbar.mul_symbol(d)
    Abar = mean_product(vbar, Dv)
    Bbar = mean_product(vbar * vbar, Dv)
    H = [arb(c["Hc"]), arb(c["delta"])]
    H2 = polymul(H, H)
    Sbar = polymul(H2, Abar)
    Gbar = polymul(polymul(H2, H), Bbar)
    r = arb(b["r_min"])
    nX, nY = vbar.norm_X(), vbar.norm_Y()
    Hmax = abs(H[0]) + abs(H[1])
    epsS = Hmax ** 2 * (2 * r * nX + r * r)
    epsG = Hmax ** 3 * (r * (2 * nY + r) * (nX + r) + nY * nY * r)
    return dict(index=c["index"], S=[ball_to_json(x) for x in Sbar], G=[ball_to_json(x) for x in Gbar],
                epsS=_hi(epsS), epsG=_hi(epsG), nX=_hi(nX), nY=_hi(nY))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("certdir")
    ap.add_argument("boundsdir")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    names = sorted(f for f in os.listdir(a.boundsdir) if f.startswith("disc_") and f.endswith(".json"))
    for name in names:
        i = int(name[5:9])
        if i % a.of != a.part:
            continue
        target = os.path.join(a.boundsdir, "func_" + name[5:])
        if os.path.exists(target) and not a.redo:
            continue
        with open(os.path.join(a.boundsdir, name)) as f:
            b = json.load(f)
        if not b["ok"]:
            continue
        c = load_cert(os.path.join(a.certdir, name + ".gz"))
        check_tie(b, c["sha256"], what=name)
        ctx.prec = b["prec"]
        t0 = time.time()
        res = functionals(c, b)
        res.update(tie(c, os.path.join(a.boundsdir, name)))
        tmp = target + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, target)
        print(f"disc {i}: epsS={res['epsS']:.2e} epsG={res['epsG']:.2e} [{time.time() - t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
