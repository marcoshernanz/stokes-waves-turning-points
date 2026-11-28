"""Numerical construction of a chain of discs along the branch.

Nothing here is rigorous.  The output is, for every disc |H - Hc| <= delta, a Taylor
polynomial of the approximate branch in t = (H - Hc)/delta, stored as a certificate
(see cert.py).  All discs use the same strip depth h, so that the unknown v = w o u_h / H
is the same function of z in every disc and neighboring discs can be compared directly.

Centers are refined by Newton's method in ball arithmetic (midpoints only), the Taylor
coefficients are computed order by order with the inverse Jacobian at the center, and the
radius delta is chosen from the observed decay of the Taylor coefficients.
"""
import os
import time

import numpy as np
from flint import arb, arb_mat, ctx

from .ft import FT
from .system import Sys, ell_coeffs, reciprocal_taylor
from . import numerics as num
from .cert import to_fixed, from_fixed, save_cert, load_cert

# Height of the extreme wave: 2 pi times the steepness 0.14106348397993608209 computed by
# Dyachenko, Hur and Silantyev.  It is only used to choose step sizes.
H_EXT = 0.8863280099222974


def _f(x):
    return float(x.mid())


class Chain:
    def __init__(self, h, M, p, tol, B=160, prec=192, theta=0.25, rho=0.9, pg=5, Dg=None, log=print):
        ctx.prec = prec
        self.h, self.M, self.p, self.tol, self.B, self.prec = float(h), M, p, tol, B, prec
        self.theta, self.rho, self.pg = theta, rho, pg
        self.Dg = Dg if Dg is not None else int(np.ceil(16.0 / h))
        self.sys = Sys(h, 2 * M + 2, 3 * M + 4)
        self.d = self.sys.d
        self.rrow = self.sys.r.even_rows()[0]
        self.log = log

    # ---------- the system at a point ----------
    def residual(self, v, lam, H):
        M = self.M
        vF = FT.from_even([v])
        r = self.sys.F(vF, [lam], H, 0).even_rows()[0][: M + 1]
        return r + [ell_coeffs(vF)[0] - 1]

    def jacobian(self, v, lam, H):
        M, d, r = self.M, self.d, self.rrow
        H = arb(H)
        n = M + 2
        zero = arb(0)
        ve = list(v) + [zero] * (M + 1)
        Dv = [d[k] * ve[k] for k in range(2 * M + 2)]
        J = arb_mat(n, n)
        for k in range(M + 1):
            dk = d[k]
            for j in range(1, M + 1):
                a, s = abs(k - j), k + j
                J[k, j] = -(r[a] + r[s]) - H * (Dv[a] + Dv[s] + (d[j] + dk) * (ve[a] + ve[s]))
            J[k, 0] = -r[k] - H * (Dv[k] + dk * ve[k])
            if k >= 1:
                J[k, k] = J[k, k] + lam * dk
            J[k, M + 1] = Dv[k]
        for j in range(1, M + 1, 2):
            J[M + 1, j] = 4
        return J

    def center(self, v, lam, H):
        """Newton refinement at height H.  Returns (v, lam, Jinv, last step)."""
        n = self.M + 2
        small = 2.0 ** -(self.B - 12)
        Jinv = None
        for outer in range(6):
            Jinv = self.jacobian(v, lam, H).inv()
            prev = None
            first = None
            for it in range(10):
                dx = Jinv * arb_mat(n, 1, self.residual(v, lam, H))
                v = [(v[k] - dx[k, 0]).mid() for k in range(n - 1)]
                lam = (lam - dx[n - 1, 0]).mid()
                step = max(abs(_f(dx[k, 0])) for k in range(n))
                if first is None:
                    first = step
                if step < small:
                    if first > 2.0 ** -(self.B // 2):
                        Jinv = self.jacobian(v, lam, H).inv()
                    return v, lam, Jinv, step
                if prev is not None and step > 1e-3 * prev:
                    break
                prev = step
        raise RuntimeError("Newton iteration at the center did not converge")

    # ---------- Taylor coefficients ----------
    def taylor(self, v0, lam0, Hc, delta, Jinv):
        M, p, sys = self.M, self.p, self.sys
        n = M + 2
        half = arb(1) / 2
        Hc, delta = arb(Hc), arb(delta)
        zero_row = [arb(0)] * (M + 1)
        V = [FT.from_even([list(v0)])]
        DV = [sys.D(V[0])]
        lam = [arb(lam0)]
        small = 2.0 ** -(self.B - 12)

        def Qj(j):
            S1 = None
            for i in range(j + 1):
                t = (V[i] * DV[j - i]).trunc_k(M)
                S1 = t if S1 is None else S1 + t
            S2 = None
            for i in range(j // 2 + 1):
                t = (V[i] * V[j - i]).trunc_k(M)
                if 2 * i != j:
                    t = t.scale(2)
                S2 = t if S2 is None else S2 + t
            return S1 + sys.D(S2).scale(half)

        Q = [Qj(0)]
        for j in range(1, p + 1):
            V.append(FT.from_even([zero_row]))
            DV.append(FT.from_even([zero_row]))
            lam.append(arb(0))
            for it in range(8):
                q = Qj(j)
                Fj = -(sys.r * V[j]).trunc_k(M) - q.scale(Hc) - Q[j - 1].scale(delta)
                for i in range(j + 1):
                    Fj = Fj + DV[j - i].scale(lam[i])
                row = Fj.even_rows()[0][: M + 1]
                row = row + [arb(0)] * (M + 1 - len(row))
                dx = Jinv * arb_mat(n, 1, row + [ell_coeffs(V[j])[0]])
                old = V[j].even_rows()[0]
                new = [(old[k] - dx[k, 0]).mid() for k in range(M + 1)]
                V[j] = FT.from_even([new])
                DV[j] = sys.D(V[j])
                lam[j] = (lam[j] - dx[n - 1, 0]).mid()
                step = max(abs(_f(dx[k, 0])) for k in range(n))
                if step < small:
                    break
            Q.append(Qj(j))
        rows = [f.even_rows()[0] for f in V]
        return rows, lam

    def norms(self, rows, lam):
        out = []
        for j, r in enumerate(rows):
            s = abs(_f(r[0])) + 2 * sum(k * abs(_f(r[k])) for k in range(1, len(r)))
            out.append(s + self.theta * abs(_f(lam[j])))
        return out

    def reciprocal(self, rows, lams, Hc, delta, guess=None, tail=1e-5):
        """Taylor coefficients (doubles) of an approximate reciprocal gbar of c = lam - 2 H v.

        The coefficient of t^0 is computed by the Newton iteration g <- g (2 - c g) on
        trigonometric polynomials, in ball arithmetic, because a pointwise evaluation of 1/c
        in double precision loses all accuracy when c is small at the crest.  The result is
        truncated to the smallest number of modes (at least self.Dg) for which the neglected
        part is below `tail`.  guess: coefficients of a starting value (default: 1/c computed
        in double precision on a grid).
        """
        M, pg = self.M, self.pg
        Hc, delta = arb(Hc), arb(delta)
        V = [FT.from_even([rows[j]]) for j in range(pg + 1)]
        c = []
        for j in range(pg + 1):
            f = V[j].scale(-2 * Hc) + FT.const(lams[j])
            if j >= 1:
                f = f + V[j - 1].scale(-2 * delta)
            c.append(f)
        if guess is None:
            guess = reciprocal_taylor(rows, lams, Hc, delta, M, 0)[0]
        g = FT.from_even([[arb(float(x)) for x in num.pad(np.asarray(guess, float), M)]])
        two = FT.const(2)
        res_old = None
        for it in range(100):
            e = two - c[0] * g
            res = float((e - FT.const(1)).norm_Y())
            if res < 1e-25 or (res_old is not None and res_old < 0.5 and res > 0.5 * res_old):
                break
            g = (g * e).trunc_k(M).mid()
            res_old = res
        g0 = g.even_rows()[0]
        a = np.array([abs(_f(x)) for x in g0])
        rest = 2 * np.cumsum(a[::-1])[::-1]             # rest[k] = 2 sum_{k' >= k} |g_k'|
        Dg = self.Dg
        while Dg < M and rest[Dg + 1] > tail:
            Dg += 1
        G = [g.trunc_k(Dg)]
        for m in range(1, pg + 1):
            acc = None
            for i in range(1, m + 1):
                t = (c[i] * G[m - i]).trunc_k(M)
                acc = t if acc is None else acc + t
            G.append((-(G[0] * acc)).trunc_k(Dg).mid())
        out = [np.array([_f(x) for x in f.even_rows()[0]] + [0.0] * (Dg + 1))[: Dg + 1] for f in G]
        self.last_res = float((FT.const(1) - c[0] * FT.from_even([[arb(float(x)) for x in out[0]]])).norm_Y())
        return out

    def disc(self, v, lam, Hc, delta, gguess=None):
        """Center refinement, Taylor polynomial and choice of the radius.  Returns a dict."""
        t0 = time.time()
        Hc = float(Hc)
        v, lam, Jinv, step = self.center(v, lam, Hc)
        t1 = time.time()
        rows, lams = self.taylor(v, lam, Hc, delta, Jinv)
        nj = self.norms(rows, lams)
        p = self.p
        s = min((self.tol * nj[0] / nj[j]) ** (1.0 / j) for j in range(p - 3, p + 1) if nj[j] > 0)
        s = min(max(s, 0.05), 4.0)
        new_delta = float(np.float32(s * delta))
        sc = arb(new_delta) / arb(delta)
        f = arb(1)
        vfix, lfix = [], []
        for j in range(p + 1):
            vfix.append([to_fixed(x * f, self.B) for x in rows[j]])
            lfix.append(to_fixed(lams[j] * f, self.B))
            f = f * sc
        rows = [[from_fixed(m, self.B) for m in row] for row in vfix]
        lams = [from_fixed(m, self.B) for m in lfix]
        g = self.reciprocal(rows, lams, Hc, new_delta, guess=gguess)
        nj = self.norms(rows, lams)
        self.log(f"    center {t1 - t0:.1f}s taylor {time.time() - t1:.1f}s  trial delta {delta:.3e} -> {new_delta:.3e}"
                 f"  n_p/n_0 = {nj[p] / nj[0]:.1e}  |g_0| = {np.abs(g[0]).sum() * 2:.3g} modes {len(g[0]) - 1}"
                 f" |1 - c g_0| = {self.last_res:.1e}")
        return dict(h=self.h, M=self.M, p=p, B=self.B, theta=self.theta, rho=self.rho, Hc=Hc, delta=new_delta,
                    v=vfix, lam=lfix, g=[list(map(float, r)) for r in g], norms=nj, rows=rows, lams=lams)

    def predict(self, D, H):
        """Value of the Taylor polynomial of the disc D at height H."""
        t = (arb(H) - arb(D["Hc"])) / arb(D["delta"])
        M = self.M
        v = [arb(0)] * (M + 1)
        lam = arb(0)
        for j in range(self.p, -1, -1):
            v = [v[k] * t + D["rows"][j][k] for k in range(M + 1)]
            lam = lam * t + D["lams"][j]
        return [x.mid() for x in v], lam.mid()

    def predict_g(self, D, H):
        """Value of the approximate reciprocal of the disc D at height H (doubles)."""
        t = (H - D["Hc"]) / D["delta"]
        out = np.zeros(len(D["g"][0]))
        for row in reversed(D["g"]):
            out = out * t + np.asarray(row)
        return out

    # ---------- the chain ----------
    def first(self, delta=0.05):
        v, lam = num.start(self.h, self.M)
        D = self.disc([arb(float(x)) for x in v], arb(1), 0.0, delta)
        D["index"] = 0
        return D

    def next(self, D):
        rho = self.rho
        Hc, delta = D["Hc"], D["delta"]
        q = delta / (H_EXT - Hc)
        Hn = (Hc + rho * delta + 0.95 * rho * q * H_EXT) / (1 + 0.95 * rho * q)
        trial = delta * (H_EXT - Hn) / (H_EXT - Hc)
        for attempt in range(4):
            Hn = float(Hn)
            v, lam = self.predict(D, Hn)
            E = self.disc(v, lam, Hn, trial, gguess=self.predict_g(D, Hn))
            if Hn - rho * E["delta"] <= Hc + rho * delta - 0.03 * rho * E["delta"]:
                break
            Hn = Hc + rho * delta + 0.9 * rho * E["delta"]
            trial = E["delta"]
        else:
            raise RuntimeError("could not place the next disc")
        E["index"] = D["index"] + 1
        lo, hi = Hn - rho * E["delta"], Hc + rho * delta
        E["Hmatch"] = float(0.5 * (lo + hi))
        return E


def strip(D):
    return {k: x for k, x in D.items() if k not in ("rows", "lams")}


def restore(c):
    c = dict(c)
    c["rows"] = [[from_fixed(m, c["B"]) for m in row] for row in c["v"]]
    c["lams"] = [from_fixed(m, c["B"]) for m in c["lam"]]
    return c


def run(outdir, h, M, p, tol, gap_stop, B=160, prec=192, max_discs=10000, log=print, **kw):
    """Extend the chain stored in outdir until H_EXT - Hc < gap_stop."""
    os.makedirs(outdir, exist_ok=True)
    ch = Chain(h, M, p, tol, B=B, prec=prec, log=log, **kw)
    done = sorted(f for f in os.listdir(outdir) if f.startswith("disc_") and f.endswith(".json.gz"))
    if done:
        D = restore(load_cert(os.path.join(outdir, done[-1])))
        assert D["h"] == ch.h and D["M"] == M and D["B"] == B, "parameters differ from the stored chain"
        log(f"resuming after disc {D['index']} (Hc = {D['Hc']!r})")
    else:
        t0 = time.time()
        D = ch.first()
        save_cert(os.path.join(outdir, "disc_0000.json.gz"), strip(D))
        log(f"disc 0: Hc = 0 delta = {D['delta']:.6g} lam = {_f(D['lams'][0]):.15f} [{time.time() - t0:.0f}s]")
    while H_EXT - D["Hc"] > gap_stop and D["index"] + 1 < max_discs:
        t0 = time.time()
        D = ch.next(D)
        save_cert(os.path.join(outdir, f"disc_{D['index']:04d}.json.gz"), strip(D))
        log(f"disc {D['index']}: Hc = {D['Hc']!r} gap = {H_EXT - D['Hc']:.4e} delta = {D['delta']:.4e} "
            f"lam = {_f(D['lams'][0]):.18f} [{time.time() - t0:.0f}s]")
    return D


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("outdir")
    ap.add_argument("--h", type=float, required=True)
    ap.add_argument("--M", type=int, required=True)
    ap.add_argument("--p", type=int, default=14)
    ap.add_argument("--tol", type=float, default=1e-14)
    ap.add_argument("--gap-stop", type=float, default=1e-3)
    ap.add_argument("--B", type=int, default=160)
    ap.add_argument("--prec", type=int, default=192)
    ap.add_argument("--max-discs", type=int, default=10000)
    a = ap.parse_args()
    run(a.outdir, a.h, a.M, a.p, a.tol, a.gap_stop, B=a.B, prec=a.prec, max_discs=a.max_discs,
        log=lambda s: print(s, flush=True))
