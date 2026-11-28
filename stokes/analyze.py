"""From verified discs to statements about the branch.

Input: the certificates of a chain (certdir) and the verified bounds (boundsdir).  For
disc i let x_i(t), |t| <= 1, be the unique solution within r_max,i of the approximate
branch xbar_i(t); it is analytic in t and within r_min,i of xbar_i(t).

1. Matching.  For neighboring discs A, B and a common real height Hm it is checked that
       || xbar_A(tA) - xbar_B(tB) || + r_min,A <= r_max,B,
   so that x_A and x_B agree at Hm, hence on the whole overlap of the two discs.
2. Coverage.  The real intervals [Hc - rho delta, Hc + rho delta] overlap, so the discs
   define one real-analytic curve H -> (v, lam)(H) on [0, H_end].
3. Signs.  With E = r_min/theta >= sup |lam - lambar| on the disc, Cauchy's estimates give
       |lam'(t) - lambar'(t)| <= E/(1-|t|),   |lam''(t) - lambar''(t)| <= 2E/(1-|t|)^2
   for real |t| < 1 (derivatives in t).  The sign of lam' is determined on a partition of
   [0, H_end]; the exceptional intervals are shown to contain exactly one zero of lam',
   which is simple (lam'' has a fixed sign there).  At H = 0 one has lam'(0) = 0 exactly
   and lam'' > 0 on the first interval.

   The bound of odd.py for the linearization on odd functions is required on every disc if
   the files odd_XXXX.json are present.

4. Energy.  With S = (1/2pi) int w|D|w du and G = (1/2pi) int w^2|D|w du (functionals.py)
   the energy is E = lam S - G/4 and E' = lam' S/2 + lam S' (see the paper).  The zeros of
   E' are isolated in the same way, and at every zero of lam' the sign of S' is determined.

All computations use ball arithmetic.
"""
import argparse
import json
import math
import os
from decimal import Decimal, getcontext, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction

from flint import arb, ctx

from .cert import load_cert, cert_rows, from_fixed, ball_from_json, file_sha256, check_tie

UNIT = None


def unit():
    return arb(0, 1)


def ball(t1, t2):
    """A ball containing the interval [t1, t2] (doubles)."""
    a, b = arb(t1), arb(t2)
    return (a + b) / 2 + unit() * ((b - a) / 2)


def horner(c, t):
    s = arb(0)
    for x in reversed(c):
        s = s * t + x
    return s


def dpoly(c):
    return [j * c[j] for j in range(1, len(c))]


def exact_fraction(x):
    m, e = x.man_exp()
    m, e = int(m), int(e)
    return Fraction(m * 2 ** e) if e >= 0 else Fraction(m, 2 ** (-e))


def dec(x, digits, up):
    """Decimal string of an exact ball (radius zero) rounded down or up."""
    fr = exact_fraction(x)
    getcontext().prec = digits + 10
    q = Decimal(fr.numerator) / Decimal(fr.denominator)
    getcontext().rounding = ROUND_CEILING if up else ROUND_FLOOR
    # guard against the rounding of the division above
    q = q + (Decimal(10) ** (q.adjusted() - digits - 5)) * (1 if up else -1)
    return str(q.quantize(Decimal(10) ** (q.adjusted() - digits + 1)))


def lo_hi(x, digits=25):
    return dec(arb(x.lower()), digits, False), dec(arb(x.upper()), digits, True)


class Disc:
    def __init__(self, b):
        self.b = b
        self.index = b["index"]
        self.Hc = float.fromhex(b["Hc"])
        self.delta = float.fromhex(b["delta"])
        self.rho = b["rho"]
        self.theta = arb(b["theta"])
        self.r_min = arb(b["r_min"])
        self.r_max = arb(b["r_max"])
        self.lam = [from_fixed(int(n), b["B"]) for n in b["lam"]]
        self.d1 = dpoly(self.lam)
        self.d2 = dpoly(self.d1)
        self.E = self.r_min / self.theta
        self.lo = self.Hc - self.rho * self.delta        # doubles; the covered t-interval is
        self.hi = self.Hc + self.rho * self.delta        # recomputed rigorously where needed

    def t_of(self, H):
        """Ball containing (H - Hc)/delta for a double H."""
        return (arb(H) - arb(self.Hc)) / arb(self.delta)

    def H_of(self, t):
        return arb(self.Hc) + arb(self.delta) * t

    # enclosures of lam, lam', lam'' (derivatives in t) of the true branch on [t1, t2]
    def _err(self, t1, t2, k):
        T = max(abs(t1), abs(t2))
        assert T < 1
        one_minus = 1 - arb(T)
        return unit() * (self.E * (1, 1, 2)[k] / one_minus ** k)

    def lam_on(self, t1, t2):
        return horner(self.lam, ball(t1, t2)) + self._err(t1, t2, 0)

    def d1_on(self, t1, t2):
        return horner(self.d1, ball(t1, t2)) + self._err(t1, t2, 1)

    def d2_on(self, t1, t2):
        return horner(self.d2, ball(t1, t2)) + self._err(t1, t2, 2)

    def set_functionals(self, f):
        self.S = [ball_from_json(x) for x in f["S"]]
        self.S1 = dpoly(self.S)
        self.S2 = dpoly(self.S1)
        self.G = [ball_from_json(x) for x in f["G"]]
        self.epsS, self.epsG = arb(f["epsS"]), arb(f["epsG"])

    def _errS(self, t1, t2, k):
        T = max(abs(t1), abs(t2))
        assert T < 1
        return unit() * (self.epsS * (1, 1, 2)[k] / (1 - arb(T)) ** k)

    def S_on(self, t1, t2, k=0):
        return horner((self.S, self.S1, self.S2)[k], ball(t1, t2)) + self._errS(t1, t2, k)

    def G_on(self, t1, t2):
        return horner(self.G, ball(t1, t2)) + unit() * self.epsG

    def E_on(self, t1, t2):
        return self.lam_on(t1, t2) * self.S_on(t1, t2) - self.G_on(t1, t2) / 4

    def E1_on(self, t1, t2):
        """E' = lam' S/2 + lam S' (derivatives in t)."""
        return self.d1_on(t1, t2) * self.S_on(t1, t2) / 2 + self.lam_on(t1, t2) * self.S_on(t1, t2, 1)

    def E2_on(self, t1, t2):
        return (self.d2_on(t1, t2) * self.S_on(t1, t2) / 2 + 3 * self.d1_on(t1, t2) * self.S_on(t1, t2, 1) / 2
                + self.lam_on(t1, t2) * self.S_on(t1, t2, 2))

    def sign_d1(self, t1, t2):
        x = self.d1_on(t1, t2)
        return 1 if x > 0 else (-1 if x < 0 else 0)

    def classify(self, t1, t2, f1=None, minw=2.0 ** -40):
        """Partition of [t1, t2] into intervals labelled +1, -1 (sign of f1, by default lam')
        or 0 (undecided)."""
        if f1 is None:
            f1 = self.d1_on
        out = []
        stack = [(t1, t2)]
        while stack:
            a, b = stack.pop()
            x = f1(a, b)
            s = 1 if x > 0 else (-1 if x < 0 else 0)
            if s != 0 or b - a <= minw:
                out.append([a, b, s])
            else:
                m = 0.5 * (a + b)
                stack.append((m, b))
                stack.append((a, m))
        merged = []
        for a, b, s in out:
            if merged and merged[-1][2] == s:
                merged[-1][1] = b
            else:
                merged.append([a, b, s])
        return merged


def load(certdir, boundsdir, last=None):
    """The verified discs of the chain, in order.  Every disc of the directory has to be present and
    verified, unless `last` is given: then the discs 0..last are used and the others are ignored.
    Every bound file has to carry the checksum of the certificate of its disc in certdir."""
    names = sorted(f for f in os.listdir(boundsdir) if f.startswith("disc_") and f.endswith(".json"))
    discs = []
    for k, name in enumerate(names):
        if last is not None and k > last:
            break
        path = os.path.join(boundsdir, name)
        with open(path) as f:
            b = json.load(f)
        if b["index"] != k:
            raise ValueError(f"the bound file of disc {k} is missing")
        if not b["ok"]:
            raise ValueError(f"disc {k} is not verified (use --last to analyze the discs before it)")
        D = Disc(b)
        D.path = path
        D.cert_sha256 = file_sha256(os.path.join(certdir, name + ".gz"))
        check_tie(b, D.cert_sha256, what=name)
        fn = os.path.join(boundsdir, "func_" + name[5:])
        if os.path.exists(fn):
            with open(fn) as f:
                fb = json.load(f)
            check_tie(fb, D.cert_sha256, path, what="func_" + name[5:])
            D.set_functionals(fb)
        discs.append(D)
    if last is not None and len(discs) != last + 1:
        raise ValueError(f"the discs 0..{last} are not all present")
    # one strip, one norm and one covered fraction for the whole chain, centers increasing
    for A, B in zip(discs, discs[1:]):
        assert all(A.b[key] == B.b[key] for key in ("h", "theta", "rho", "M")), "discs with different parameters"
        assert A.Hc < B.Hc and A.lo < B.lo and A.hi < B.hi, "the discs are not ordered"
    return discs


def match(certdir, A, B, cache):
    """Check that the solutions of the discs A and B agree at the height B.Hmatch."""
    Hm = float.fromhex(B.b["Hmatch"])
    tA, tB = A.t_of(Hm), B.t_of(Hm)
    assert abs(tA) < 1 and abs(tB) < 1
    vals = []
    for D, t in ((A, tA), (B, tB)):
        if D.index not in cache:
            cache.clear() if len(cache) > 2 else None
            c = load_cert(os.path.join(certdir, f"disc_{D.index:04d}.json.gz"))
            # the certificate has to be the one that was verified
            assert c["sha256"] == D.cert_sha256
            assert c["Hc"] == D.Hc and c["delta"] == D.delta and float(c["h"]).hex() == D.b["h"]
            assert c["theta"] == D.b["theta"] and c["M"] == D.b["M"]
            cache[D.index] = cert_rows(c)
        rows, lam = cache[D.index]
        assert [x.mid() for x in lam] == [x.mid() for x in D.lam]
        v = [arb(0)] * len(rows[0])
        for j in range(len(rows) - 1, -1, -1):
            v = [v[k] * t + rows[j][k] for k in range(len(v))]
        vals.append((v, horner(lam, t)))
    (vA, lA), (vB, lB) = vals
    assert len(vA) == len(vB)
    dist = abs(vA[0] - vB[0])
    for k in range(1, len(vA)):
        dist += 2 * k * abs(vA[k] - vB[k])
    dist += A.theta * abs(lA - lB)
    ok = bool(dist + A.r_min <= B.r_max)
    return Hm, dist, ok


def analyze(certdir, boundsdir, last=None, log=print, check_match=True):
    discs = load(certdir, boundsdir, last)
    n = len(discs)
    log(f"{n} verified discs, Hc from 0 to {discs[-1].Hc!r}")
    # the solution of disc 0 at H = 0 solves lam |D| f = f with |lam - 1| < 1/2, so it is (cos(u)/2, 1)
    D0 = discs[0]
    assert D0.Hc == 0.0 and abs(D0.lam[0] - 1) + D0.E < arb(1) / 2
    assert all(D.b["cdev"] < 1 for D in discs), "positivity of lam - 2w is not verified"
    res = dict(n_discs=n, matches=[])
    # 0. the linearization on odd functions (odd.py): the bound has to hold on every disc
    odd = []
    for D in discs:
        fn = os.path.join(boundsdir, f"odd_{D.index:04d}.json")
        if not os.path.exists(fn):
            odd = None
            break
        with open(fn) as f:
            o = json.load(f)
        check_tie(o, D.cert_sha256, D.path, what=f"odd bound of disc {D.index}")
        assert o["Hc"] == D.b["Hc"] and o["delta"] == D.b["delta"] and o["N"] == D.b["N"]
        assert o["r_min"] == D.b["r_min"] and o["lam"] == D.b["lam"], "the odd bound belongs to other data"
        assert o["ok"] and o["pert"] < 1, f"the bound on odd functions fails on disc {D.index}"
        odd.append(o)
    res["odd_verified"] = odd is not None
    if odd is not None:
        res["odd_kappa_max"] = max(o["kappa"] for o in odd)
        log(f"kernel on odd functions verified on all discs (kappa_o <= {res['odd_kappa_max']:.1f})")
    # 1. matching and 2. coverage
    cache = {}
    for i in range(1, n):
        A, B = discs[i - 1], discs[i]
        Hm = float.fromhex(B.b["Hmatch"])
        tA, tB = A.t_of(Hm), B.t_of(Hm)
        assert abs(tA) <= arb(A.rho) and abs(tB) <= arb(B.rho), f"matching point of disc {i} is not covered"
        if check_match:
            Hm, dist, ok = match(certdir, A, B, cache)
            assert ok, f"discs {i - 1} and {i} do not match"
            res["matches"].append(dict(i=i, Hm=Hm.hex(), dist=float(dist.upper()), r_max=float(B.r_max.lower())))
    log("matching and coverage verified")
    # 3. signs of lam' (and of E') on the pieces [cut_i, cut_{i+1}]; cut_i is a point of the
    #    overlap of the discs i-1 and i at which both functions have a definite sign
    energy = all(hasattr(D, "S") for D in discs)
    funcs = [("lam", lambda D: D.d1_on, lambda D: D.d2_on)]
    if energy:
        funcs.append(("E", lambda D: D.E1_on, lambda D: D.E2_on))
    cuts = [0.0]
    for i in range(1, n):
        A, B = discs[i - 1], discs[i]
        Hm = float.fromhex(B.b["Hmatch"])
        lo, hi = B.lo, A.hi
        chosen = None
        for frac in (0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6):
            Hx = Hm if frac == 0.5 else lo + frac * (hi - lo)
            okx = True
            for D in (A, B):
                t = D.t_of(Hx)
                tl, th = float(t.lower()), float(t.upper())
                tl, th = min(tl, th) - 1e-12, max(tl, th) + 1e-12
                if not (abs(tl) <= D.rho and abs(th) <= D.rho):
                    okx = False
                    continue
                for _, f1, _ in funcs:
                    x = f1(D)(tl, th)
                    if not (x > 0 or x < 0):
                        okx = False
            if okx:
                chosen = Hx
                break
        assert chosen is not None, f"no cut between discs {i - 1} and {i}"
        cuts.append(chosen)
    last_disc = discs[-1]
    H_end = last_disc.Hc + 0.999 * last_disc.rho * last_disc.delta
    # close to the highest wave delta is only a few dozen units in the last place of H, and the
    # rounding of the sum can leave the disc: step back to a double inside it
    while not float(last_disc.t_of(H_end).upper()) + 1e-13 <= last_disc.rho:
        H_end = math.nextafter(H_end, 0.0)
    cuts.append(H_end)
    res["H_end"] = H_end.hex()
    # a decimal number that is not larger than H_end, for the statement of the result
    res["H_end_decimal"] = str(Decimal(H_end).quantize(Decimal(1).scaleb(-15), rounding=ROUND_FLOOR))
    assert Decimal(res["H_end_decimal"]) <= Decimal(H_end)
    res["cuts"] = [x.hex() for x in cuts]
    for name, f1, f2 in funcs:
        zeros, pieces = [], []
        prev_sign = None
        for i, D in enumerate(discs):
            ta, tb = D.t_of(cuts[i]), D.t_of(cuts[i + 1])
            t1 = float(ta.lower()) - 1e-13 if i > 0 else 0.0
            t2 = float(tb.upper()) + 1e-13
            assert -D.rho <= t1 < t2 <= D.rho, f"piece {i} is outside the covered interval"
            segs = D.classify(t1, t2, f1(D))
            if i == 0:
                # f'(0) = 0 exactly; f'' > 0 on the first (undecided) interval gives f' > 0 on it
                assert segs[0][2] == 0 and segs[0][0] == 0.0
                assert f2(D)(segs[0][0], segs[0][1]) > 0, "f'' > 0 near H = 0 could not be verified"
                segs[0][2] = 1
                if len(segs) > 1 and segs[1][2] == 1:
                    segs[1][0] = segs[0][0]
                    segs.pop(0)
            for k, (a, b, sg) in enumerate(segs):
                if sg != 0:
                    assert prev_sign in (None, sg) or (k > 0 and segs[k - 1][2] == 0), f"sign jump in disc {i}"
                    prev_sign = sg
                    continue
                assert 0 < k < len(segs) - 1, f"undecided interval at the boundary of piece {i}"
                sl, sr = segs[k - 1][2], segs[k + 1][2]
                d2 = f2(D)(a, b)
                assert sl * sr == -1 and ((d2 > 0 and sr == 1) or (d2 < 0 and sr == -1)), f"no simple zero in disc {i}"
                Hlo, Hhi = D.H_of(arb(a)), D.H_of(arb(b))
                z = dict(disc=i, kind="max" if sr == -1 else "min", t=[a, b],
                         H=[dec(arb(Hlo.lower()), 30, False), dec(arb(Hhi.upper()), 30, True)],
                         lam=list(lo_hi(D.lam_on(a, b), 30)),
                         d2=list(lo_hi(d2 / arb(D.delta) ** 2, 8)))
                if energy:
                    z["E"] = list(lo_hi(D.E_on(a, b), 30))
                    z["S"] = list(lo_hi(D.S_on(a, b), 30))
                    if name == "lam":
                        # sign of S' at the fold: the eigenvalue of the linearization that vanishes
                        # at the fold has derivative of the sign of -lam'' S'
                        S1 = D.S_on(a, b, 1)
                        assert S1 > 0 or S1 < 0, f"sign of S' at the fold in disc {i} is undecided"
                        z["dS_sign"] = 1 if S1 > 0 else -1
                        z["index_step"] = 1 if (S1 > 0) == (d2 > 0) else -1
                    else:
                        x = D.d1_on(a, b)
                        assert x > 0 or x < 0
                        z["dlam_sign"] = 1 if x > 0 else -1
                zeros.append(z)
            pieces.append(dict(disc=i, H0=cuts[i].hex(), H1=cuts[i + 1].hex(), signs=[[a, b, sg] for a, b, sg in segs]))
        res["zeros_" + name] = zeros
        res["pieces_" + name] = pieces
        log(f"d{name}/dH has exactly {len(zeros)} zeros in (0, {res['H_end_decimal']}], all simple:")
        for k, z in enumerate(zeros):
            extra = ""
            if "index_step" in z:
                extra = f"  index step {z['index_step']:+d}"
            if "E" in z:
                extra += f"  E in [{z['E'][0]}, {z['E'][1]}]"
            log(f"  {k + 1}: {z['kind']}  H in [{z['H'][0]}, {z['H'][1]}]  lam in [{z['lam'][0]}, {z['lam'][1]}]{extra}")
    return res


def check_statement(res, folds):
    """Raises an error unless the result of analyze() is the statement of the theorems of the paper with
    the given number of folds: the linearization on odd functions is verified on every disc; lam' has
    exactly `folds` zeros, maxima and minima of lam in turn, starting with a maximum, the index
    increases by one at each, and S' is negative at the maxima and positive at the minima; E' has
    exactly `folds` zeros, maxima and minima of E in turn, starting with a maximum; and the enclosures
    are ordered as H^E_1 < H_1 < H^E_2 < H_2 < ..."""
    def need(cond, text):
        if not cond:
            raise ValueError("the statement with %d folds does not hold: %s" % (folds, text))
    need(res.get("odd_verified") is True, "the bound on odd functions is missing on some disc")
    zl, zE = res.get("zeros_lam", []), res.get("zeros_E", [])
    need(len(zl) == folds, "%d zeros of lam'" % len(zl))
    need(len(zE) == folds, "%d zeros of E'" % len(zE))
    for j in range(folds):
        kind = "max" if j % 2 == 0 else "min"
        need(zl[j]["kind"] == kind and zE[j]["kind"] == kind, "extremum %d is not a %s" % (j + 1, kind))
        need(zl[j].get("index_step") == 1, "index step at fold %d" % (j + 1))
        need(zl[j].get("dS_sign") == (-1 if j % 2 == 0 else 1), "sign of S' at fold %d" % (j + 1))
        need(arb(zE[j]["H"][1]) < arb(zl[j]["H"][0]), "H^E_%d < H_%d" % (j + 1, j + 1))
        if j + 1 < folds:
            need(arb(zl[j]["H"][1]) < arb(zE[j + 1]["H"][0]), "H_%d < H^E_%d" % (j + 1, j + 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("certdir")
    ap.add_argument("boundsdir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--last", type=int, default=None)
    ap.add_argument("--prec", type=int, default=256)
    ap.add_argument("--no-match", action="store_true")
    ap.add_argument("--folds", type=int, default=None,
                    help="fail unless the result is the statement of the theorems with this number of folds")
    a = ap.parse_args()
    ctx.prec = a.prec
    res = analyze(a.certdir, a.boundsdir, last=a.last, check_match=not a.no_match)
    if a.folds is not None:
        check_statement(res, a.folds)
        print(f"the statement with {a.folds} folds and {a.folds} critical points of the energy holds")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
