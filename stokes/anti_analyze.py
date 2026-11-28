"""The linearization on antiperiodic functions along the branch: singular heights and index.

Input: the certificates and bounds of a chain, and the files ape_XXXX.json, apo_XXXX.json of
anti.py.  On disc i and for each of the two sectors (even, odd) these contain a polynomial mub_i(t)
and a number err_i with |mu_i(t) - mub_i(t)| <= err_i for |t| <= 1, where mu_i is analytic and, for
real t, vanishes exactly if the linearization L at the height H(t) has a nontrivial kernel in the
sector; the kernel is then one-dimensional.  They also contain a polynomial sb_i(t) with
|<nu, g> - sb_i| <= 2 ||nu||_Y err_i.

As in analyze.py, [0, H_end] is divided into pieces, one in each disc, at points where mu has a
definite sign in both neighbouring discs, and the sign of mu is determined on a partition of every
piece.  On the exceptional intervals mu' has a definite sign (Cauchy's estimate) and mu has opposite
signs on the two sides, so there is exactly one zero, and it is simple.  At such a zero the eigenvalue
of L that vanishes has a derivative of the sign of -mu' <nu, g>, so the number of negative eigenvalues
in the sector increases by one if mu' <nu, g> > 0 on the interval and decreases by one if it is
negative.

Output: the zeros in each sector with enclosures of the height, and the index steps.
"""
import argparse
import json
import math
import os

from flint import arb, ctx

from .cert import ball_from_json, check_tie
from .analyze import load, ball, horner, dpoly, dec, lo_hi, unit


class Sector:
    """The data of one sector on one disc."""

    def __init__(self, D, a):
        check_tie(a, D.cert_sha256, D.path, what=f"antiperiodic bound of disc {D.index}")
        assert a["Hc"] == D.b["Hc"] and a["delta"] == D.b["delta"] and a["N"] == D.b["N"]
        assert a["r_min"] == D.b["r_min"] and a["lam"] == D.b["lam"], "the bound belongs to other data"
        assert a["ok"] and a["pert"] < 1, f"the antiperiodic bound fails on disc {D.index}"
        self.D = D
        self.mu = [ball_from_json(x) for x in a["mu"]]
        self.mu1 = dpoly(self.mu)
        self.s = [ball_from_json(x) for x in a["s"]]
        self.err = arb(a["err"])
        self.errs = 2 * arb(a["nuY"]) * self.err
        self.kappa = a["kappa"]

    def mu_on(self, t1, t2):
        return horner(self.mu, ball(t1, t2)) + unit() * self.err

    def mu1_on(self, t1, t2):
        T = max(abs(t1), abs(t2))
        assert T < 1
        return horner(self.mu1, ball(t1, t2)) + unit() * (self.err / (1 - arb(T)))

    def s_on(self, t1, t2):
        return horner(self.s, ball(t1, t2)) + unit() * self.errs


def definite(x):
    return 1 if x > 0 else (-1 if x < 0 else 0)


def analyze_sector(discs, secs, H_end, log=print):
    n = len(discs)
    # cuts in the overlaps at which mu is nonzero in both discs
    cuts = [0.0]
    for i in range(1, n):
        A, B = discs[i - 1], discs[i]
        Hm = float.fromhex(B.b["Hmatch"])
        lo, hi = B.lo, A.hi
        chosen = None
        for frac in (0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.1, 0.9):
            Hx = Hm if frac == 0.5 else lo + frac * (hi - lo)
            okx = True
            for D, S in ((A, secs[i - 1]), (B, secs[i])):
                t = D.t_of(Hx)
                tl, th = float(t.lower()), float(t.upper())
                tl, th = min(tl, th) - 1e-12, max(tl, th) + 1e-12
                if not (abs(tl) <= D.rho and abs(th) <= D.rho) or definite(S.mu_on(tl, th)) == 0:
                    okx = False
            if okx:
                chosen = Hx
                break
        assert chosen is not None, f"no cut between discs {i - 1} and {i}"
        cuts.append(chosen)
    cuts.append(H_end)
    zeros = []
    for i, (D, S) in enumerate(zip(discs, secs)):
        ta, tb = D.t_of(cuts[i]), D.t_of(cuts[i + 1])
        t1 = float(ta.lower()) - 1e-13 if i > 0 else 0.0
        t2 = float(tb.upper()) + 1e-13
        assert -D.rho <= t1 < t2 <= D.rho, f"piece {i} is outside the covered interval"
        segs = D.classify(t1, t2, S.mu_on)
        for k, (a, b, sg) in enumerate(segs):
            if sg != 0:
                continue
            assert 0 < k < len(segs) - 1, f"undecided interval at the boundary of piece {i}"
            sl, sr = segs[k - 1][2], segs[k + 1][2]
            d1 = S.mu1_on(a, b)
            assert sl * sr == -1 and definite(d1) == sr, f"no simple zero in disc {i}"
            sv = S.s_on(a, b)
            assert definite(sv) != 0, f"the sign of <nu, g> at the zero in disc {i} is undecided"
            Hlo, Hhi = D.H_of(arb(a)), D.H_of(arb(b))
            zeros.append(dict(disc=i, t=[a, b],
                              H=[dec(arb(Hlo.lower()), 30, False), dec(arb(Hhi.upper()), 30, True)],
                              lam=list(lo_hi(D.lam_on(a, b), 30)),
                              index_step=definite(d1) * definite(sv)))
        # the signs on the two sides of every sign change were handled above; two neighbouring
        # definite intervals of different sign cannot occur because classify merges equal signs
        for k in range(1, len(segs)):
            assert segs[k - 1][2] == 0 or segs[k][2] == 0, f"sign jump in disc {i}"
    return zeros, cuts


def check_statement(res, zeros):
    """Raises an error unless the result is the statement of the theorem of the paper: L is singular on
    even antiperiodic functions at exactly `zeros` heights, the index increases by one at each, L is
    nowhere singular on odd antiperiodic functions, and the heights are ordered as
    H^P_1 < H^E_1 < H_1 < H^P_2 < H^E_2 < H_2 < ...  (disjoint enclosures)."""
    def need(cond, text):
        if not cond:
            raise ValueError("the statement with %d heights does not hold: %s" % (zeros, text))
    need(len(res["zeros_e"]) == zeros, "%d singular heights on even functions" % len(res["zeros_e"]))
    need(all(z["index_step"] == 1 for z in res["zeros_e"]), "an index step that is not +1")
    need(len(res["zeros_o"]) == 0, "%d singular heights on odd functions" % len(res["zeros_o"]))
    order = []
    for k in range(1, zeros + 1):
        order += [f"even antiperiodic {k}", f"energy {k}", f"fold {k}"]
    need(res["order"] == order, "order of the heights: " + ", ".join(res["order"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("certdir")
    ap.add_argument("boundsdir")
    ap.add_argument("--summary", required=True, help="summary of analyze.py (for H_end and the folds)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--last", type=int, default=None)
    ap.add_argument("--prec", type=int, default=256)
    ap.add_argument("--zeros", type=int, default=None,
                    help="fail unless the result is the statement of the theorem with this number of heights")
    a = ap.parse_args()
    if not __debug__:
        raise SystemExit("the checks of this program are assert statements; do not run it with -O")
    ctx.prec = a.prec
    with open(a.summary) as f:
        summ = json.load(f)
    discs = load(a.certdir, a.boundsdir, a.last)
    # the end of the range as in analyze.py
    last_disc = discs[-1]
    H_end = last_disc.Hc + 0.999 * last_disc.rho * last_disc.delta
    while not float(last_disc.t_of(H_end).upper()) + 1e-13 <= last_disc.rho:
        H_end = math.nextafter(H_end, 0.0)
    if len(discs) == summ["n_discs"]:
        assert H_end == float.fromhex(summ["H_end"])
        H_end_decimal = summ["H_end_decimal"]
    else:
        print(f"only the first {len(discs)} of {summ['n_discs']} discs are used")
        H_end_decimal = repr(H_end)
        summ = dict(summ, H_end_decimal=H_end_decimal,
                    zeros_lam=[z for z in summ["zeros_lam"] if z["disc"] < len(discs)],
                    zeros_E=[z for z in summ["zeros_E"] if z["disc"] < len(discs)])
    res = dict(n_discs=len(discs), H_end=H_end.hex(), H_end_decimal=H_end_decimal)
    special = []
    for key, name in (("zeros_lam", "fold"), ("zeros_E", "energy")):
        for k, z in enumerate(summ.get(key, [])):
            special.append((z["H"][0], z["H"][1], f"{name} {k + 1}"))
    for sec, label in (("e", "even"), ("o", "odd")):
        secs = []
        for D in discs:
            with open(os.path.join(a.boundsdir, f"ap{sec}_{D.index:04d}.json")) as f:
                bound = json.load(f)
            assert bound["sector"] == sec and bound["index"] == D.index, "the bound belongs to another disc or parity"
            secs.append(Sector(D, bound))
        zeros, cuts = analyze_sector(discs, secs, H_end)
        res["zeros_" + sec] = zeros
        res["cuts_" + sec] = [x.hex() for x in cuts]
        res["kappa_max_" + sec] = max(S.kappa for S in secs)
        print(f"{label} antiperiodic functions: kernel at most one-dimensional on all discs "
              f"(kappa <= {res['kappa_max_' + sec]:.1f}); singular at exactly {len(zeros)} heights in "
              f"(0, {summ['H_end_decimal']}]:")
        for k, z in enumerate(zeros):
            Hm = (float(z["H"][0]) + float(z["H"][1])) / 2
            print(f"  {k + 1}: H in [{z['H'][0]}, {z['H'][1]}]  steepness {Hm / (2 * math.pi):.10f}  "
                  f"index step {z['index_step']:+d}")
            special.append((z["H"][0], z["H"][1], f"{label} antiperiodic {k + 1}"))
    # the intervals of all special heights are disjoint
    special.sort(key=lambda x: float(x[0]))
    for (a0, a1, na), (b0, b1, nb) in zip(special, special[1:]):
        assert arb(a1) < arb(b0), f"the intervals of {na} and {nb} overlap"
    res["order"] = [x[2] for x in special]
    print("order of the special heights: " + ", ".join(res["order"]))
    if a.zeros is not None:
        check_statement(res, a.zeros)
        print(f"the statement with {a.zeros} singular heights on even antiperiodic functions holds")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
