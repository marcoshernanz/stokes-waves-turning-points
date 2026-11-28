"""Numbers and tables of the paper, generated from the results of the analysis.

Reads data/summary_<chain>.json (stokes.analyze), data/bounds_<chain>/disc_*.json
(stokes.verify_chain), data/run_<chain>.json (parameters and timings of the run), data/anti_<chain>.json
(stokes.anti_analyze), the files ape_*.json, apo_*.json of stokes.anti, and data/bloch_p with data/bounds_p and
data/bounds_q (stokes.bloch_run and the discs in the variable u), and writes
paper/generated/results.tex and paper/generated/table_*.tex.

    python paper/make_tables.py [--chain b] [--data DIR]

Every bound file that is read must carry the checksum of its certificate as listed in data/certs.sha256,
and a stamp of the code they were computed with: one stamp for the files of data/bloch_p that hold bounds
(small.json and the files of intervals) and one for all other bound files.  The first must be the stamp of the last entry of
"later" in the file code.json of the results whose stages include bloch, or of its main commit if there is none,
and the second the stamp of its main commit.  With --data the results are read
from DIR (for instance the output directory of experiments/recompute.py) in place of data.  The
certificates, their checksums, the parameters of the construction of the chains (data/run_*.json,
data/bloch_p/run.json) and the logs of the covering runs are always those of data.  The summaries of the
analysis programs must be the outputs of the runs recorded in tasks.jsonl of the directory of the results
(experiments/recompute.py), computed from the bound files that are there.  The computing times are sums of
the elapsed times of the tasks without the sleep of the machine (pauses.json, experiments/pauses.py).
"""
import argparse
import json

if not __debug__:
    raise SystemExit("the checks of this script are assert statements; do not run it with -O")
import math
import os
import sys
from decimal import Decimal, getcontext, ROUND_FLOOR, ROUND_CEILING, ROUND_HALF_EVEN

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "generated")
DATA = os.path.join(ROOT, "data")          # directory of the results, see --data
STAMPS = {"main": set(), "bloch": set()}   # the stamps of the code found in the bound files, see tied
PAUSES = {}                                # sleep of the machine inside the time of a task, see load()


def cert_sums():
    """The checksums of the certificates: {"data/certs_b/disc_0000.json.gz": sha256, ...}."""
    sums = {}
    with open(os.path.join(ROOT, "data", "certs.sha256")) as f:
        for line in f:
            h, name = line.split()
            sums[name] = h
    return sums


def load(*parts):
    """A bound file of the directory of the results.  Its field `seconds` is the elapsed time of the task
    that wrote it; the seconds in which the machine was asleep (pauses.json of the directory, written by
    experiments/pauses.py) are taken off, so that the sums of the times count running processes only."""
    with open(os.path.join(DATA, *parts)) as f:
        rec = json.load(f)
    pause = PAUSES.get("/".join(parts), 0)
    if pause:
        assert 0 < pause < rec["seconds"]
        rec["seconds"] -= pause
    return rec


def tied(rec, chain, index, sums, what, group="main"):
    """Checks that the record of a bound belongs to the certificate of this disc and notes its code.
    The group is "bloch" for the bounds that stokes.bloch_run writes (small.json and the intervals) and
    "main" for all others.  The two groups were computed in different calls of experiments/recompute.py."""
    name = f"data/certs_{chain}/disc_{index:04d}.json.gz"
    assert rec.get("cert_sha256") == sums[name], f"{what} of {name}: not computed from the recorded certificate"
    assert rec.get("code"), f"{what} of {name}: no stamp of the code"
    STAMPS[group].add(rec["code"])

# highest wave: steepness and speed computed by Dyachenko, Hur and Silantyev (2023), Section 4
S_EXT = Decimal("0.14106348397993608209382275")
C_EXT = Decimal("1.092285048586537534852655600804383")
PI = Decimal("3.14159265358979323846264338327950288419716939937510")

WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
         "twelve", "thirteen", "fourteen", "fifteen", "sixteen"]


def interval(lo, hi, extra=2, maxdigits=19):
    """LaTeX string for the interval [lo, hi] (decimal strings): common digits followed by the
    next digits of the two endpoints, rounded outwards.  At most maxdigits decimals are shown."""
    getcontext().prec = 60
    lo, hi = Decimal(lo), Decimal(hi)
    assert lo <= hi and lo > 0
    a, b = f"{lo:.40f}", f"{hi:.40f}"
    n = 0
    while n < len(a) and a[n] == b[n]:
        n += 1
    assert n < 40, "the endpoints agree to too many digits"
    digits = min(n - a.index(".") - 1 + extra, maxdigits)        # digits after the point that are shown
    assert digits > 0
    q = Decimal(1).scaleb(-digits)
    lo_s = str(lo.quantize(q, rounding=ROUND_FLOOR))
    hi_s = str(hi.quantize(q, rounding=ROUND_CEILING))
    assert lo_s != hi_s
    m = 0
    while lo_s[m] == hi_s[m]:
        m += 1
    m = min(m, len(lo_s) - 2)
    return f"{lo_s[:m]}_{{{lo_s[m:]}}}^{{{hi_s[m:]}}}"


def mid(lo, hi, digits):
    """The midpoint of [lo, hi] rounded to `digits` decimals, if the rounding is the same for both ends."""
    getcontext().prec = 60
    q = Decimal(1).scaleb(-digits)
    a = Decimal(lo).quantize(q, rounding=ROUND_HALF_EVEN)
    b = Decimal(hi).quantize(q, rounding=ROUND_HALF_EVEN)
    assert a == b, (lo, hi, digits)
    return str(a)


def scaled(lo, hi, factor, digits):
    getcontext().prec = 60
    return mid(str(Decimal(lo) * factor), str(Decimal(hi) * factor), digits)


def scaled_best(lo, hi, factor, maxdigits):
    """As scaled, with the largest number of digits up to maxdigits for which both ends round alike."""
    for digits in range(maxdigits, 0, -1):
        try:
            return scaled(lo, hi, factor, digits)
        except AssertionError:
            pass
    raise AssertionError("the enclosure is too wide")


def dec_floor(x, digits):
    """The double x, converted exactly, rounded down to the given number of decimals."""
    return str(Decimal(x).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_FLOOR))


def dec_ceil(x, digits):
    """The double x, converted exactly, rounded up to the given number of decimals."""
    return str(Decimal(x).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_CEILING))


def sci(x, digits=1):
    """LaTeX for a positive float in scientific notation."""
    e = math.floor(math.log10(x))
    m = x / 10 ** e
    ms = f"{m:.{digits}f}"
    if ms.startswith("10"):
        ms, e = f"{1:.{digits}f}", e + 1
    return f"{ms}\\times10^{{{e}}}"


def sci_up(x, digits=1):
    """Scientific notation of an upper bound of x."""
    e = math.floor(math.log10(x))
    m = math.ceil(x / 10 ** e * 10 ** digits * (1 + 1e-12)) / 10 ** digits
    if m >= 10:
        m, e = 1.0, e + 1
    return f"{m:.{digits}f}\\times10^{{{e}}}"


def sci_down(x, digits=1):
    """Scientific notation of a lower bound of the positive number x."""
    e = math.floor(math.log10(x))
    m = math.floor(x / 10 ** e * 10 ** digits * (1 - 1e-12)) / 10 ** digits
    return f"{m:.{digits}f}\\times10^{{{e}}}"


def bloch(macros, HP1_upper, H_end, sums):
    """Macros and the table for the instability of the lower waves (stokes.bloch_run)."""
    import re
    from fractions import Fraction as Fr
    B = os.path.join(DATA, "bloch_p")
    with open(os.path.join(B, "small.json")) as f:
        small = json.load(f)
    with open(os.path.join(B, "summary.json")) as f:
        summ = json.load(f)
    with open(os.path.join(B, "chain.json")) as f:
        links = json.load(f)
    with open(os.path.join(ROOT, "data", "bloch_p", "run.json")) as f:
        run = json.load(f)
    tied(small, "p", 0, sums, "small heights", "bloch")
    assert small["ok"] and summ["ok"] and small["rho"] == 0.09375 and small["D9"] == "-1/4"
    assert small["sign"]["upper"] < 0 and small["sign"]["low"] < 1e-90
    ivs = summ["intervals"]
    lo = [Fr(float.fromhex(d["xc"])) - Fr(float.fromhex(d["rad"])) for d in ivs]
    hi = [Fr(float.fromhex(d["xc"])) + Fr(float.fromhex(d["rad"])) for d in ivs]
    # the intervals, rounded inward to six digits, cover [3/32, reach]
    q = 10 ** 6
    lo6 = [Fr(math.ceil(x * q), q) for x in lo]
    hi6 = [Fr(math.floor(x * q), q) for x in hi]
    reach = Fr(math.floor(hi6[-1] * 10 ** 4), 10 ** 4)
    assert lo6[0] <= Fr(3, 32) and all(lo6[i + 1] <= hi6[i] for i in range(len(ivs) - 1)) and reach <= hi6[-1]
    assert Fr(Decimal(HP1_upper)) < reach, "the intervals do not reach the first period doubling point"
    # the discs in the variable u
    bounds = {}
    for name in ("p", "q"):
        d = os.path.join(DATA, f"bounds_{name}")
        for fn in sorted(os.listdir(d)):
            b = load(f"bounds_{name}", fn)
            tied(b, name, b["index"], sums, "disc")
            bounds[(f"certs_{name}", b["index"])] = b
    assert all((l["chain"], l["disc"]) in bounds and bounds[(l["chain"], l["disc"])]["ok"] for l in links)
    assert len(links) == 8

    def end(l, sign):
        return Fr(l["Hc"]) + sign * Fr(l["delta"])

    # hypotheses of the lemma on the discs in u: below H_end, and positive except for the disc 0
    assert all(end(l, 1) < Fr(H_end) for l in links)
    assert all(end(l, -1) > 0 for l in links if (l["chain"], l["disc"]) != ("certs_p", 0))
    chain_of = run["chains"]
    # each interval of the summary is a line of the files of intervals with the same bounds, and that line
    # was computed from the certificate of its disc (the summary itself is tied to these files by the
    # record of `bloch check` in tasks.jsonl)
    lines = {}
    for fn in sorted(set(d["file"] for d in ivs)):
        with open(os.path.join(B, fn)) as f:
            for line in f:
                rec = json.loads(line)
                assert rec["chain"] == chain_of[fn], f"{fn}: computed with another chain than run.json says"
                tied(rec, rec["chain"][-1], rec["disc"], sums, "interval", "bloch")
                assert (fn, rec["xc"], rec["rad"]) not in lines
                lines[(fn, rec["xc"], rec["rad"])] = rec
    for d in ivs:
        rec = lines[(d["file"], d["xc"], d["rad"])]
        assert rec["ok"] and rec["disc_upper"] < 0
        assert all(rec[k] == d[k] for k in ("mu", "disc", "N", "kappa", "eps", "r", "growth_lower", "sigma")), \
            f"interval at {d['xc']} of {d['file']}: the summary does not agree with the file of intervals"
    used = set((chain_of[d["file"]], d["disc"]) for d in ivs) | {("certs_p", 0)}
    for i, d in enumerate(ivs):       # each interval lies in the disc that was used for it
        l = [l for l in links if (l["chain"], l["disc"]) == (chain_of[d["file"]], d["disc"])][0]
        assert end(l, -1) <= lo[i] and hi[i] <= end(l, 1)
    split = min(lo[i] for i, d in enumerate(ivs) if chain_of[d["file"]] == "certs_q")
    nq = sum(chain_of[d["file"]] == "certs_q" for d in ivs)     # these are the last intervals of the table
    assert all(chain_of[d["file"]] == ("certs_q" if i >= len(ivs) - nq else "certs_p") for i, d in enumerate(ivs))
    # the value of lambda at the centers (double precision, for the comparison with the numerical growth rate)
    def lam_at(chain, disc, H):
        b = bounds[(chain, disc)]
        t = (H - float.fromhex(b["Hc"])) / float.fromhex(b["delta"])
        v = 0.0
        for n in reversed(b["lam"]):
            v = v * t + int(n) / 2.0 ** b["B"]
        return v

    ratio = 0.0
    for d in ivs:
        num = math.sqrt(lam_at(chain_of[d["file"]], d["disc"], float.fromhex(d["xc"]))) * abs(d["sigma"][1])
        assert num > d["growth_lower"]
        ratio = max(ratio, num / d["growth_lower"])
    # processor time: the discs in u, the small heights, and all attempts of the covering runs
    secs = sum(b["seconds"] for b in bounds.values()) + run["chain_seconds"] + run["small_seconds"]
    for fn in ("bloch_a.log", "bloch_b.log", "bloch_c.log", "bloch_d.log"):
        for line in open(os.path.join(ROOT, "data", "logs", fn)):
            if line.startswith(("ok", "fail")):
                secs += float(re.search(r"\[([0-9.]+)s\]\s*$", line).group(1))
    lens = [float(h - l) for l, h in zip(lo, hi)]
    g = [d["growth_lower"] for d in ivs]
    macros.update({
        "blochrho": "3/32",
        "blochreach": f"{float(reach):.4f}",
        "blochnintervals": str(len(ivs)),
        "blochepsmin": f"{dec_floor(min(d['eps'] for d in ivs), 3)}",
        "blochepsmax": f"{dec_ceil(max(d['eps'] for d in ivs), 3)}",
        "blochgrowthmin": sci_down(min(g), 1), "blochgrowthmax": f"{dec_ceil(max(g), 4)}",
        "blochgrowthratio": f"{dec_ceil(ratio, 1)}",
        "blochsignupper": "-" + sci_down(-small["sign"]["upper"], 1),
        "blochlead": "-" + sci(-small["sign"]["lead"], 3),
        "blocherrD": sci_up(small["sign"]["err"], 1),
        "blochepssmall": f"{dec_ceil(small['eps'], 3)}",
        "blochkappasmall": f"{dec_ceil(small['kappa'], 1)}",
        "blochbetasmall": sci_up(small["beta"], 1), "blochrsmall": sci_up(small["r"], 1),
        "blochruniq": f"{dec_floor(small['r_max'], 3)}",
        "blochtaylordev": sci_up(small["taylor_dev"], 0).replace("1\\times", ""),
        "blochlenmin": f"{dec_floor(min(lens), 4)}", "blochlenmax": f"{dec_ceil(max(lens), 3)}",
        "blochNmin": str(min(d["N"] for d in ivs)), "blochNmax": str(max(d["N"] for d in ivs)),
        "blochsizemax": str(4 * (2 * max(d["N"] for d in ivs) + 1)),
        "blochkappamin": f"{dec_ceil(min(d['kappa'] for d in ivs), 1)}",
        "blochkappamax": str(math.ceil(max(d["kappa"] for d in ivs))),
        "blochkappamaxdown": str(math.floor(max(d["kappa"] for d in ivs))),
        "blochrmax": sci_up(max(d["r"] for d in ivs), 1),
        "blochchainp": f"{dec_floor(float(max(end(l, 1) for l in links if l['chain'] == 'certs_p')), 4)}",
        "blochchainqlo": f"{dec_ceil(float(min(end(l, -1) for l in links if l['chain'] == 'certs_q')), 4)}",
        "blochchainq": f"{dec_floor(float(max(end(l, 1) for l in links if l['chain'] == 'certs_q')), 4)}",
        "blochsplit": f"{float(split):.4f}", "blochnqword": WORDS[nq],
        "blochrminp": sci_up(max(bounds[k]["r_min"] for k in used), 1),
        "hoursbloch": f"{secs / 3600:.1f}",
    })
    with open(os.path.join(OUT, "table_bloch.tex"), "w") as f:
        f.write("% generated by paper/make_tables.py\n")
        f.write("\\begin{tabular}{@{}llrrll@{}}\n\\toprule\n")
        f.write("heights & $\\mu$ & $N$ & $\\kappa$ & $r_-$ & $\\operatorname{Re}\\alpha\\ge$ \\\\\n\\midrule\n")
        for i, d in enumerate(ivs):
            a64 = Fr(d["mu"]) * 64
            assert a64.denominator == 1
            f.write(f"$[{float(lo6[i]):.6f},\\,{float(hi6[i]):.6f}]$ & ${a64.numerator}/64$ & ${d['N']}$ & "
                    f"${dec_ceil(d['kappa'], 1)}$ & ${sci_up(d['r'], 1)}$ & "
                    f"${dec_floor(d['growth_lower'], 5)}$ \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    return secs / 3600


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chain", default="b")
    ap.add_argument("--out", default=None, help="output directory (default: paper/generated)")
    ap.add_argument("--data", default=None, help="directory of the results (default: data)")
    a = ap.parse_args()
    global OUT, DATA
    if a.out:
        OUT = a.out
    if a.data:
        DATA = os.path.abspath(a.data)
    os.makedirs(OUT, exist_ok=True)
    sums = cert_sums()
    if os.path.exists(os.path.join(DATA, "pauses.json")):
        with open(os.path.join(DATA, "pauses.json")) as f:
            PAUSES.update(json.load(f)["asleep_seconds"])
    # the summaries were written by recorded runs of the analysis programs from the present bound files
    sys.path.insert(0, ROOT)
    from experiments.recompute import check_analysis
    bad = check_analysis(DATA, require=True)
    assert not bad, "analysis outputs without a valid record in tasks.jsonl: " + "; ".join(bad)
    with open(os.path.join(DATA, f"summary_{a.chain}.json")) as f:
        s = json.load(f)
    with open(os.path.join(ROOT, "data", f"run_{a.chain}.json")) as f:
        run = json.load(f)
    n = s["n_discs"]
    discs = []
    for i in range(n):
        discs.append(load(f"bounds_{a.chain}", f"disc_{i:04d}.json"))
    assert all(d["ok"] for d in discs)
    for i, d in enumerate(discs):
        tied(d, a.chain, i, sums, "disc")
    assert s["odd_verified"], "the bound on odd functions is missing"
    odd = []
    for i in range(n):
        odd.append(load(f"bounds_{a.chain}", f"odd_{i:04d}.json"))
    assert all(o["ok"] for o in odd)
    for i, o in enumerate(odd):
        tied(o, a.chain, i, sums, "odd bound")
    folds, crit = s["zeros_lam"], s["zeros_E"]
    with open(os.path.join(DATA, f"anti_{a.chain}.json")) as f:
        anti = json.load(f)
    assert anti["n_discs"] == n and anti["H_end"] == s["H_end"], "the antiperiodic analysis covers another range"
    ap_bounds = []
    for sec in "eo":
        for i in range(n):
            ap_bounds.append(load(f"bounds_{a.chain}", f"ap{sec}_{i:04d}.json"))
    assert all(b["ok"] and b["pert"] < 1 for b in ap_bounds)
    for i, b in enumerate(ap_bounds):
        tied(b, a.chain, i % n, sums, "antiperiodic bound")
    pd = anti["zeros_e"]
    with open(os.path.join(DATA, f"graph_{a.chain}.json")) as f:
        graph = json.load(f)
    grecs = []
    for i in range(n):
        grecs.append(load(f"graph_{a.chain}", f"disc_{i:04d}.json"))
    assert graph["ok"] is True and graph["discs"] == n and graph["kappa"] == 0.75
    assert all(g["ok"] is True and g["kappa"] == 0.75 and g["r_min"] >= d["r_min"]
               and all(g[key] == d[key] for key in ("h", "Hc", "delta")) for g, d in zip(grecs, discs)), \
        "the check of the graph property does not belong to these bounds"
    assert len(set(g["order"] for g in grecs)) == 1
    for i, g in enumerate(grecs):
        tied(g, a.chain, i, sums, "graph property")
    getcontext().prec = 60
    two_pi = 2 * PI
    H_ext = S_EXT * two_pi
    H_end = Decimal(float.fromhex(s["H_end"]))            # exact value of the double
    gap_rel = (H_ext - Decimal(s["H_end_decimal"])) / H_ext   # for the printed end of the range

    # ---- consistency of what the text states -------------------------------------------
    assert all(z["kind"] == ("max" if j % 2 == 0 else "min") for j, z in enumerate(folds))
    assert all(z["kind"] == ("max" if j % 2 == 0 else "min") for j, z in enumerate(crit))
    assert all(z["index_step"] == 1 for z in folds)
    assert all(z["dS_sign"] == (-1 if j % 2 == 0 else 1) for j, z in enumerate(folds))
    assert len(crit) in (len(folds), len(folds) + 1)
    seq = []
    for j in range(len(crit)):
        seq.append(crit[j]["H"])
        if j < len(folds):
            seq.append(folds[j]["H"])
    for x, y in zip(seq, seq[1:]):
        assert Decimal(x[1]) < Decimal(y[0]), "the intervals are not ordered as stated"
    assert Decimal(seq[-1][1]) <= H_end
    # antiperiodic functions: no singular height on odd functions, index steps +1 on even functions,
    # and the order H^P_j < H^E_j < H_j < H^P_{j+1}
    assert anti["zeros_o"] == [] and all(z["index_step"] == 1 for z in pd)
    npd = len(pd)
    assert npd in (len(folds), len(folds) + 1) and npd <= len(crit)
    seq3 = []
    for j in range(len(crit)):
        if j < npd:
            seq3.append(pd[j]["H"])
        seq3.append(crit[j]["H"])
        if j < len(folds):
            seq3.append(folds[j]["H"])
    assert len(seq3) == npd + len(crit) + len(folds)
    for x, y in zip(seq3, seq3[1:]):
        assert Decimal(x[1]) < Decimal(y[0]), "the heights are not ordered as stated"
    if npd == len(folds) + 1:
        assert Decimal(folds[-1]["H"][1]) < Decimal(pd[-1]["H"][0])

    # ---- the second chain: the enclosures of the heights in the common range intersect -------
    if a.chain == "b":
        with open(os.path.join(DATA, "summary_a.json")) as f:
            sa = json.load(f)
        with open(os.path.join(DATA, "anti_a.json")) as f:
            aa = json.load(f)
        for name, za, zb in (("fold", sa["zeros_lam"], folds), ("energy", sa["zeros_E"], crit),
                             ("period doubling", aa["zeros_e"], pd)):
            assert len(za) == 6 and len(zb) >= 6, name
            for x, y in zip(za, zb):
                assert max(Decimal(x["H"][0]), Decimal(y["H"][0])) <= min(Decimal(x["H"][1]), Decimal(y["H"][1])), \
                    f"the enclosures of a {name} height from the two chains are disjoint"
        assert aa["zeros_o"] == [] and aa["order"][:18] == anti["order"][:18]

    # ---- macros ------------------------------------------------------------------------
    nf, ne = len(folds), len(crit)
    r_min_max = max(d["r_min"] for d in discs)
    steep1 = scaled(folds[0]["H"][0], folds[0]["H"][1], 1 / two_pi, 10)
    c_lo = Decimal(folds[0]["lam"][0]).sqrt()
    c_hi = Decimal(folds[0]["lam"][1]).sqrt()
    c1 = mid(str(c_lo), str(c_hi), 12)
    hours_build = run["build_seconds"] / 3600
    hours_verify = (sum(d["seconds"] for d in discs) + sum(o["seconds"] for o in odd)) / 3600
    h = float.fromhex(discs[0]["h"])
    Ns = sorted(set(d["N"] for d in discs))
    macros = {
        "nfolds": str(nf), "nfoldsword": WORDS[nf], "nenergy": str(ne), "nenergyword": WORDS[ne],
        "ndiscs": str(n),
        "gapend": sci_up(float(gap_rel), 1),
        "Hendshort": str(H_end.quantize(Decimal(1).scaleb(-16), rounding=ROUND_FLOOR)) + "\\ldots",
        "Hextshort": str(H_ext.quantize(Decimal(1).scaleb(-16), rounding=ROUND_HALF_EVEN)),
        "Hendfull": s["H_end_decimal"],
        "steepone": steep1, "cone": c1,
        "hstrip": repr(h), "Mmodes": str(discs[0]["M"]), "pdeg": str(discs[0]["p"]),
        "Bbits": str(discs[0]["B"]), "precbits": str(run["prec"]), "tol": sci(run["tol"], 0).replace("1\\times", ""),
        "Nblock": str(Ns[0]) if len(Ns) == 1 else f"{Ns[0]}",
        "rminmax": sci_up(r_min_max, 1),
        "kappaoddmax": str(math.ceil(max(o["kappa"] for o in odd))),
        "pertmax": sci_up(max(o["pert"] for o in odd), 1),
        "hoursbuild": f"{hours_build:.1f}", "hoursverify": f"{hours_verify:.1f}",
        "totalhours": f"{math.ceil(hours_build + hours_verify)}",
        "discsperfold": str(run["discs_per_fold"]),
        "npd": str(npd), "npdplusone": str(npd + 1), "npdword": WORDS[npd],
        "steeppd": scaled(pd[0]["H"][0], pd[0]["H"][1], 1 / two_pi, 10),
        "steeppdshort": scaled(pd[0]["H"][0], pd[0]["H"][1], 1 / two_pi, 4),
        "steepenergy": scaled(crit[0]["H"][0], crit[0]["H"][1], 1 / two_pi, 10),
        "kappaantimax": str(math.ceil(max(b["kappa"] for b in ap_bounds))),
        "kappaoddlast": str(math.ceil(max(o["kappa"] for o in odd[-10:]))),
        "kappaantioddlast": str(math.ceil(max(b["kappa"] for b in ap_bounds[-10:]))),
        "epsRoddlast": f"{dec_ceil(max(b['z'] for b in odd[-10:] + ap_bounds[-10:]), 3)}",
        "pertantimax": sci_up(max(b["pert"] for b in ap_bounds), 1),
        "errantimax": sci_up(max(b["err"] for b in ap_bounds), 1),
        "hoursanti": f"{sum(b['seconds'] for b in ap_bounds) / 3600:.1f}",
        "graphorder": str(grecs[0]["order"]), "graphorderplus": str(grecs[0]["order"] + 1),
        "graphcells": str(min(g["cells"] for g in grecs)),
        "graphfine": str(sum(1 for g in grecs if g["cells"] > min(x["cells"] for x in grecs))),
        "graphrel": f"{dec_floor(min(g['lower_rel'] for g in grecs), 2)}",
        "graphminutes": str(round(sum(g["seconds"] for g in grecs) / 60)),
    }
    hours_graph = sum(g["seconds"] for g in grecs) / 3600
    if npd == len(folds) + 1:
        macros["pdorder"] = (f"$H^P_j<H^E_j<H_j<H^P_{{j+1}}$ for $1\\le j\\le{len(folds)}$")
    else:
        macros["pdorder"] = (f"$H^P_j<H^E_j<H_j$ for $1\\le j\\le{npd}$ and $H_j<H^P_{{j+1}}$ for "
                             f"$1\\le j<{npd}$")
    hours_bloch = bloch(macros, pd[0]["H"][1], H_end, sums)
    with open(os.path.join(DATA, "code.json")) as f:
        code = json.load(f)
    main_stamp = f"commit {code['commit']} stokes {code['stokes_tree']}"
    later = [c for c in code.get("later", []) if "bloch" in c["stages"]]
    bloch_stamp = f"commit {later[-1]['commit']} stokes {later[-1]['stokes_tree']}" if later else main_stamp
    assert STAMPS["main"] == {main_stamp}, f"the bounds carry the stamps {sorted(STAMPS['main'])}, not {main_stamp}"
    assert STAMPS["bloch"] == {bloch_stamp}, f"the Bloch bounds carry {sorted(STAMPS['bloch'])}, not {bloch_stamp}"
    print("all bounds belong to the recorded certificates and carry the stamps:")
    print("  bounds of stokes.bloch_run (small.json, intervals):", *STAMPS["bloch"])
    print("  all other bounds:", *STAMPS["main"])
    macros["totalhours"] = f"{round(hours_build + hours_verify + sum(b['seconds'] for b in ap_bounds) / 3600 + hours_bloch + hours_graph)}"
    # the printed end of the range must not exceed the end of the analyzed range
    assert Decimal(seq[-1][1]) < Decimal(s["H_end_decimal"]) <= H_end
    with open(os.path.join(OUT, "results.tex"), "w") as f:
        f.write("% generated by paper/make_tables.py\n")
        for k, v in macros.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    # ---- table of the folds -------------------------------------------------------------
    with open(os.path.join(OUT, "table_folds.tex"), "w") as f:
        f.write("% generated by paper/make_tables.py\n")
        f.write("\\begin{tabular}{@{}rllll@{}}\n\\toprule\n")
        f.write("$j$ & type & $H_j$ & $\\lambda(H_j)$ & $H_j/2\\pi$ \\\\\n\\midrule\n")
        for j, z in enumerate(folds):
            f.write(f"{j + 1} & {z['kind']} & ${interval(*z['H'])}$ & ${interval(*z['lam'])}$ & "
                    f"${scaled(z['H'][0], z['H'][1], 1 / two_pi, 14)}$ \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # ---- table of the critical points of the energy -----------------------------------
    with open(os.path.join(OUT, "table_energy.tex"), "w") as f:
        f.write("% generated by paper/make_tables.py\n")
        f.write("\\begin{tabular}{@{}rllll@{}}\n\\toprule\n")
        f.write("$j$ & type & $H^E_j$ & $E(H^E_j)$ & $2\\pi E$ \\\\\n\\midrule\n")
        for j, z in enumerate(crit):
            f.write(f"{j + 1} & {z['kind']} & ${interval(*z['H'])}$ & ${interval(*z['E'])}$ & "
                    f"${scaled(z['E'][0], z['E'][1], two_pi, 14)}$ \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # ---- table of the period doubling heights --------------------------------------------
    with open(os.path.join(OUT, "table_doubling.tex"), "w") as f:
        f.write("% generated by paper/make_tables.py\n")
        f.write("\\begin{tabular}{@{}rlll@{}}\n\\toprule\n")
        f.write("$j$ & $H^P_j$ & $H^P_j/2\\pi$ & $c$ \\\\\n\\midrule\n")
        for j, z in enumerate(pd):
            cl, ch = Decimal(z["lam"][0]).sqrt(), Decimal(z["lam"][1]).sqrt()
            f.write(f"{j + 1} & ${interval(*z['H'])}$ & ${scaled_best(z['H'][0], z['H'][1], 1 / two_pi, 14)}$ & "
                    f"${mid(str(cl), str(ch), 12)}$ \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # ---- constants along the chain -------------------------------------------------------
    special = sorted(set([0, n - 1] + [z["disc"] for z in folds]))
    with open(os.path.join(OUT, "table_chain.tex"), "w") as f:
        f.write("% generated by paper/make_tables.py\n")
        f.write("\\begin{tabular}{@{}rllrrlll@{}}\n\\toprule\n")
        f.write("disc & $\\eta$ & $\\delta$ & $\\norm{\\bar a}_Y$ & $b$ & $\\varepsilon$ & $r_{\\min}$ & $r_{\\max}$ "
                "\\\\\n\\midrule\n")
        for i in special:
            d = discs[i]
            eta = float.fromhex(d["Hc"])
            f.write(f"{i} & ${eta:.15f}$ & ${sci(float.fromhex(d['delta']))}$ & ${sci(d['ng'])}$ & "
                    f"${d['b']:.0f}$ & ${d['eps']:.3f}$ & ${sci_up(d['r_min'])}$ & ${sci_down(d['r_max'])}$ \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # ---- comparison with published values -------------------------------------------------
    def st(z, digits):
        return scaled(z["H"][0], z["H"][1], 1 / two_pi, digits)

    def en(z, digits):
        return scaled(z["E"][0], z["E"][1], two_pi, digits)

    rows = [
        ("$s$, first maximum of $c$", "0.138753", "DS", st(folds[0], 11)),
        ("$c$, first maximum of $c$", "1.09295138", "DMP", mid(str(c_lo), str(c_hi), 11)),
        ("$s$, first minimum of $c$", "0.140920", "DS", st(folds[1], 11)),
        ("$s$, second maximum of $c$", "0.141056063", "DS", st(folds[2], 11)),
        ("$s$, first maximum of $E$", "0.13660354990", "DP", st(crit[0], 11)),
        ("", "0.13660355597", "KLSD", ""),
        ("$2\\pi E$, first maximum of $E$", "0.46517718146", "DP", en(crit[0], 11)),
        ("$s$, first minimum of $E$", "0.14079654715", "DP", st(crit[1], 11)),
        ("", "0.14079658409", "KLSD", ""),
        ("$2\\pi E$, first minimum of $E$", "0.45770578965", "DP", en(crit[1], 11)),
        ("$s$, second maximum of $E$", "0.14104962672", "KLSD", st(crit[2], 11)),
        ("$s$, second minimum of $E$", "0.14106274070", "KLSD", st(crit[3], 11)),
        ("$s$, first period doubling", "0.12890310", "DMP", st(pd[0], 11)),
        ("$c$, first period doubling", "1.08414013", "DMP",
         mid(str(Decimal(pd[0]["lam"][0]).sqrt()), str(Decimal(pd[0]["lam"][1]).sqrt()), 11)),
        ("$s$, second period doubling", "0.14048675", "DMP", st(pd[1], 11)),
        ("$s$, third period doubling", "0.141032049", "DS", st(pd[2], 11)),
    ]
    with open(os.path.join(OUT, "table_compare.tex"), "w") as f:
        f.write("% generated by paper/make_tables.py\n")
        f.write("\\begin{tabular}{@{}llll@{}}\n\\toprule\n")
        f.write("quantity & published & source & this work \\\\\n\\midrule\n")
        for q, pub, src, ours in rows:
            f.write(f"{q} & ${pub}$ & {src} & {'$' + ours + '$' if ours else ''} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    # ---- ratios of the differences between successive folds --------------------------------
    def ratio(key, j, maxdigits, zeros=folds):
        """Rounded |x_{j+1} - x_j| / |x_{j+2} - x_{j+1}| for the enclosures x = z[key] of the folds
        (or of the other heights given)."""
        x = [[Decimal(v) for v in zeros[j + i][key]] for i in range(3)]
        num = sorted((abs(x[1][0] - x[0][1]), abs(x[1][1] - x[0][0])))
        den = sorted((abs(x[2][0] - x[1][1]), abs(x[2][1] - x[1][0])))
        assert x[0][1] < x[1][0] or x[1][1] < x[0][0]
        assert x[1][1] < x[2][0] or x[2][1] < x[1][0]
        lo, hi = num[0] / den[1], num[1] / den[0]
        for digits in range(maxdigits, 0, -1):
            q = Decimal(1).scaleb(-digits)
            if lo.quantize(q, rounding=ROUND_HALF_EVEN) == hi.quantize(q, rounding=ROUND_HALF_EVEN):
                return str(lo.quantize(q, rounding=ROUND_HALF_EVEN))
        raise AssertionError("the enclosure of the ratio is too wide")

    with open(os.path.join(OUT, "table_ratios.tex"), "w") as f:
        f.write("% generated by paper/make_tables.py\n")
        f.write("\\begin{tabular}{@{}rlll@{}}\n\\toprule\n")
        f.write("$j$ & $\\dfrac{H_{j+1}-H_j}{H_{j+2}-H_{j+1}}$ & "
                "$\\dfrac{\\abs{\\lambda(H_{j+1})-\\lambda(H_j)}}{\\abs{\\lambda(H_{j+2})-\\lambda(H_{j+1})}}$ & "
                "$\\dfrac{H^P_{j+1}-H^P_j}{H^P_{j+2}-H^P_{j+1}}$ "
                "\\\\[1.2ex]\n\\midrule\n")
        for j in range(max(nf, npd) - 2):
            cols = [f"${ratio('H', j, 4)}$" if j < nf - 2 else "", f"${ratio('lam', j, 6)}$" if j < nf - 2 else "",
                    f"${ratio('H', j, 4, pd)}$" if j < npd - 2 else ""]
            f.write(f"{j + 1} & " + " & ".join(cols) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    print(f"{nf} folds, {ne} critical points of the energy, {n} discs, H_end = {s['H_end_decimal']}")
    for k, v in macros.items():
        print(f"  {k} = {v}")


if __name__ == "__main__":
    main()
