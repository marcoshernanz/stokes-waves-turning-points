"""The figures of the paper.

branch.pdf: the branch, its folds and the critical points of the energy.  Reads
data/bounds_<chain>/disc_*.json (the polynomials lambar of the verified discs) and
data/summary_<chain>.json.

stability.pdf: real eigenvalues of the linearized water wave problem.  Reads data/summary_<chain>.json,
data/anti_<chain>.json (the verified heights) and data/stability_eig.json (double precision
eigenvalues, written by `python experiments/stability.py eig data/stability_eig.json`).

bloch.pdf: the Bloch exponents and the lower bounds of the growth rate for the lower waves.  Reads
data/bloch_p/summary.json (written by `python -m stokes.bloch_run check`), data/bounds_p, data/bounds_q
and data/anti_<chain>.json.

    python paper/figures/make_figures.py [--chain b]
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from flint import arb, ctx

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# highest wave: steepness and speed computed by Dyachenko, Hur and Silantyev (2023), Section 4
S_EXT = "0.14106348397993608209382275"
C_EXT = "1.092285048586537534852655600804383"


def style():
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
                         "axes.linewidth": 0.6, "lines.linewidth": 0.9, "pdf.fonttype": 42})


def stability(chain):
    with open(os.path.join(ROOT, "data", f"summary_{chain}.json")) as f:
        s = json.load(f)
    with open(os.path.join(ROOT, "data", f"anti_{chain}.json")) as f:
        anti = json.load(f)
    with open(os.path.join(ROOT, "data", "stability_eig.json")) as f:
        eig = json.load(f)["heights"]
    H_ext = 2 * arb.pi() * arb(S_EXT)
    H_end = float.fromhex(s["H_end"])

    def height(z):
        return (arb(z["H"][0]) + arb(z["H"][1])) / 2

    HE = [height(z) for z in s["zeros_E"]]
    HP = [height(z) for z in anti["zeros_e"]]
    style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.5))
    Hx = float(H_ext)
    for key, color, marker, label in (("antiperiodic", "C0", "s", "antiperiodic"),
                                      ("periodic", "C3", "o", "same period")):
        pts = [(Hx - d["H"], x) for d in eig for x in d[key]]
        ax1.plot([p[0] for p in pts], [p[1] for p in pts], marker, ms=1.6, color=color, mew=0, label=label)
    top = 1.75
    for Hs, color, name in ((HP[:2], "C0", "P"), (HE[:2], "C3", "E")):
        for j, H in enumerate(Hs):
            ax1.axvline(float(H_ext - H), color=color, lw=0.5, ls=(0, (4, 3)))
            ax1.annotate(f"$H^{name}_{j + 1}$", (float(H_ext - H), top), xytext=(-2, -1), textcoords="offset points",
                         ha="right", va="top", fontsize=7, color=color)
    ax1.set_xscale("log")
    ax1.set_xlim(0.2, 6e-4)
    ax1.set_ylim(0, top)
    ax1.set_xlabel(r"$H_{\mathrm{ext}}-H$")
    ax1.set_ylabel(r"real eigenvalues $\alpha>0$")
    ax1.legend(frameon=True, framealpha=1, edgecolor="none", loc="center left", handletextpad=0.1, markerscale=2.5)

    gap_end = float(H_ext - arb(H_end))
    for Hs, color, ls, label in ((HP, "C0", "-", "antiperiodic"), (HE, "C3", (0, (4, 2)), "same period")):
        gaps = [float(H_ext - H) for H in Hs]
        x = [0.9] + gaps + [gap_end]
        y = list(range(len(gaps) + 1)) + [len(gaps)]
        ax2.step(x, y, where="post", color=color, ls=ls, label=label)
    ax2.set_xscale("log")
    ax2.set_xlim(0.9, gap_end * 0.5)
    ax2.set_ylim(-0.3, max(len(HP), len(HE)) + 0.8)
    ax2.set_yticks(range(0, max(len(HP), len(HE)) + 1, 2))
    ax2.set_xlabel(r"$H_{\mathrm{ext}}-H$")
    ax2.set_ylabel("guaranteed real eigenvalues")
    ax2.legend(frameon=False, loc="upper left")
    for ax in (ax1, ax2):
        ax.tick_params(length=2.5, width=0.5)
    fig.tight_layout(pad=0.4, w_pad=1.5)
    out = os.path.join(HERE, "stability.pdf")
    fig.savefig(out)
    print("wrote", out)


def bloch(chain):
    """The exponents and the lower bounds of the growth rate of the theorem on the lower waves."""
    B = os.path.join(ROOT, "data", "bloch_p")
    with open(os.path.join(B, "summary.json")) as f:
        summ = json.load(f)
    with open(os.path.join(ROOT, "data", f"anti_{chain}.json")) as f:
        anti = json.load(f)
    z = anti["zeros_e"][0]
    HP1 = (float(z["H"][0]) + float(z["H"][1])) / 2
    chain_of = {"pairs_a.jsonl": "p", "pairs_b.jsonl": "p", "pairs_c.jsonl": "q"}
    bounds = {}

    def lam_at(name, disc, H):
        if (name, disc) not in bounds:
            with open(os.path.join(ROOT, "data", f"bounds_{name}", f"disc_{disc:04d}.json")) as f:
                bounds[(name, disc)] = json.load(f)
        b = bounds[(name, disc)]
        t = (H - float.fromhex(b["Hc"])) / float.fromhex(b["delta"])
        v = 0.0
        for n in reversed(b["lam"]):
            v = v * t + int(n) / 2.0 ** b["B"]
        return v

    style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.5))
    rho = summ["rho"]
    ax1.plot([0, rho], [0, rho], color="C3", label=r"part (a), $\mu=H$")
    first = True
    for d in summ["intervals"]:
        xc, rad = float.fromhex(d["xc"]), float.fromhex(d["rad"])
        ax1.plot([xc - rad, xc + rad], [d["mu"], d["mu"]], color="C0", label="part (b)" if first else None)
        ax2.plot([xc - rad, xc + rad], [d["growth_lower"]] * 2, color="C0", label="lower bound" if first else None)
        num = np.sqrt(lam_at(chain_of[d["file"]], d["disc"], xc)) * abs(d["sigma"][1])
        ax2.plot([xc], [num], "o", ms=1.8, color="C3", mew=0, label="double precision" if first else None)
        first = False
    for ax in (ax1, ax2):
        ax.axvline(HP1, color="0.5", lw=0.5, ls="--")
        ax.set_xlabel(r"$H$")
        ax.set_xlim(0, 0.84)
        ax.tick_params(length=2.5, width=0.5)
    ax1.set_ylabel(r"$\mu$")
    ax1.set_ylim(0, 0.55)
    ax1.legend(frameon=False, loc="upper left", handlelength=1.5)
    ax2.set_ylabel(r"$\mathrm{Re}\,\alpha$")
    ax2.set_ylim(0, 0.027)
    ax2.legend(frameon=False, loc="upper left", handlelength=1.5)
    fig.tight_layout(pad=0.4, w_pad=1.5)
    out = os.path.join(HERE, "bloch.pdf")
    fig.savefig(out)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chain", default="b")
    a = ap.parse_args()
    ctx.prec = 256
    if os.path.exists(os.path.join(ROOT, "data", f"anti_{a.chain}.json")):
        stability(a.chain)
    if os.path.exists(os.path.join(ROOT, "data", "bloch_p", "summary.json")):
        bloch(a.chain)
    with open(os.path.join(ROOT, "data", f"summary_{a.chain}.json")) as f:
        s = json.load(f)
    H_ext = 2 * arb.pi() * arb(S_EXT)
    lam_ext = arb(C_EXT) ** 2
    cuts = [float.fromhex(x) for x in s["cuts"]]
    Hs, lams, gaps, scaled = [], [], [], []
    for i in range(s["n_discs"]):
        with open(os.path.join(ROOT, "data", f"bounds_{a.chain}", f"disc_{i:04d}.json")) as f:
            d = json.load(f)
        Hc, delta = float.fromhex(d["Hc"]), float.fromhex(d["delta"])
        lam = [arb(int(n)) / arb(2) ** d["B"] for n in d["lam"]]
        for H in np.linspace(cuts[i], cuts[i + 1], 40, endpoint=(i == s["n_discs"] - 1)):
            t = (arb(float(H)) - arb(Hc)) / arb(delta)
            v = arb(0)
            for c in reversed(lam):
                v = v * t + c
            gap = H_ext - arb(float(H))
            Hs.append(float(H))
            lams.append(float(v))
            gaps.append(float(gap))
            scaled.append(float((v - lam_ext) / gap ** 1.5))

    def point(z):
        H = (arb(z["H"][0]) + arb(z["H"][1])) / 2
        lam = (arb(z["lam"][0]) + arb(z["lam"][1])) / 2
        gap = H_ext - H
        return float(H), float(lam), float(gap), float((lam - lam_ext) / gap ** 1.5)

    folds = [point(z) for z in s["zeros_lam"]]
    crit = [point(z) for z in s["zeros_E"]]

    style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.5))
    ax1.plot(Hs, lams, color="k")
    ax1.plot([p[0] for p in folds[:1]], [p[1] for p in folds[:1]], "o", ms=3.5, mfc="w", mec="C3", mew=0.9)
    ax1.plot([p[0] for p in crit[:1]], [p[1] for p in crit[:1]], "s", ms=3.2, mfc="w", mec="C0", mew=0.9)
    ax1.set_xlabel("$H$")
    ax1.set_ylabel(r"$\lambda=c^2$")
    ax1.set_xlim(0, 0.92)
    ax1.set_ylim(0.995, 1.21)
    ins = ax1.inset_axes([0.12, 0.50, 0.50, 0.44])
    sel = [k for k, H in enumerate(Hs) if H > 0.83]
    ins.plot([Hs[k] for k in sel], [lams[k] for k in sel], color="k")
    ins.plot([p[0] for p in folds[:1]], [p[1] for p in folds[:1]], "o", ms=3.5, mfc="w", mec="C3", mew=0.9)
    ins.plot([p[0] for p in crit[:1]], [p[1] for p in crit[:1]], "s", ms=3.2, mfc="w", mec="C0", mew=0.9)
    ins.set_xlim(0.83, 0.89)
    ins.set_ylim(1.1875, 1.1955)
    ins.tick_params(labelsize=6, length=2)
    ins.set_xticks([0.84, 0.86, 0.88])
    ax1.indicate_inset_zoom(ins, edgecolor="0.5", lw=0.5)

    ax2.plot(gaps, scaled, color="k")
    ax2.plot([p[2] for p in folds], [p[3] for p in folds], "o", ms=3.5, mfc="w", mec="C3", mew=0.9, label="folds")
    ax2.plot([p[2] for p in crit], [p[3] for p in crit], "s", ms=3.2, mfc="w", mec="C0", mew=0.9,
             label="energy")
    ax2.set_xscale("log")
    ax2.set_xlim(0.3, min(gaps) * 0.5)
    ys = [p[3] for p in folds]
    pad = 0.35 * (max(ys) - min(ys))
    ax2.set_ylim(min(ys) - pad, max(ys) + 1.6 * pad)
    ax2.set_xlabel(r"$H_{\mathrm{ext}}-H$")
    ax2.set_ylabel(r"$(\lambda-\lambda_{\mathrm{ext}})/(H_{\mathrm{ext}}-H)^{3/2}$")
    ax2.legend(frameon=False, loc="upper right", ncol=2, handletextpad=0.2, columnspacing=1.0)
    for ax in (ax1, ax2):
        ax.tick_params(length=2.5, width=0.5)
    fig.tight_layout(pad=0.4, w_pad=1.5)
    out = os.path.join(HERE, "branch.pdf")
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
