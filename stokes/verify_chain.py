"""Rigorous verification of the discs of a chain (see chain.py and verify.py).

For every certificate certdir/disc_XXXX.json.gz this writes outdir/disc_XXXX.json with the
verified radii r_min < r_max and the other constants of the Newton-Kantorovich argument.
Discs are independent of each other, so several processes can share the work
(--part k --of n treats the discs with index = k mod n).
"""
import argparse
import json
import math
import os
import time

from flint import arb, ctx

from .cert import load_cert, cert_rows, tie
from .verify import verify_disc
from . import mr


def _hi(x):
    """A double that is an upper bound of the ball x."""
    return float(arb(x).upper()) * (1 + 2.0 ** -40) + 1e-320


def _lo(x):
    return float(arb(x).lower()) * (1 - 2.0 ** -40)


def verify_cert(c, N=None, pR=5, prec=None, backend="auto", log=print):
    h, M = c["h"], c["M"]
    if prec is None:
        prec = c["B"] + 32
    ctx.prec = prec
    if N is None:
        N = M + int(math.ceil(24.0 / h))
    rows, lam = cert_rows(c)
    if backend == "auto":
        # the double precision build of the finite block loses about log10|gbar| digits
        backend = "float" if 2 * sum(abs(x) for x in c["g"][0]) < 1e7 else "columns"
    out = None
    for attempt in range(3):
        out = verify_disc(rows, lam, c["g"], c["Hc"], c["delta"], h, N, pR=pR, theta=c["theta"], prec=prec,
                          backend=backend, log=log)
        if out["ok"]:
            break
        N = N + (N - M)          # a larger finite block makes the tail estimate smaller
    res = dict(index=c["index"], h=float(h).hex(), Hc=float(c["Hc"]).hex(), delta=float(c["delta"]).hex(),
               theta=c["theta"], rho=c["rho"], M=M, N=N, p=c["p"], B=c["B"], prec=prec, ok=bool(out["ok"]),
               backend=backend, matmul=mr.kernel_id(),
               lam=[str(n) for n in c["lam"]])
    if "Hmatch" in c:
        res["Hmatch"] = float(c["Hmatch"]).hex()
    for key in ("beta0", "eps_g", "npsi", "eps", "gamma", "ng", "rem", "z", "nR", "e21", "n21R", "b", "e21p",
                "sigma", "kappa", "hNK", "r_min", "cdev"):
        if key in out:
            res[key] = _hi(out[key])
    if "r_max" in out:
        res["r_max"] = _lo(out["r_max"])
    for key in ("lcut", "mcut"):
        res[key] = out.get(key)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("certdir")
    ap.add_argument("outdir")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=10 ** 9)
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--pR", type=int, default=5)
    ap.add_argument("--backend", default="auto", choices=["auto", "float", "columns"])
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    names = sorted(f for f in os.listdir(a.certdir) if f.startswith("disc_") and f.endswith(".json.gz"))
    for name in names:
        i = int(name[5:9])
        if i % a.of != a.part or not (a.first <= i <= a.last):
            continue
        target = os.path.join(a.outdir, name[:-3])
        if os.path.exists(target) and not a.redo:
            continue
        c = load_cert(os.path.join(a.certdir, name))
        t0 = time.time()
        res = verify_cert(c, N=a.N, pR=a.pR, backend=a.backend, log=lambda s: None)
        res["seconds"] = round(time.time() - t0, 1)
        res.update(tie(c))
        tmp = target + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, indent=0)
        os.replace(tmp, target)
        print(f"disc {i}: Hc={c['Hc']:.12g} delta={c['delta']:.3e} N={res['N']} ok={res['ok']} "
              f"beta0={res.get('beta0', float('nan')):.2e} |g|={res.get('ng', float('nan')):.3g} "
              f"b={res.get('b', float('nan')):.1f} kappa={res.get('kappa', float('nan')):.1f} "
              f"r_min={res.get('r_min', float('nan')):.2e} r_max={res.get('r_max', float('nan')):.2e} "
              f"[{res['seconds']}s]", flush=True)


if __name__ == "__main__":
    main()
