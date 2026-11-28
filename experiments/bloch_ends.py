"""Double precision check of the lower bounds of stokes.bloch_run at the ends of the intervals (not part
of the proofs).

    python experiments/bloch_ends.py [data/bloch_p/summary.json]

The waves are computed here by the floating-point solver of stokes/numerics.py in the variable u, without
the certificates.  At both ends of every interval of the summary the eigenvalue of the pencil of
stokes/bloch_num.py near the one recorded at the center is computed, and c |Im sigma| is compared with the
lower bound that the summary gives for the whole interval.
"""
import json
import sys
import numpy as np

from stokes import numerics as nm, bloch_num as bn
from stokes.bloch_run import eig_near

name = sys.argv[1] if len(sys.argv) > 1 else "data/bloch_p/summary.json"
summ = json.load(open(name))
ivs = summ["intervals"]
ends = sorted(set(float.fromhex(d["xc"]) + s * float.fromhex(d["rad"]) for d in ivs for s in (-1, 1)))
# continuation in small steps through all the ends
grid = sorted(set(ends) | set(np.arange(0.01, max(ends), 0.01)))
n = 720
branch = nm.continue_branch(grid, np.inf, n)
wave = {H: (lam, v) for H, lam, v in branch}
tail = max(np.abs(v[-5:]).max() for H, lam, v in branch)
print(f"{len(ends)} ends, {n} modes, largest tail coefficient {tail:.1e}")

worst = np.inf
for d in ivs:
    xc, rad = float.fromhex(d["xc"]), float.fromhex(d["rad"])
    guess = complex(*d["sigma"])
    row = []
    for s in (-1, 1):
        H = xc + s * rad
        lam, v = wave[H]
        N = d["N"] + 20
        A, B = bn.pencil(H * v, lam, d["mu"], N)
        sig, z = eig_near(A, B, guess)
        res = np.linalg.norm(A @ z - sig * (B @ z)) / np.linalg.norm(A @ z)
        assert res < 1e-8 and abs(sig - guess) < 0.5 * abs(guess.imag), (H, sig, guess, res)
        row.append(np.sqrt(lam) * abs(sig.imag))
    ratio = min(row) / d["growth_lower"]
    worst = min(worst, ratio)
    print(f"[{xc - rad:.6f}, {xc + rad:.6f}] mu = {d['mu']:.6f}: c|Im sigma| at the ends {row[0]:.6f}, {row[1]:.6f}, "
          f"lower bound {d['growth_lower']:.6f}, ratio {ratio:.3f}")
    assert ratio > 1
print(f"smallest ratio of the value at an end to the lower bound: {worst:.3f}")
