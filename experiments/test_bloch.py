"""Tests of stokes/bloch.py against independent double precision computations (not part of the proofs).

    python experiments/test_bloch.py certdir bounddir [H] [radius] [mu]

1. The polynomial matrices of the finite block and of the rows above it are compared, at a value of t,
   with the matrix of P DF assembled from the pencil of bloch_num.py.
2. The constant eps of the tail estimate is compared with the columns of the modes N < |n| <= N + 24.
3. The bounds for the effect of an error of the wave are compared with a random perturbation.
"""
import json
import sys
import numpy as np
from flint import arb, ctx

from stokes import bloch, bloch_num as bn
from stokes.bloch_run import load_chain, pick_disc, center_pair

ctx.prec = 192
certdir, bounddir = sys.argv[1], sys.argv[2]
Hx = float(sys.argv[3]) if len(sys.argv) > 3 else 0.30
rad = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01
mu = float(sys.argv[5]) if len(sys.argv) > 5 else 0.25
chain = load_chain(certdir, bounddir)
c, b = pick_disc(chain, Hx - rad, Hx + rad)
W = bloch.wave_on_part(c, b["r_min"], (arb(Hx) - arb(c["Hc"])) / arb(c["delta"]), arb(rad) / arb(c["delta"]),
                       tolT=1e-13, tolM=1e-13)
vr = np.array([[float(x.mid()) for x in r] for r in W["vrows"]])
lr = np.array([float(x.mid()) for x in W["lam"]])
gr = np.array(W["garr"])
Hc, dl = float(W["Hc"].mid()), float(W["delta"].mid())
M = W["M"]
NV = M
sig, z = center_pair(Hc * vr[0], lr[0], mu, NV)
V0, P = bn.real_subspace(z)
m1 = 2 * NV + 1
pinned = [("k" if p < m1 else "p", (p if p < m1 else p - m1) - NV) for p in P]
A, B = bn.pencil(Hc * vr[0], lr[0], mu, NV)
Lam0 = np.linalg.lstsq(B @ V0, A @ V0, rcond=None)[0]
pe = 6
Vk, Vp, Lam = bloch.taylor_subspace(W["vrows"], W["lam"], W["Hc"], W["delta"], mu, 0.0, NV, pe, V0, Lam0, pinned)
N = NV + 6
out = bloch.verify_subspace(W["vrows"], W["lam"], W["garr"], W["Hc"], W["delta"], W["e_v"], W["e_lam"], mu, 0.0,
                            Vk, Vp, Lam, pinned, N, mcut=6, debug=True, log=lambda s: None)
dbg = out["debug"]
R = dbg["R"]
print(f"H = {Hx} +- {rad}, mu = {mu}, M = {M}, N = {N}, R = {R}, ok = {out['ok']}, r = {float(out['r']):.2e}")


def poly(rows, t):
    acc = np.zeros_like(np.asarray(rows[0], float))
    for r in reversed(rows):
        acc = acc * t + np.asarray(r, float)
    return acc


def reference(t, Ncol, vrf=vr, lrf=lr):
    """P DF(xbar(t)) in double precision: rows (k, varphi) on -R2..R2, columns of the modes |n| <= Ncol."""
    R2 = Ncol + M + gr.shape[1] - 1
    H = Hc + dl * t
    om = H * poly(vrf, t)
    lam = poly(lrf, t)
    g = bn.two_sided(poly(gr, t), 2 * R2)
    A, B = bn.pencil(om, lam, mu, R2)
    n2 = 2 * R2 + 1
    G = bn.toep(g, R2, R2)
    w = np.maximum(np.abs(np.arange(-R2, R2 + 1)), 1.0)

    def Pc(X):                 # the preconditioner on the columns of X
        return np.vstack([-(G @ X[n2:]) / w[:, None], -X[:n2] / w[:, None]])

    PA, PB = Pc(A), Pc(B)
    cols = np.concatenate([np.arange(R2 - Ncol, R2 + Ncol + 1), n2 + np.arange(R2 - Ncol, R2 + Ncol + 1)])
    K = 2
    Lt = np.array([[float(poly([[float(x.mid())] for x in Lam[i][j]], t)[0]) for j in range(K)] for i in range(K)])
    Vt = []
    for j in range(K):
        vk = poly([[float(x.mid()) for x in row] for row in Vk[j]], t)
        vp = poly([[float(x.mid()) for x in row] for row in Vp[j]], t)
        full = np.zeros(2 * n2)
        full[R2 - NV: R2 + NV + 1] = vk
        full[n2 + R2 - NV: n2 + R2 + NV + 1] = vp
        Vt.append(full)
    nc = len(cols)
    slots = [bloch._slot(Pn, Ncol) for Pn in pinned]
    Wf = np.zeros((K * 2 * n2, K * nc))
    for j in range(K):
        for jp in range(K):
            blk = Lt[jp, j] * PB[:, cols] - (PA[:, cols] if j == jp else 0.0)
            blk[:, slots] = 0.0
            if j == jp:
                for i, s in enumerate(slots):
                    blk[:, s] = PB @ Vt[i]
            Wf[j * 2 * n2: (j + 1) * 2 * n2, jp * nc: (jp + 1) * nc] = blk
    return Wf, R2


# 1. the polynomial matrices
t = 0.37
Wf, R2 = reference(t, N)
assert R2 == R
n2 = 2 * R + 1
fin1 = np.arange(R - N, R + N + 1)
fin = np.concatenate([fin1, n2 + fin1])
tail1 = np.concatenate([np.arange(0, R - N), np.arange(R + N + 1, n2)])
tl = np.concatenate([tail1, n2 + tail1])
rowsf = np.concatenate([fin, 2 * n2 + fin])
rowst = np.concatenate([tl, 2 * n2 + tl])
hat = sum(h * t ** m for m, h in enumerate(dbg["hats"]))
tls = sum(h * t ** m for m, h in enumerate(dbg["tails"]))
w, wt = dbg["w"], dbg["wt"]
d1 = (np.abs(hat - Wf[rowsf]) * w[:, None]).sum(axis=0) / w
d2 = (np.abs(tls - Wf[rowst]) * wt[:, None]).sum(axis=0) / w
print(f"1. finite block: largest column norm of the difference {d1.max():.2e} (rows above: {d2.max():.2e}), "
      f"rem = {out['rem']:.2e}")

# 2. the tail estimate
Nb = N + 24
Wb, Rb = reference(t, Nb)
nb = 2 * Rb + 1
ncb = 2 * (2 * Nb + 1)
wrow = np.tile(np.concatenate([np.maximum(np.abs(np.arange(-Rb, Rb + 1)), 1.0)] * 2), 2)
worst = 0.0
for jp in range(2):
    for comp in range(2):
        for n in list(range(-Nb, -N)) + list(range(N + 1, Nb + 1)):
            col = jp * ncb + comp * (2 * Nb + 1) + n + Nb
            x = Wb[:, col].copy()
            x[jp * 2 * nb + comp * nb + n + Rb] -= 1.0
            worst = max(worst, (np.abs(x) * wrow).sum() / abs(n))
print(f"2. tail: largest norm of W e - e for N < |n| <= N + 24: {worst:.4f}, eps = {float(out['eps']):.4f}")

# 3. perturbation of the wave
rng = np.random.default_rng(3)
e = 1e-6
dv = rng.standard_normal(vr.shape[1]) / (1 + np.arange(vr.shape[1])) ** 2
dv *= e / (abs(dv[0]) + 2 * np.sum(np.arange(1, len(dv)) * np.abs(dv[1:])))
vr2 = vr.copy()
vr2[0] += dv
lr2 = lr.copy()
lr2[0] += e
out2 = bloch.verify_subspace(W["vrows"], W["lam"], W["garr"], W["Hc"], W["delta"], e, e, mu, 0.0, Vk, Vp, Lam,
                             pinned, N, mcut=6, debug=True, log=lambda s: None)
Wp, _ = reference(t, N, vr2, lr2)
dW = Wp - Wf
wfull = np.tile(np.concatenate([np.maximum(np.abs(np.arange(-R, R + 1)), 1.0)] * 2), 2)
dn = ((np.abs(dW) * wfull[:, None]).sum(axis=0) / w).max()
print(f"3. perturbation of size {e:.0e}: operator changes by {dn:.3e}, bound eta = {float(out2['eta']):.3e}")
