"""Numerical look at the linearization on odd functions (not part of the proof).

In the strip variable the linearization L of Babenko's equation on odd functions k becomes
    G_o g = lam Do g - r g - g D om - om Do g - Do(om g),     g = k o u_h,
where D = |D| tanh(h|D|) and Do = |D| coth(h|D|), and L k = mu k is G_o g = mu r g.
The script first checks the identity (|D| f) o u_h * r = Do(f o u_h) for f = sin(m u), and then
prints the smallest eigenvalues mu at the centers of some discs of a chain.

    python experiments/odd_sector.py data/certs_a 0 10 26 43 59 74 87 99
"""
import sys
import numpy as np
import scipy.linalg as sla

from stokes.cert import load_cert
from stokes.numerics import u_map
from stokes.odd import odd_matrices


def check_identity(h=0.3, m=3, n=4096):
    z = 2 * np.pi * np.arange(n) / n
    u, r = u_map(z, h)
    k = np.fft.fftfreq(n, 1.0 / n)
    lhs = m * np.sin(m * u) * r
    fh = np.fft.fft(np.sin(m * u))
    with np.errstate(divide="ignore", invalid="ignore"):
        sym = np.where(k == 0, 0.0, np.abs(k) / np.tanh(h * np.abs(k)))
    rhs = np.real(np.fft.ifft(sym * fh))
    return np.abs(lhs - rhs).max()


def main():
    print("odd strip identity, max error:", check_identity())
    certdir = sys.argv[1]
    for i in [int(x) for x in sys.argv[2:]]:
        c = load_cert(f"{certdir}/disc_{i:04d}.json.gz")
        B = c["B"]
        v = [int(x) / 2.0 ** B for x in c["v"][0]]
        lam = int(c["lam"][0]) / 2.0 ** B
        n = c["M"]
        G, R = odd_matrices(v, lam, c["Hc"], c["h"], n)
        mu = sla.eigvals(G, R)
        mu = np.sort(mu.real[np.abs(mu.imag) < 1e-6 * (1 + np.abs(mu.real))])
        neg = int((mu < -1e-7).sum())
        print(f"disc {i}: H = {c['Hc']:.12f}  negative: {neg}  smallest: " + " ".join(f"{x:.3e}" for x in mu[:5]))


if __name__ == "__main__":
    main()
