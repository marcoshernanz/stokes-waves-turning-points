"""Storage of the numerical data of a disc (a "certificate") and of the verified bounds.

A certificate contains arbitrary numerical data: the Taylor coefficients of the approximate
branch on the disc |H - Hc| <= delta, as integers n meaning n * 2^-B, and the coefficients
of the approximate reciprocal gbar as doubles.  Nothing in it is trusted: verify.py proves
that a true solution exists near the approximate one.

Balls are stored as an exact midpoint (integer mantissa and binary exponent) and an upper
bound of the radius.
"""
import gzip
import hashlib
import json
import os

from flint import arb, fmpz, ctx


def to_fixed(x, B):
    """Integer n such that n * 2^-B is the midpoint of the ball x rounded down."""
    m, e = x.mid().man_exp()
    m, s = int(m), int(e) + B
    return m << s if s >= 0 else m >> (-s)


def from_fixed(n, B):
    """The exact ball n * 2^-B (the working precision must exceed the bit length of n)."""
    x = arb(fmpz(n)) * (arb(2) ** (-B))
    assert float(x.rad()) == 0.0, "increase the working precision"
    return x


def ball_to_json(x):
    m, e = x.mid().man_exp()
    return [str(int(m)), int(e), float(arb(x.rad()).upper()) * (1 + 2.0 ** -40)]


def ball_from_json(a):
    m = arb(fmpz(int(a[0]))) * (arb(2) ** a[1])
    assert float(m.rad()) == 0.0 or ctx.prec < 64
    r = arb(a[2])
    return m + arb(0, 1) * r if a[2] > 0 else m


def save_cert(path, c):
    out = dict(c)
    out.pop("sha256", None)                # the checksum of the file the data were read from
    out["v"] = [[str(n) for n in row] for row in c["v"]]
    out["lam"] = [str(n) for n in c["lam"]]
    out["g"] = [[float(x).hex() for x in row] for row in c["g"]]
    for key in ("h", "Hc", "delta"):
        out[key] = float(c[key]).hex()
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt") as f:
        json.dump(out, f)
    os.replace(tmp, path)


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def code_stamp():
    """The identification of the programs in the environment variable STOKES_CODE, if it is set.
    experiments/recompute.py runs the programs from a copy of one commit and sets it to the commit
    and to the git hash of the directory stokes/ in that commit."""
    code = os.environ.get("STOKES_CODE")
    return {"code": code} if code else {}


def tie(c, disc_path=None):
    """The entries that tie a bound file to the certificate c it was computed from and, for the
    bounds that take the radius r_min from the bound file of the disc, to that file."""
    d = {"cert_sha256": c["sha256"]}
    d.update(code_stamp())
    if disc_path is not None:
        d["disc_sha256"] = file_sha256(disc_path)
    return d


def check_tie(rec, cert_sha256, disc_path=None, what="bound"):
    """Raises an error unless the record rec carries the checksum of the certificate and, if
    disc_path is given, the checksum of that bound file of the disc."""
    if rec.get("cert_sha256") != cert_sha256:
        raise ValueError(f"{what}: computed from another certificate (or without a recorded checksum)")
    if disc_path is not None and rec.get("disc_sha256") != file_sha256(disc_path):
        raise ValueError(f"{what}: computed with another bound file of the disc (or without a recorded checksum)")


def load_cert(path):
    """The certificate, with the SHA-256 checksum of its file under the key sha256."""
    with gzip.open(path, "rt") as f:
        c = json.load(f)
    c["sha256"] = file_sha256(path)
    c["v"] = [[int(n) for n in row] for row in c["v"]]
    c["lam"] = [int(n) for n in c["lam"]]
    c["g"] = [[float.fromhex(x) for x in row] for row in c["g"]]
    for key in ("h", "Hc", "delta"):
        c[key] = float.fromhex(c[key])
    return c


def cert_rows(c):
    """Exact balls of the coefficients of vbar and lambar of a certificate."""
    B = c["B"]
    rows = [[from_fixed(n, B) for n in row] for row in c["v"]]
    lam = [from_fixed(n, B) for n in c["lam"]]
    return rows, lam
