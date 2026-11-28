"""Midpoint-radius matrices in double precision with a priori rounding error bounds.

A real matrix A is enclosed entrywise as |A - Am| <= Ar with double precision arrays
Am, Ar >= 0.  The bounds below use only the standard model of IEEE 754 binary64
arithmetic in round-to-nearest,

    fl(a op b) = (a op b)(1 + d),  |d| <= u = 2^-53       (no overflow),

with an absolute term for underflow, and the classical bound for inner products
evaluated in any order (with or without fused multiply-add),

    |fl(x.y) - x.y| <= gamma_n |x|.|y|,   gamma_n = n u / (1 - n u),

see N. J. Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., Section 3.1
and Section 3.5.  Matrix products are computed by the C routine of kernel.c, which evaluates
every entry as a sum of the n products by explicit loops (no BLAS).  All inflation factors
are chosen with a wide margin.  A result that is not finite raises an error.
"""
import math

import numpy as np

from . import kernel

U = 2.0 ** -53
ETA = 1e-300          # absolute term for underflow, see matmul
BIG = 2.0 ** 75       # largest n * (max |A| + max radius of A + 2) that matmul accepts


def gamma(n):
    """A double that is >= n u / (1 - n u).  (n + 2) u >= n u / (1 - n u) holds if and only if
    n (n + 2) u <= 2, that is for n up to about 9.5e7.  The programs use n < 1e4."""
    assert 0 < n <= 2 ** 26
    return (n + 2) * U


def up(n):
    """A factor F such that for nonnegative doubles the computed value s of a sum of n
    terms, or of an inner product of length n, satisfies  true <= F * s  (rounded)."""
    return 1.0 + 4.0 * (n + 8) * U


def matmul(Am, Ar, Bm, Br):
    """Enclosure of the product of two midpoint-radius matrices.  Ar or Br may be None (exact)."""
    n = Am.shape[1]
    Cm = kernel.matmul(Am, Bm)
    aA, aB = np.abs(Am), np.abs(Bm)
    # Underflow.  A rounded operation with a result below 2^-1022 has an absolute error of at most
    # 2^-1075 in place of the relative error u.  In the three products of the kernel this adds at
    # most n 2^-1075 to an entry.  The entrywise products gamma(n) |B|, G (1 + 4u) and H (1 + 4u)
    # can each be too small by 2^-1075, and these deficits are multiplied by |A| or by the radii of
    # A and summed over n terms.  With the condition below all of this is less than
    # 2 BIG 2^-1075 + 3 n 2^-1075 < 2e-301, which the term ETA of the radius contains.
    big = float(aA.max(initial=0.0)) + (float(np.abs(Ar).max(initial=0.0)) if Ar is not None else 0.0)
    if not n * (big + 2.0) <= BIG:
        raise FloatingPointError("mr.matmul: entries too large for the underflow term (or not a number)")
    G = gamma(n) * aB
    if Br is not None:
        G = G + Br
    E = kernel.matmul(aA, G * (1.0 + 4 * U))
    if Ar is not None:
        H = aB if Br is None else aB + Br
        E = E + kernel.matmul(Ar, H * (1.0 + 4 * U))
    Cr = E * up(n + 4) + ETA
    check_finite(Cm, Cr)
    return Cm, Cr


def kernel_id():
    """Short identification of the matrix product in use, stored with every result."""
    return "kernel.c " + kernel.ident()["source_sha256"][:16]


def check_finite(*arrays):
    """Stop if an entry is infinite or not a number (overflow, or invalid data)."""
    for a in arrays:
        if not np.isfinite(a).all():
            raise FloatingPointError("non-finite entry in a midpoint-radius matrix")


def fmax(*xs):
    """Maximum of doubles.  A NaN raises an error instead of being dropped: the built-in
    max(1.0, nan) returns 1.0, which would discard an invalid bound silently."""
    best = None
    for x in xs:
        x = float(x)
        if x != x:
            raise FloatingPointError("NaN in a maximum of bounds")
        if best is None or x > best:
            best = x
    return best


def finite(**bounds):
    """Raises an error if one of the named bounds is NaN or infinite."""
    for name, x in bounds.items():
        if not math.isfinite(float(x)):
            raise FloatingPointError("the bound %s is not finite" % name)


def add(Am, Ar, Bm, Br):
    """Enclosure of A + B."""
    Cm = Am + Bm
    Cr = (Ar + Br + U * np.abs(Cm)) * (1.0 + 8 * U) + ETA
    return Cm, Cr


def col_norms(Am, Ar, wrow, wcol):
    """Upper bounds for (1/wcol_j) sum_i wrow_i |A_ij| (weights are exact positive doubles)."""
    A = np.abs(Am)
    if Ar is not None:
        A = A + Ar
    s = (wrow[:, None] * A).sum(axis=0) / wcol
    s = s * up(A.shape[0] + 8) + ETA
    check_finite(s)
    return s


def from_arb(xs):
    """Midpoint-radius double enclosure of a list of balls: returns (mid, rad) arrays."""
    from flint import arb
    m = np.empty(len(xs))
    r = np.empty(len(xs))
    for i, x in enumerate(xs):
        d = float(x.mid())
        e = abs(x - arb(d)).upper()
        m[i] = d
        r[i] = float(e) * (1.0 + 2.0 ** -50) + (1e-320 if e > 0 else 0.0)
    return m, r
