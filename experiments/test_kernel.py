"""Tests of the C matrix product (stokes/kernel.c) and of the enclosure mr.matmul built on it.

1. kernel.matmul against exact rational arithmetic: for random matrices of many shapes (including
   the block boundaries of the kernel) the error of every entry is compared with the bound
   gamma_n sum_k |a_ik||b_kj| that mr.py assumes.
2. mr.matmul: random midpoint-radius matrices and random exact matrices inside them; every entry of
   the exact product must lie in the computed enclosure.
3. kernel.matmul against the loop c <- round(c + a_ik b_kj), k = 0, ..., n-1, evaluated with exact
   rational arithmetic and correct rounding: the results must agree bit for bit (on arm64, where each
   step of the kernel is a fused multiply-add).
4. Underflow: products with entries of B in the subnormal range lie in their enclosures, and matrices
   that are too large for the underflow term of mr.matmul are refused.  Complex input is refused.
5. Comparison with numpy on large matrices, and the speed of both.

    python experiments/test_kernel.py
"""
import time
from fractions import Fraction as Fr

import numpy as np

from stokes import kernel, mr


def exact_product(A, B):
    m, n = A.shape
    p = B.shape[1]
    FA = [[Fr(float(x)) for x in row] for row in A]
    FB = [[Fr(float(x)) for x in row] for row in B]
    return [[sum(FA[i][k] * FB[k][j] for k in range(n)) for j in range(p)] for i in range(m)]


def test_bound(rng):
    worst = 0.0
    # the kernel works on 4 rows and 8 columns at a time, in blocks of 256 summation indices,
    # 96 rows and 2048 columns; the shapes cross each of these boundaries
    shapes = [(1, 1, 1), (2, 3, 4), (5, 4, 3), (4, 8, 8), (9, 17, 15), (7, 1, 9), (1, 200, 1), (3, 255, 2),
              (3, 256, 2), (5, 257, 9), (7, 513, 3), (97, 3, 9), (98, 258, 10), (193, 2, 3), (3, 5, 2049),
              (2, 3, 4100)]
    for (m, n, p) in shapes:
        for scale in (1.0, 1e-8, 1e8):
            A = rng.standard_normal((m, n)) * 10.0 ** rng.integers(-6, 7, size=(m, n))
            B = rng.standard_normal((n, p)) * scale
            C = kernel.matmul(A, B)
            X = exact_product(A, B)
            aA, aB = np.abs(A), np.abs(B)
            S = exact_product(aA, aB)
            g = Fr(n) * Fr(1, 2 ** 53) / (1 - Fr(n) * Fr(1, 2 ** 53))
            for i in range(m):
                for j in range(p):
                    err = abs(Fr(float(C[i, j])) - X[i][j])
                    bound = g * S[i][j]
                    assert err <= bound, (m, n, p, i, j)
                    if bound > 0:
                        worst = max(worst, float(err / bound))
    print(f"kernel against exact arithmetic: {len(shapes) * 3} cases, largest error/bound = {worst:.3f}")


def test_order(rng):
    """The kernel against recursive summation with one correctly rounded step per index."""
    import platform
    if platform.machine() != "arm64":
        print("order test skipped (no fused multiply-add branch on this machine)")
        return
    count = 0
    for (m, n, p) in [(1, 1, 1), (3, 7, 5), (5, 255, 9), (4, 256, 8), (6, 257, 11), (2, 600, 3), (97, 5, 2), (3, 4, 2050)]:
        A = rng.standard_normal((m, n)) * 10.0 ** rng.integers(-6, 7, size=(m, n))
        B = rng.standard_normal((n, p)) * 10.0 ** rng.integers(-6, 7, size=(n, p))
        C = kernel.matmul(A, B)
        for i in range(m):
            for j in range(p):
                c = 0.0
                for k in range(n):
                    x = Fr(c) + Fr(float(A[i, k])) * Fr(float(B[k, j]))
                    c = x.numerator / x.denominator          # correctly rounded quotient of integers
                assert c == C[i, j], (m, n, p, i, j)
                count += 1
    print(f"kernel equal to recursive summation with fused multiply-add: {count} entries, bit for bit")


def test_enclosure(rng):
    count = 0
    for (m, n, p) in [(3, 5, 4), (4, 66, 3), (2, 258, 5), (6, 17, 9), (97, 2, 3)]:
        for trial in range(4):
            Am = rng.standard_normal((m, n))
            Bm = rng.standard_normal((n, p))
            Ar = np.abs(rng.standard_normal((m, n))) * 10.0 ** rng.integers(-18, -2)
            Br = np.abs(rng.standard_normal((n, p))) * 10.0 ** rng.integers(-18, -2)
            for (ar, br) in [(Ar, Br), (None, Br), (Ar, None), (None, None)]:
                Cm, Cr = mr.matmul(Am, ar, Bm, br)
                for corner in range(3):
                    sa = rng.choice([-1.0, 1.0], size=(m, n))
                    sb = rng.choice([-1.0, 1.0], size=(n, p))
                    FA = [[Fr(float(Am[i, k])) + (Fr(float(ar[i, k])) * int(sa[i, k]) if ar is not None else 0)
                           for k in range(n)] for i in range(m)]
                    FB = [[Fr(float(Bm[k, j])) + (Fr(float(br[k, j])) * int(sb[k, j]) if br is not None else 0)
                           for j in range(p)] for k in range(n)]
                    for i in range(m):
                        for j in range(p):
                            x = sum(FA[i][k] * FB[k][j] for k in range(n))
                            assert abs(x - Fr(float(Cm[i, j]))) <= Fr(float(Cr[i, j])), (m, n, p, i, j)
                            count += 1
    print(f"mr.matmul: {count} exact entries inside their enclosures")


def test_underflow(rng):
    count = 0
    for (m, n, p) in [(1, 1, 1), (3, 5, 4), (9, 17, 3)]:
        for big in (1.0, 1e13, 1e20):
            for tiny in (1e-300, 1e-310, 1e-320):
                Am = rng.standard_normal((m, n)) * big
                Bm = rng.standard_normal((n, p)) * tiny
                Ar = np.abs(rng.standard_normal((m, n))) * big * 1e-10
                Br = np.abs(rng.standard_normal((n, p))) * tiny
                for (ar, br) in [(None, None), (Ar, Br)]:
                    Cm, Cr = mr.matmul(Am, ar, Bm, br)
                    for i in range(m):
                        for j in range(p):
                            # the largest distance of an exact product in the box from the midpoint Cm
                            x = sum(Fr(float(Am[i, k])) * Fr(float(Bm[k, j])) for k in range(n))
                            w = Fr(0)
                            if ar is not None:
                                w = sum(abs(Fr(float(Am[i, k]))) * Fr(float(br[k, j]))
                                        + Fr(float(ar[i, k])) * (abs(Fr(float(Bm[k, j]))) + Fr(float(br[k, j])))
                                        for k in range(n))
                            assert abs(x - Fr(float(Cm[i, j]))) + w <= Fr(float(Cr[i, j])), (m, n, p, big, tiny)
                            count += 1
    for bad in ((np.array([[1e300]]), np.array([[1e-310]])),):
        try:
            mr.matmul(bad[0], None, bad[1], None)
        except FloatingPointError:
            pass
        else:
            raise AssertionError("a matrix beyond the underflow term was accepted")
    try:
        kernel.matmul(np.ones((2, 2), dtype=complex), np.ones((2, 2)))
    except TypeError:
        pass
    else:
        raise AssertionError("complex input was accepted")
    print(f"underflow: {count} boxes with subnormal factors inside their enclosures, "
          "too large and complex input refused")


def test_large(rng):
    for (m, n, p) in [(700, 650, 600), (1280, 1122, 1122)]:
        A = rng.standard_normal((m, n))
        B = rng.standard_normal((n, p))
        t = time.process_time()
        C1 = A @ B
        t1 = time.process_time() - t
        t = time.process_time()
        C2 = kernel.matmul(A, B)
        t2 = time.process_time() - t
        dev = float(np.abs(C1 - C2).max() / (np.abs(A) @ np.abs(B)).max())
        assert dev < 4 * n * mr.U
        print(f"{m} x {n} x {p}: numpy {t1:.2f} s, kernel {t2:.2f} s (processor time), "
              f"largest difference / (|A||B|) = {dev:.1e}, entries that differ: {int((C1 != C2).sum())}")


if __name__ == "__main__":
    print(kernel.ident())
    rng = np.random.default_rng(20261117)
    test_bound(rng)
    test_order(rng)
    test_enclosure(rng)
    test_underflow(rng)
    test_large(rng)
