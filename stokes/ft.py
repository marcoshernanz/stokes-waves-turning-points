"""Fourier-Taylor polynomials with ball (Arb) coefficients.

An FT object represents a function

    f(q, t) = sum_{j=0}^{d} sum_{k=-n}^{n} c[j][k] exp(i k q) t^j

with real ball coefficients c[j][k].  For every fixed j the coefficients are stored
as an arb_poly holding the Laurent polynomial z^n * sum_k c[j][k] z^k.  All
operations are exact ball arithmetic: the true result is contained in the output.

Even functions have c[j][-k] = c[j][k].  Functions of the form i*(odd real function)
have real antisymmetric coefficients and are represented in the same way.
"""
from flint import arb, arb_poly

ZERO = arb(0)


def _pad(P, m):
    """Coefficient list of an arb_poly padded with zeros to length m."""
    c = P.coeffs()
    if len(c) < m:
        c = c + [ZERO] * (m - len(c))
    return c


class FT:
    __slots__ = ("n", "polys")

    def __init__(self, n, polys):
        self.n = n
        self.polys = polys          # list of arb_poly, one per power of t

    # ---------- constructors ----------
    @staticmethod
    def from_rows(rows):
        """rows[j] is the list of coefficients for k = -n..n (length 2n+1)."""
        n = (len(rows[0]) - 1) // 2
        return FT(n, [arb_poly(list(r)) for r in rows])

    @staticmethod
    def from_even(rows):
        """rows[j][k], k = 0..n, are the coefficients of an even function."""
        n = max(len(r) for r in rows) - 1
        out = []
        for r in rows:
            r = list(r) + [ZERO] * (n + 1 - len(r))
            out.append(arb_poly(r[:0:-1] + r))
        return FT(n, out)

    @staticmethod
    def const(c):
        return FT(0, [arb_poly([arb(c)])])

    @staticmethod
    def affine(c0, c1):
        """The function c0 + c1*t (independent of q)."""
        return FT(0, [arb_poly([arb(c0)]), arb_poly([arb(c1)])])

    # ---------- access ----------
    @property
    def d(self):
        return len(self.polys) - 1

    def rows(self):
        """List over j of coefficient lists for k = -n..n."""
        return [_pad(P, 2 * self.n + 1) for P in self.polys]

    def even_rows(self):
        """List over j of coefficient lists for k = 0..n (the caller knows f is even)."""
        return [r[self.n:] for r in self.rows()]

    def coeff(self, j, k):
        if j > self.d or abs(k) > self.n:
            return ZERO
        i = k + self.n
        P = self.polys[j]
        return P[i] if i < P.length() else ZERO

    # ---------- linear operations ----------
    def _lift(self, n):
        """Polys re-centered to half-width n >= self.n."""
        if n == self.n:
            return self.polys
        return [P.left_shift(n - self.n) for P in self.polys]

    def __add__(self, other):
        n = max(self.n, other.n)
        a, b = self._lift(n), other._lift(n)
        d = max(len(a), len(b))
        zero = arb_poly([])
        a = a + [zero] * (d - len(a))
        b = b + [zero] * (d - len(b))
        return FT(n, [x + y for x, y in zip(a, b)])

    def __neg__(self):
        return FT(self.n, [-P for P in self.polys])

    def __sub__(self, other):
        return self + (-other)

    def scale(self, c):
        c = arb(c)
        return FT(self.n, [P * c for P in self.polys])

    def __mul__(self, other):
        """Product of the two functions (convolution in k, Cauchy product in t)."""
        d = self.d + other.d
        out = [arb_poly([]) for _ in range(d + 1)]
        for i, P in enumerate(self.polys):
            if P.length() == 0:
                continue
            for j, Q in enumerate(other.polys):
                if Q.length() == 0:
                    continue
                out[i + j] = out[i + j] + P * Q
        return FT(self.n + other.n, out)

    def mul_trunc(self, other, d):
        """Product truncated to powers t^0..t^d (used for numerics only)."""
        out = [arb_poly([]) for _ in range(d + 1)]
        for i, P in enumerate(self.polys):
            if i > d or P.length() == 0:
                continue
            for j, Q in enumerate(other.polys):
                if i + j > d:
                    break
                if Q.length() == 0:
                    continue
                out[i + j] = out[i + j] + P * Q
        return FT(self.n + other.n, out)

    def _weighted(self, wfun):
        n = self.n
        out = []
        for r in self.rows():
            out.append(arb_poly([r[i] * wfun(i - n) for i in range(2 * n + 1)]))
        return FT(n, out)

    def absD(self):
        """|D| f : multiply the k-th coefficient by |k|."""
        return self._weighted(abs)

    def mul_symbol(self, d):
        """Multiply the k-th coefficient by d[|k|] (a list of balls of length >= n+1)."""
        return self._weighted(lambda k: d[abs(k)])

    def kmul(self):
        """Multiply the k-th coefficient by k; this is -i * d/dq."""
        return self._weighted(lambda k: k)

    def lam_inv(self):
        """Lambda^{-1} f : divide the k-th coefficient by max(1,|k|)."""
        n = self.n
        out = []
        for r in self.rows():
            out.append(arb_poly([r[i] / max(1, abs(i - n)) for i in range(2 * n + 1)]))
        return FT(n, out)

    # ---------- truncation (numerics) and evaluation ----------
    def trunc_t(self, d):
        return FT(self.n, self.polys[: d + 1])

    def trunc_k(self, n):
        """Drop Fourier modes |k| > n."""
        if n >= self.n:
            return self
        s = self.n - n
        return FT(n, [P.right_shift(s).truncate(2 * n + 1) for P in self.polys])

    def tail_k(self, n):
        """Keep only Fourier modes |k| > n."""
        return self - self.trunc_k(n)

    def mid(self):
        """Same polynomial with all radii set to zero (numerics only)."""
        return FT(self.n, [arb_poly([c.mid() for c in P.coeffs()]) for P in self.polys])

    def eval_t(self, t):
        """The function of q at a fixed value of t, as an FT of degree 0 in t."""
        t = arb(t)
        acc = arb_poly([])
        for P in reversed(self.polys):
            acc = acc * t + P
        return FT(self.n, [acc])

    def rescale_t(self, s):
        """f(q, s*t)."""
        s = arb(s)
        out, f = [], arb(1)
        for P in self.polys:
            out.append(P * f)
            f = f * s
        return FT(self.n, out)

    # ---------- norms (upper bounds, valid for all |t| <= 1) ----------
    def norm_Y_by_order(self):
        """List over j of sum_k |c[j][k]| as arb upper bounds."""
        out = []
        for P in self.polys:
            s = arb(0)
            for c in P.coeffs():
                s += abs(c)
            out.append(arb(s.upper()))
        return out

    def norm_X_by_order(self):
        """List over j of sum_k max(1,|k|) |c[j][k]| as arb upper bounds."""
        n = self.n
        out = []
        for r in self.rows():
            s = arb(0)
            for i, c in enumerate(r):
                s += abs(c) * max(1, abs(i - n))
            out.append(arb(s.upper()))
        return out

    def norm_Y(self):
        """Upper bound for sup_{|t|<=1} ||f(., t)||_Y."""
        s = arb(0)
        for x in self.norm_Y_by_order():
            s += x
        return arb(s.upper())

    def norm_X(self):
        s = arb(0)
        for x in self.norm_X_by_order():
            s += x
        return arb(s.upper())

    def max_rad(self):
        m = 0.0
        for P in self.polys:
            for c in P.coeffs():
                m = max(m, float(c.rad()))
        return m
