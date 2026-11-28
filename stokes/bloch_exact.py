"""Exact Taylor coefficients at H = 0 of the four small eigenvalues for Bloch perturbations.

Everything here is exact arithmetic with rational numbers.  The wave is expanded in powers of the
height, w = H v, v = sum_j v_j H^j, lam = sum_j lam_j H^j, with v_0 = cos(u)/2 and lam_0 = 1, and the
Bloch exponent is mu = m H with a rational m.  In the notation of bloch.py the pencil has at H = 0
the eigenvalue sigma = 0 with a four-dimensional generalized eigenspace, spanned by the unit vectors
of the coordinates

    pi_1 = (k, 0),   pi_2 = (varphi, 0),   pi_3 = (k, 1),   pi_4 = (k, -1),

and the invariant subspace (V(H), Lam(H)) with V_j[pi_i] = delta_ij is a formal power series in H
whose coefficients are determined by a recursion over the rationals.  The program computes Lam(H) up
to a given order, its characteristic polynomial

    x^4 + b x^3 + c x^2 + d x + e,

and the discriminant of this polynomial as a power series in H.

    python -m stokes.bloch_exact [order] [m]
"""
import sys
from fractions import Fraction as Fr


def sgn(n):
    return 1 if n >= 0 else -1


class Ser:
    """Truncated power series in H whose coefficients are trigonometric polynomials with rational
    coefficients: c[j] is a dict {n: coefficient of exp(i n u) H^j}.  P is the highest order kept."""

    def __init__(self, P, c=None):
        self.P = P
        self.c = [dict() for _ in range(P + 1)] if c is None else c

    @staticmethod
    def mode(P, n, val=1):
        s = Ser(P)
        s.c[0][n] = Fr(val)
        return s

    def copy(self):
        return Ser(self.P, [dict(d) for d in self.c])

    def __add__(self, o):
        out = self.copy()
        for j in range(self.P + 1):
            for n, x in o.c[j].items():
                out.c[j][n] = out.c[j].get(n, 0) + x
        return out

    def __neg__(self):
        return Ser(self.P, [{n: -x for n, x in d.items()} for d in self.c])

    def __sub__(self, o):
        return self + (-o)

    def scale(self, a):
        a = Fr(a)
        return Ser(self.P, [{n: a * x for n, x in d.items()} for d in self.c])

    def __mul__(self, o):
        out = Ser(self.P)
        for i in range(self.P + 1):
            if not self.c[i]:
                continue
            for j in range(self.P + 1 - i):
                if not o.c[j]:
                    continue
                d = out.c[i + j]
                for n1, x in self.c[i].items():
                    for n2, y in o.c[j].items():
                        d[n1 + n2] = d.get(n1 + n2, 0) + x * y
        return out

    def weighted(self, f):
        return Ser(self.P, [{n: f(n) * x for n, x in d.items()} for d in self.c])

    def shift(self):
        """Multiplication by H."""
        return Ser(self.P, [dict()] + [dict(d) for d in self.c[: self.P]])

    def coeff(self, j, n):
        return self.c[j].get(n, Fr(0))


def stokes_series(P):
    """v and lam (list of rationals) up to the order P in H."""
    v = Ser(P)
    v.c[0] = {1: Fr(1, 4), -1: Fr(1, 4)}
    lam = [Fr(1)] + [Fr(0)] * P
    for j in range(1, P + 1):
        Dv = v.weighted(abs)
        Q = v * Dv + (v * v).weighted(abs).scale(Fr(1, 2))
        rhs = dict(Q.c[j - 1])
        for i in range(1, j):
            for n, x in Dv.c[j - i].items():
                rhs[n] = rhs.get(n, 0) - lam[i] * x
        assert rhs.get(1, 0) == rhs.get(-1, 0)
        lam[j] = 4 * rhs.get(1, Fr(0))
        new = {}
        for n, x in rhs.items():
            if abs(n) != 1 and x != 0:
                new[n] = x / (abs(n) - 1)
        s = sum(x for n, x in new.items() if n % 2 == 1 and n > 0)
        new[1] = -s
        new[-1] = -s
        v.c[j] = new
    return v, lam


class Pencil:
    def __init__(self, P, m):
        self.P, self.m = P, Fr(m)
        v, lam = stokes_series(P)
        self.v, self.lam = v, lam
        self.om = v.shift()
        self.dom = self.om.weighted(abs)
        self.kom = self.om.weighted(lambda n: n)

    def lam_mul(self, f):
        out = Ser(self.P)
        for i, l in enumerate(self.lam):
            if l == 0:
                continue
            g = f.scale(l)
            for _ in range(i):
                g = g.shift()
            out = out + g
        return out

    @staticmethod
    def S(f):
        return f.weighted(sgn)

    def absD(self, f):
        return f.weighted(abs) + self.S(f).shift().scale(self.m)

    def M(self, k):
        return k + self.dom * k - self.kom * self.S(k)

    def Mstar(self, f):
        return f + self.dom * f + self.S(self.kom * f)

    def L(self, k):
        Dk = self.absD(k)
        return self.lam_mul(Dk) - k - self.dom * k - self.om * Dk - self.absD(self.om * k)

    def Acal(self, k, phi):
        return self.absD(phi), self.L(k)

    def Bcal(self, k, phi):
        return self.M(k), self.lam_mul(self.S(k).scale(2) - self.Mstar(phi))


def small_block(P, m=1):
    """Lam(H) up to the order P: Lam[i][j] is a list of P+1 rationals."""
    pen = Pencil(P, m)
    Vk = [Ser.mode(P, 0), Ser(P), Ser.mode(P, 1), Ser.mode(P, -1)]
    Vp = [Ser(P), Ser.mode(P, 0), Ser(P), Ser(P)]
    Lam = [[[Fr(0)] * (P + 1) for _ in range(4)] for _ in range(4)]
    Lam[1][0][0] = Fr(1)

    def residual(order):
        """Coefficient of H^order of F_j = sum_i Bcal V_i Lam_ij - Acal V_j, as dicts (F1, F2)."""
        BV = [pen.Bcal(Vk[i], Vp[i]) for i in range(4)]
        out = []
        for j in range(4):
            A1, A2 = pen.Acal(Vk[j], Vp[j])
            f1, f2 = dict(), dict()
            for n, x in A1.c[order].items():
                f1[n] = f1.get(n, 0) - x
            for n, x in A2.c[order].items():
                f2[n] = f2.get(n, 0) - x
            for i in range(4):
                for a in range(order + 1):
                    l = Lam[i][j][a]
                    if l == 0:
                        continue
                    for n, x in BV[i][0].c[order - a].items():
                        f1[n] = f1.get(n, 0) + l * x
                    for n, x in BV[i][1].c[order - a].items():
                        f2[n] = f2.get(n, 0) + l * x
            out.append((f1, f2))
        return out

    r0 = residual(0)
    assert all(x == 0 for f in r0 for d in f for x in d.values()), "the subspace at H = 0"
    for order in range(1, P + 1):
        G = residual(order)
        for j in (1, 2, 3, 0):
            g1, g2 = G[j]
            R1 = {n: -x for n, x in g1.items()}
            R2 = {n: -x for n, x in g2.items()}
            if j == 0:
                # the term Bcal_0 V_1 Lam0_10 with the new coefficient of V_1
                for n, x in Vk[1].c[order].items():
                    R1[n] = R1.get(n, 0) - x
                    R2[n] = R2.get(n, 0) - 2 * sgn(n) * x
                for n, x in Vp[1].c[order].items():
                    R2[n] = R2.get(n, 0) + x
            get1 = lambda n: R1.get(n, Fr(0))
            get2 = lambda n: R2.get(n, Fr(0))
            Lam[0][j][order] = get1(0)
            Lam[1][j][order] = 2 * get1(0) - get2(0)
            Lam[2][j][order] = get2(1) / 2
            Lam[3][j][order] = -get2(-1) / 2
            newk, newp = {}, {}
            newp[1] = Lam[2][j][order] - get1(1)
            newp[-1] = Lam[3][j][order] - get1(-1)
            for n in set(R1) | set(R2):
                if abs(n) >= 2:
                    newp[n] = -get1(n) / abs(n)
                    newk[n] = -get2(n) / (abs(n) - 1)
            Vk[j].c[order] = {n: x for n, x in newk.items() if x != 0}
            Vp[j].c[order] = {n: x for n, x in newp.items() if x != 0}
        chk = residual(order)
        assert all(x == 0 for f in chk for d in f for x in d.values()), f"order {order}"
    return Lam


# ---------- scalar power series ----------

def ps_mul(a, b):
    P = len(a) - 1
    out = [Fr(0)] * (P + 1)
    for i, x in enumerate(a):
        if x == 0:
            continue
        for j in range(P + 1 - i):
            out[i + j] += x * b[j]
    return out


def ps_add(a, b):
    return [x + y for x, y in zip(a, b)]


def ps_scale(a, s):
    return [Fr(s) * x for x in a]


def charpoly(Lam):
    """Coefficients (b, c, d, e) of det(x - Lam) = x^4 + b x^3 + c x^2 + d x + e (Faddeev-LeVerrier)."""
    n = 4
    P = len(Lam[0][0]) - 1
    zero = [Fr(0)] * (P + 1)
    one = [Fr(1)] + [Fr(0)] * P
    Mk = [[one if i == j else zero for j in range(n)] for i in range(n)]
    coeffs = []
    for k in range(1, n + 1):
        AM = [[zero for _ in range(n)] for _ in range(n)]
        for i in range(n):
            for j in range(n):
                acc = zero
                for l in range(n):
                    acc = ps_add(acc, ps_mul(Lam[i][l], Mk[l][j]))
                AM[i][j] = acc
        tr = zero
        for i in range(n):
            tr = ps_add(tr, AM[i][i])
        ck = ps_scale(tr, Fr(-1, k))
        coeffs.append(ck)
        Mk = [[ps_add(AM[i][j], ck) if i == j else AM[i][j] for j in range(n)] for i in range(n)]
    return coeffs


def quartic_disc(b, c, d, e, mul, add, scale, majorant=False):
    """Discriminant of x^4 + b x^3 + c x^2 + d x + e for elements of a commutative ring.
    With majorant=True all sixteen terms are added with positive signs."""
    def prod(*xs):
        out = xs[0]
        for x in xs[1:]:
            out = mul(out, x)
        return out
    terms = [
        (256, (e, e, e)), (-192, (b, d, e, e)), (-128, (c, c, e, e)), (144, (c, d, d, e)),
        (-27, (d, d, d, d)), (144, (b, b, c, e, e)), (-6, (b, b, d, d, e)), (-80, (b, c, c, d, e)),
        (18, (b, c, d, d, d)), (16, (c, c, c, c, e)), (-4, (c, c, c, d, d)), (-27, (b, b, b, b, e, e)),
        (18, (b, b, b, c, d, e)), (-4, (b, b, b, d, d, d)), (-4, (b, b, c, c, c, e)), (1, (b, b, c, c, d, d)),
    ]
    out = None
    for s, fac in terms:
        t = scale(prod(*fac), abs(s) if majorant else s)
        out = t if out is None else add(out, t)
    return out


def discriminant_series(P, m=1):
    Lam = small_block(P, m)
    b, c, d, e = charpoly(Lam)
    return quartic_disc(b, c, d, e, ps_mul, ps_add, ps_scale), (b, c, d, e), Lam


if __name__ == "__main__":
    P = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    m = Fr(sys.argv[2]) if len(sys.argv) > 2 else Fr(1)
    D, (b, c, d, e), Lam = discriminant_series(P, m)
    v, lam = stokes_series(P)
    print("lam =", " + ".join(f"({x}) H^{j}" for j, x in enumerate(lam) if x != 0))
    for name, s in (("b", b), ("c", c), ("d", d), ("e", e)):
        print(name, "=", " + ".join(f"({x}) H^{j}" for j, x in enumerate(s) if x != 0))
    print("discriminant:")
    for j, x in enumerate(D):
        print(f"  H^{j}: {x}")
