"""Print the verified folds and critical points of the energy of a summary file as Markdown tables.

    python -m stokes.summary data/summary_b.json

The numbers are the common leading digits of the verified enclosures, so every printed digit
is correct (the last one may be followed by anything).
"""
import argparse
import json
from decimal import Decimal, getcontext

PI = Decimal("3.14159265358979323846264338327950288419716939937510")


def common(lo, hi):
    """The longest common prefix of two decimal strings (at least one digit after the point)."""
    n = 0
    while n < min(len(lo), len(hi)) and lo[n] == hi[n]:
        n += 1
    return lo[:n]


def width(lo, hi):
    return float(Decimal(hi) - Decimal(lo))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("summary")
    a = ap.parse_args()
    with open(a.summary) as f:
        s = json.load(f)
    getcontext().prec = 50
    print(f"{s['n_discs']} discs, branch verified for 0 <= H <= {s['H_end_decimal']}")
    if "odd_verified" in s:
        print(f"kernel on odd functions verified: {s['odd_verified']}"
              + (f" (kappa_o <= {s['odd_kappa_max']:.1f})" if s["odd_verified"] else ""))
    print()
    print("| fold | type | H | lam = c^2 | steepness H/2pi | width of the H interval | index step |")
    print("|---|---|---|---|---|---|---|")
    for j, z in enumerate(s["zeros_lam"]):
        st = common(str(Decimal(z["H"][0]) / (2 * PI)), str(Decimal(z["H"][1]) / (2 * PI)))
        print(f"| {j + 1} | {z['kind']} | {common(*z['H'])} | {common(*z['lam'])} | {st} | "
              f"{width(*z['H']):.1e} | {z['index_step']:+d} |")
    if "zeros_E" in s:
        print()
        print("| energy critical point | type | H | E | steepness H/2pi | 2 pi E |")
        print("|---|---|---|---|---|---|")
        for j, z in enumerate(s["zeros_E"]):
            st = common(str(Decimal(z["H"][0]) / (2 * PI)), str(Decimal(z["H"][1]) / (2 * PI)))
            en = common(str(Decimal(z["E"][0]) * 2 * PI), str(Decimal(z["E"][1]) * 2 * PI))
            print(f"| {j + 1} | {z['kind']} | {common(*z['H'])} | {common(*z['E'])} | {st} | {en} |")


if __name__ == "__main__":
    main()
