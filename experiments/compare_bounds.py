"""Compare recomputed bounds with the stored ones, field by field.

Every JSON file (and every line of a file of JSON lines) below the new directory is compared with the
file of the same name below the old one.  The fields that describe the run and not the result
(time, kernel, checksums, commit) are left out.  All other fields must be equal, and every field that
differs is listed with the two values and, for numbers, the relative difference.  A ball, stored as
[mantissa, exponent, radius] (stokes/cert.py), is compared by the value of its midpoint, and the
relative difference of the radii is given in the text.

    python experiments/compare_bounds.py data/new data [--dirs bounds_b graph_b ...]
"""
import argparse
import json
import os
from fractions import Fraction

SKIP = {"seconds", "matmul", "cert_sha256", "disc_sha256", "code", "time", "build_seconds"}


def number(x):
    """The value of x as a float if x is a number or a string that denotes one, else None."""
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        try:
            return float.fromhex(x) if "0x" in x else float(x)
        except ValueError:
            return None
    return None


def ball(x):
    """(midpoint, radius) if x is a stored ball [mantissa, exponent, radius], else None."""
    if (isinstance(x, list) and len(x) == 3 and isinstance(x[0], str) and type(x[1]) is int
            and isinstance(x[2], (int, float)) and not isinstance(x[2], bool)):
        try:
            return Fraction(int(x[0])) * Fraction(2) ** x[1], float(x[2])
        except ValueError:
            return None
    return None


def diff(a, b, path, out):
    if ball(a) is not None and ball(b) is not None:
        if a != b:
            (ma, ra), (mb, rb) = ball(a), ball(b)
            m, r = max(abs(ma), abs(mb)), max(ra, rb)
            rel = float(abs(ma - mb) / m) if m > 0 else 0.0
            relr = abs(ra - rb) / r if r > 0 else 0.0
            out.append((path, f"new {a!r} old {b!r}  (radii relative {relr:.2e})", rel))
    elif isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in SKIP:
                continue
            if k not in a or k not in b:
                out.append((path + "/" + k, "only in the " + ("old" if k in b else "new") + " file", None))
            else:
                diff(a[k], b[k], path + "/" + k, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, f"lengths {len(a)} and {len(b)}", None))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                diff(x, y, f"{path}[{i}]", out)
    elif a != b:
        x, y = number(a), number(b)
        rel = None
        if x is not None and y is not None:
            rel = abs(x - y) / max(abs(x), abs(y)) if max(abs(x), abs(y)) > 0 else 0.0
        out.append((path, f"new {a!r} old {b!r}", rel))


def records(path):
    with open(path) as f:
        if path.endswith(".jsonl"):
            return [json.loads(line) for line in f if line.strip()]
        return [json.load(f)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("new")
    ap.add_argument("old")
    ap.add_argument("--dirs", nargs="*", default=None)
    a = ap.parse_args()
    dirs = a.dirs if a.dirs is not None else [""] + sorted(
        d for d in os.listdir(a.new) if os.path.isdir(os.path.join(a.new, d)) and d not in ("logs", "src"))
    same = changed = missing = 0
    worst = {}
    for d in dirs:
        nd, od = os.path.join(a.new, d), os.path.join(a.old, d)
        for name in sorted(os.listdir(nd)):
            if not name.endswith((".json", ".jsonl")) or name in ("code.json", "tasks.jsonl"):
                continue
            np_, op = os.path.join(nd, name), os.path.join(od, name)
            if not os.path.exists(op):
                missing += 1
                print(f"{os.path.join(d, name)}: no stored file")
                continue
            rn, ro = records(np_), records(op)
            out = []
            if len(rn) != len(ro):
                out.append(("", f"{len(rn)} and {len(ro)} records", None))
            for i, (x, y) in enumerate(zip(rn, ro)):
                diff(x, y, f"[{i}]" if name.endswith(".jsonl") else "", out)
            if out:
                changed += 1
                for path, text, rel in out:
                    key = path.split("/")[-1].split("[")[0]
                    if rel is not None:
                        worst[key] = max(worst.get(key, 0.0), rel)
                    print(f"{os.path.join(d, name)}{path}: {text}" + (f"  (relative {rel:.2e})" if rel is not None else ""))
            else:
                same += 1
    print(f"{same} files equal in every compared field, {changed} with differences, {missing} without a stored file")
    if worst:
        print("largest relative difference by field: " + ", ".join(f"{k} {v:.2e}" for k, v in sorted(worst.items())))


if __name__ == "__main__":
    main()
