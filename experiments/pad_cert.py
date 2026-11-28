"""Copy a certificate of a disc with a larger number of modes (the new coefficients are zero).

    python experiments/pad_cert.py in.json.gz out.json.gz M

Used to continue a chain with more modes: stokes/chain.py resumes after the last disc of its output
directory.  The copy is only a starting point.  It is not verified and not used in any proof.
"""
import os
import sys

from stokes.cert import load_cert, save_cert

src, dst, M = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = load_cert(src)
assert M >= c["M"]
c["v"] = [row + [0] * (M - c["M"]) for row in c["v"]]
c["M"] = M
os.makedirs(os.path.dirname(dst), exist_ok=True)
save_cert(dst, c)
print(f"disc {c['index']}: {len(c['v'])} Taylor coefficients, M = {M}")
