"""Certified sign changes for the sharpness examples (interval arithmetic).

For every example, the difference D(s) of the two trajectories is evaluated with
mpmath interval arithmetic at points bracketing each numerically located crossing.
A bracket is certified when the interval enclosures at its two end points have
strictly opposite signs; by continuity D then has a zero inside the bracket.
Certified brackets are pairwise disjoint, so the number of certified brackets is
a rigorous lower bound on the number of sign changes. Together with the upper
bounds of Theorems 4, 5 and 7 this proves that the bounds are attained.
Parameters are entered as decimal strings, so the certificate refers exactly to
the printed (rational) parameter values.
Run:  python certify.py   (mpmath)  -> certify.json
"""
import json, itertools
from mpmath import iv, mp, mpf

iv.prec = 200
mp.prec = 200
I = lambda x: iv.mpf(str(x))


def lin(g, p, d):
    g, p, d = I(g), I(p), I(d)
    return lambda s: p + (g - p) * iv.exp(-d * s)


def logl(c, k, b):
    c, k, b = I(c), I(k), I(b)
    return lambda s: 1 / (1 + iv.exp(-(c + k * iv.exp(-b * s))))


def certify(fA, fB, approx_roots, rel=1e-6):
    out = []
    for r in approx_roots:
        lo, hi = I(mpf(r) * (1 - rel)), I(mpf(r) * (1 + rel))
        dlo, dhi = fA(lo) - fB(lo), fA(hi) - fB(hi)
        ok = (dlo.b < 0 and dhi.a > 0) or (dlo.a > 0 and dhi.b < 0)
        out.append({"approx_root": r, "bracket_rel_halfwidth": rel, "certified": bool(ok)})
    return out


def roots_float(f, a=1e-7, b=2000.0, n=400000):
    import numpy as np
    from scipy.optimize import brentq
    s = np.concatenate([np.geomspace(a, 1, n // 2), np.geomspace(1, b, n // 2)[1:]])
    v = f(s)
    idx = np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]
    return [brentq(f, s[i], s[i + 1], xtol=1e-14) for i in idx]


import numpy as np
from scipy.special import expit
OUT = {}

# Theorem 4 (linear rule), printed parameters
A, B = (0.95, 0.30, 5), (0.90, 0.20, 0.5)
f = lambda s: (A[1] + (A[0] - A[1]) * np.exp(-A[2] * s)) - (B[1] + (B[0] - B[1]) * np.exp(-B[2] * s))
OUT["theorem4"] = certify(lin(*A), lin(*B), roots_float(f))

# Corollary 3, printed (rounded) parameters
def cor3(params):
    res = []
    for P, Q in itertools.combinations(params, 2):
        f = lambda s, P=P, Q=Q: (P[1] + (P[0] - P[1]) * np.exp(-P[2] * s)) - (Q[1] + (Q[0] - Q[1]) * np.exp(-Q[2] * s))
        res += certify(lin(*P), lin(*Q), roots_float(f))
    return res
OUT["corollary3_n3"] = cor3([(0.83207, 0.66306, 13.3229), (0.70771, 0.10441, 0.26911), (0.75557, 0.33186, 0.87996)])
OUT["corollary3_n4"] = cor3([(0.41009, 0.87280, 7.49209), (0.27367, 0.74988, 21.62895),
                             (0.65817, 0.96226, 0.09011), (0.64248, 0.93672, 0.73250)])

# Theorem 5 (linear vs logarithmic), printed full-precision parameters
gA, pA, a = "0.4768616672759329", "0.010468029221414033", "0.08834682664035878"
c, k, b = "-4.59", "4.492157733419383", "0.03421571812878666"
f = lambda s: (float(pA) + (float(gA) - float(pA)) * np.exp(-float(a) * s)) - expit(float(c) + float(k) * np.exp(-float(b) * s))
OUT["theorem5"] = certify(lin(gA, pA, a), logl(c, k, b), roots_float(f, b=1500.0))

# Theorem 7 (K = 3), printed four-decimal parameters (linear pooling, weights 1/3, static rival 0.5)
g = ["0.5352", "0.4173", "0.7938"]; p = "0.4938"; rates = ["0.1", "1", "10"]
S = lambda s: sum(lin(gi, p, r)(s) for gi, r in zip(g, rates)) / 3
C = lambda s: I("0.5")
f = lambda s: sum((0.4938 + (float(gi) - 0.4938) * np.exp(-float(r) * s)) for gi, r in zip(g, rates)) / 3 - 0.5
OUT["theorem7_printed"] = certify(S, C, roots_float(f, b=200.0))

# disjointness of the brackets within each example (all pairs of an example share one time axis)
for key, v in OUT.items():
    br = sorted((x["approx_root"] * (1 - x["bracket_rel_halfwidth"]), x["approx_root"] * (1 + x["bracket_rel_halfwidth"])) for x in v)
    assert all(br[i][1] < br[i + 1][0] for i in range(len(br) - 1)), key

for key, v in OUT.items():
    print(key, len(v), "certified:", sum(x["certified"] for x in v), [round(x["approx_root"], 4) for x in v])
json.dump(OUT, open("certify.json", "w"), indent=1)
