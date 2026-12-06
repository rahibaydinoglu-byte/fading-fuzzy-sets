"""Verification of the worked examples quoted in the manuscript.

  Proposition 1(b): failure of (A2) for the log-odds law.
  Proposition 1(f): failure of (A2_logit) for linear relaxation toward 1/2.
  Theorem 7 (K = 3): construction of the attaining example (writes agg_example.json).
  Corollary 3 (n = 3, n = 4): exact count of ranking changes for the examples
      stored in theory_checks.json (n = 3) and n4.json (n = 4).
Run:  python examples.py   (numpy, scipy)
"""
import json, itertools, numpy as np
from scipy.special import expit, logit
from scipy.linalg import null_space
from scipy.optimize import brentq

OUT = {}

# Proposition 1(b): L_s(u) = sigma(exp(-delta s) logit u), delta = s = 1
L1 = lambda u: expit(np.exp(-1.0) * logit(u))
OUT["prop1b"] = float(L1(0.3) - 0.5 * (L1(0.1) + L1(0.5)))

# Proposition 1(f): T_s(u) = 1/2 + (u - 1/2) exp(-delta s), delta = s = 1, logit midpoint of 0.1 and 0.7
T1 = lambda u: 0.5 + (u - 0.5) * np.exp(-1.0)
M = lambda u, v: expit(0.5 * (logit(u) + logit(v)))
OUT["prop1f"] = float(T1(M(0.1, 0.7)) - M(T1(0.1), T1(0.7)))
# slope of T_s in logit coordinates is at most exp(-delta s) <= 1 (non-amplification)
u = np.linspace(1e-6, 1 - 1e-6, 200001)
slope = np.exp(-1.0) * u * (1 - u) / (T1(u) * (1 - T1(u)))
OUT["prop1f_max_logit_slope"] = float(slope.max())

# Theorem 7 attainment, K = 3, linear pooling (h = id)
rates = np.array([0.1, 1.0, 10.0]); roots = np.array([0.2, 1.5, 8.0])
Amat = np.column_stack([np.ones(3)] + [np.exp(-r * roots) for r in rates])   # unknowns (C, A_1, A_2, A_3)
v = null_space(Amat)[:, 0]
C, A = v[0], v[1:]
K = len(rates); z0 = 0.5
eps = 0.3 / np.max(np.abs(K * A))          # scale so that the largest |kappa_k| equals 0.3
if (K * A * eps)[np.argmax(np.abs(A))] < 0: eps = -eps
prior = z0 + eps * C; kappa = eps * K * A
g = prior + kappa
D = lambda s: np.mean(prior + kappa * np.exp(-rates * s)) - z0
grid = np.concatenate([np.geomspace(1e-6, 1, 20000), np.geomspace(1, 200, 20000)[1:]])
vals = np.array([D(s) for s in grid])
found = [brentq(D, grid[i], grid[i + 1]) for i in range(len(grid) - 1) if vals[i] * vals[i + 1] < 0]
OUT["thm7"] = {"rates": rates.tolist(), "g": g.tolist(), "pi": [float(prior)] * 3, "weights": [1 / 3] * 3,
               "alt2_constant": z0, "roots": [round(float(r), 10) for r in found]}
json.dump({"rates": rates.tolist(), "g": g.tolist(), "pi": [float(prior)] * 3, "weights": [1 / 3] * 3,
           "alt2_constant": z0, "roots": [round(float(r), 10) for r in found]}, open("agg_example.json", "w"))


# Corollary 3: exact pairwise zero count for linear relaxations
def zeros_lin(A, B):
    (gA, pA, a), (gB, pB, b) = A, B
    f = lambda s: (pA - pB) + (gA - pA) * np.exp(-a * s) - (gB - pB) * np.exp(-b * s)
    # f' has at most one zero; split there and bracket
    kA, kB = gA - pA, gB - pB
    pts = [0.0]
    if a != b and (b * kB) / (a * kA) > 0:
        ss = np.log((b * kB) / (a * kA)) / (b - a)
        if ss > 0: pts.append(ss)
    pts.append(1e6)
    out = []
    for lo, hi in zip(pts[:-1], pts[1:]):
        flo, fhi = f(lo + 1e-12), f(hi)
        if flo * fhi < 0: out.append(brentq(f, lo + 1e-12, hi))
    return out


def ranking_changes(params):
    times = []
    for A, B in itertools.combinations(params, 2):
        times += zeros_lin(A, B)
    return len(times), len(set(np.round(times, 9)))


n3 = json.load(open("theory_checks.json"))["n3_search"]["example"]
n4 = json.load(open("n4.json"))["example"]
OUT["cor3_n3"] = ranking_changes(n3)
OUT["cor3_n4"] = ranking_changes(n4)
json.dump(OUT, open("examples.json", "w"), indent=1)
print(json.dumps(OUT, indent=1))
