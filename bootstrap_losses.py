"""Paired cluster-bootstrap intervals for test log-loss and Brier differences (Section 9, Table S5).

Uses the parameters fitted by experiment.py (exp_results.json), regenerates the calibrated
test-period predictions of every method with experiment.evaluate, and resamples users with
replacement (1 000 resamples, seed 20261023). For each resample the mean test log-loss and
Brier score of FADE-LIN minus those of each other method are recorded; the 2.5% and 97.5%
percentiles give 95% intervals. Negative values favour FADE-LIN.
Run:  python bootstrap_losses.py   -> bootstrap_losses.json
"""
import json, numpy as np
import experiment as E

R = json.load(open("exp_results.json"))
PATHS = {"Bitcoin OTC": "data/soc-sign-bitcoinotc.csv", "Bitcoin Alpha": "data/soc-sign-bitcoinalpha.csv"}
OUT = {}
for res in R:
    name = res["dataset"]; D = E.load(PATHS[name]); y = D["y"].values
    cut = D["t"].quantile(0.6); train = (D["t"] <= cut).values; test = ~train
    P = {}; M = None
    for meth, par in res["params"].items():
        p, m = E.evaluate(meth, par["theta"], D, test); P[meth] = p; M = m
    yt = y[M]; users = D["uid"].values[M]
    LL = {m: E.logloss(P[m][M], yt) for m in P}; BR = {m: E.brier(P[m][M], yt) for m in P}
    check = {m: [float(LL[m].mean()), float(BR[m].mean())] for m in P}
    uu, inv = np.unique(users, return_inverse=True)
    cnt = np.bincount(inv)
    sums_ll = {m: np.bincount(inv, LL[m]) for m in P}; sums_br = {m: np.bincount(inv, BR[m]) for m in P}
    rng = np.random.default_rng(20261023)
    boots = {m: {"logloss": [], "brier": []} for m in P if m != "FADE-LIN"}
    for _ in range(1000):
        w = np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))
        n = np.sum(w * cnt)
        lin_ll = np.sum(w * sums_ll["FADE-LIN"]) / n; lin_br = np.sum(w * sums_br["FADE-LIN"]) / n
        for m in boots:
            boots[m]["logloss"].append(lin_ll - np.sum(w * sums_ll[m]) / n)
            boots[m]["brier"].append(lin_br - np.sum(w * sums_br[m]) / n)
    OUT[name] = {"test_means_check": check,
                 "diff_FADE-LIN_minus_CI95": {m: {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                                                    for k, v in d.items()} for m, d in boots.items()},
                 "diff_FADE-LIN_minus_point": {m: {"logloss": float(LL["FADE-LIN"].mean() - LL[m].mean()),
                                                     "brier": float(BR["FADE-LIN"].mean() - BR[m].mean())} for m in boots}}
json.dump(OUT, open("bootstrap_losses.json", "w"), indent=1)
print(json.dumps(OUT, indent=1))
