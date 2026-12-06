"""Rank exchanges on real data with user-specific priors (Section 9, Table S7).

The fitted FADE-LIN-RP model of extra_analyses.py drives the pseudo-count n0 to infinity, so
all users share one prior and aging alone never re-ranks users. To show how often aging changes
rankings when priors do differ, FADE-LIN-RP is refitted with the pseudo-count fixed at
n0 = 10 and n0 = 2 (other parameters fitted), its test performance is reported, and rank
exchanges among users with at least five test ratings are counted (inside evidence-free
intervals, i.e. caused by aging, and at rating times). The per-interval bound of Theorem 4
(equal rates: at most one exchange) is checked on a fine grid for sampled pair-intervals.
Run:  python rank_exchanges_rp.py   -> rank_exchanges_rp.json   (needs ./data/*.csv)
"""
import json, numpy as np
import extra_analyses as X
import experiment as E

OUT = []
for name, path in (("Bitcoin OTC", "data/soc-sign-bitcoinotc.csv"), ("Bitcoin Alpha", "data/soc-sign-bitcoinalpha.csv")):
    D = E.load(path); y = D["y"].values
    cut = D["t"].quantile(0.6); train = (D["t"] <= cut).values; test = ~train
    res = {"dataset": name}
    for n0 in (10.0, 2.0):
        th, _ = E.fit("FADE-LIN-RP", D, train, fixed={1: n0})
        p, m = E.evaluate("FADE-LIN-RP", th, D, test)
        res["n0=%g" % n0] = {"theta": [float(v) for v in th], "test": X.metrics(p[m], y[m]),
                             "rank_exchanges": X.rank_exchanges(th, D, test)}
    OUT.append(res)
json.dump(OUT, open("rank_exchanges_rp.json", "w"), indent=1)
print(json.dumps(OUT, indent=1))
