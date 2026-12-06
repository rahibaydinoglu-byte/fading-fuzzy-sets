"""Additional analyses for 'Fading fuzzy sets' (revision for IJAR).

1. Ablation and sensitivity for FADE-LIN (the best pooled method), mirroring
   the FADE-LOG analyses in experiment.py.
2. Robustness to the rating-to-evidence mapping: all five methods are refitted
   with two alternative mappings
     compressed: e = 0.5 + 0.25 * r / 10           (e in [0.275, 0.725])
     sign-only : e = 0.9 if r > 0 else 0.1         (magnitude ignored)
   and evaluated on the same temporal split.
Run:  python robustness.py   (writes robustness_results.json)
Requires experiment.py in the same folder and the SNAP CSV files in ./data/.
"""
import json, numpy as np
import experiment as E

MAPS = {
    "compressed": lambda r: 0.5 + 0.25 * r / 10.0,
    "sign_only": lambda r: np.where(r > 0, 0.9, 0.1),
}
METHODS = ["STATIC", "EWMA", "TWM", "FADE-LIN", "FADE-LOG"]


def metrics(p, y):
    return {"logloss": float(E.logloss(p, y).mean()), "brier": float(E.brier(p, y).mean()), "auc": float(E.auc(p, y))}


def analyse(name, path, split=0.6):
    D = E.load(path); y = D["y"].values
    cut = D["t"].quantile(split); train = (D["t"] <= cut).values; test = ~train
    out = {"dataset": name}
    # 1. FADE-LIN full fit, ablation, sensitivity
    th0, _ = E.fit("FADE-LIN", D, train); p, m = E.evaluate("FADE-LIN", th0, D, test)
    out["FADE-LIN_full"] = {"theta": [float(v) for v in th0], **metrics(p[m], y[m])}
    abl = {}
    for lab, fixed in (("no_aging_delta0", {1: 0.0}), ("selfdual_prior_0.5", {0: 0.5})):
        th, _ = E.fit("FADE-LIN", D, train, fixed=fixed); p, m = E.evaluate("FADE-LIN", th, D, test)
        abl[lab] = {"theta": [float(v) for v in th], **metrics(p[m], y[m])}
    out["ablation_FADE-LIN"] = abl
    sens = {"delta": {}, "eta": {}}
    for f in (0.25, 0.5, 1, 2, 4):
        th = [th0[0], th0[1] * f, th0[2]]; p, m = E.evaluate("FADE-LIN", th, D, test)
        sens["delta"][str(f)] = metrics(p[m], y[m])
        eta = float(np.clip(th0[2] * f, 1e-3, 0.999)); th = [th0[0], th0[1], eta]
        p, m = E.evaluate("FADE-LIN", th, D, test)
        sens["eta"][str(f)] = {"eta": eta, **metrics(p[m], y[m])}
    out["sensitivity_FADE-LIN"] = sens
    # 2. mapping robustness
    rob = {}
    for mname, fmap in MAPS.items():
        D2 = D.copy(); D2["e"] = fmap(D2["rating"].values.astype(float))
        rob[mname] = {}
        for meth in METHODS:
            th, _ = E.fit(meth, D2, train); p, m = E.evaluate(meth, th, D2, test)
            rob[mname][meth] = {"theta": [float(v) for v in th], **metrics(p[m], y[m])}
    out["mapping_robustness"] = rob
    return out


if __name__ == "__main__":
    R = [analyse("Bitcoin OTC", "data/soc-sign-bitcoinotc.csv"),
         analyse("Bitcoin Alpha", "data/soc-sign-bitcoinalpha.csv")]
    json.dump(R, open("robustness_results.json", "w"), indent=1)
    print(json.dumps(R, indent=1))
