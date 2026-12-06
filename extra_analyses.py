"""Additional analyses requested in review (Section 9 and Supplementary material, Tables S6-S7).

1. Two stronger baselines that use elapsed time without the fading axioms:
   EWMA-T : event-count EWMA grade u plus the elapsed time since the user's last rating,
            q = sigma(z0 + z1 logit u + z2 log(1+dt) + z3 logit(u) log(1+dt)); lambda fitted by
            Nelder-Mead, the four coefficients by logistic regression (profiled).
   LR-REC : logistic regression on recency features of the user's history: logit of the shrunk
            mean evidence grade, log(1+count), logit of the last evidence grade, log(1+dt since last
            rating), log(1+time since first rating).
2. FADE-LIN-RP: linear fading with a user-specific running prior (the shrunk mean of the user's
   past evidence grades, as in STATIC). Between ratings each grade relaxes toward its own prior,
   so aging alone can change the order of two users. Parameters (a, n0, delta, eta).
3. Rank exchanges on real data under FADE-LIN-RP: users rated at least five times in the test period; for
   every pair and every interval between consecutive rating times (of any selected user), the
   difference of the two grades is c + K exp(-delta t) (equal rates, Theorem 4), so it has at
   most one zero, and a zero occurs if and only if the sign differs at the two interval ends.
   Exchanges inside intervals (caused by aging) and at rating times (jumps) are counted, and the
   per-interval bound of Theorem 4 is checked on a 400-point grid for the first 2000 pair-intervals
   (in time order) with an aging-induced exchange, up to five pairs drawn at random per interval.
Run:  python extra_analyses.py   -> extra_analyses.json   (needs ./data/*.csv)
"""
import json, numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
import experiment as E

EPS = 1e-6
SEED = 20261023


def logreg(X, y, iters=50, ridge=1e-6):
    """Newton-Raphson logistic regression with intercept; returns coefficient vector."""
    Xb = np.column_stack([np.ones(len(X)), X]); w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        q = expit(Xb @ w); g = Xb.T @ (q - y) + ridge * w
        H = (Xb * (q * (1 - q))[:, None]).T @ Xb + ridge * np.eye(len(w))
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-10: break
    return w


def predict(X, w):
    return np.clip(expit(np.column_stack([np.ones(len(X)), X]) @ w), EPS, 1 - EPS)


def history_features(uid, t, e, nusers, lam=None):
    """Per-event features computed from the user's earlier ratings only."""
    n = len(uid); S = np.zeros(nusers); C = np.zeros(nusers); last_e = np.full(nusers, 0.5)
    last_t = np.zeros(nusers); first_t = np.full(nusers, np.nan); U = np.full(nusers, 0.5)
    F = np.zeros((n, 6)); hist = np.zeros(n, bool)
    for k in range(n):
        j = uid[k]; hist[k] = C[j] > 0
        dt = t[k] - last_t[j] if C[j] > 0 else 0.0
        since_first = t[k] - first_t[j] if C[j] > 0 else 0.0
        F[k] = [(S[j] + 0.5) / (C[j] + 1), C[j], last_e[j], dt, since_first, U[j]]
        if lam is not None: U[j] = lam * U[j] + (1 - lam) * e[k]
        S[j] += e[k]; C[j] += 1; last_e[j] = e[k]; last_t[j] = t[k]
        if np.isnan(first_t[j]): first_t[j] = t[k]
    return F, hist


def ewma_t_design(F):
    lu = logit(np.clip(F[:, 5], EPS, 1 - EPS)); ld = np.log1p(F[:, 3])
    return np.column_stack([lu, ld, lu * ld])


def lr_rec_design(F):
    return np.column_stack([logit(np.clip(F[:, 0], EPS, 1 - EPS)), np.log1p(F[:, 1]),
                            logit(np.clip(F[:, 2], EPS, 1 - EPS)), np.log1p(F[:, 3]), np.log1p(F[:, 4])])


def run_rp(th, uid, t, e, nusers):
    """FADE-LIN-RP: linear fading toward a user-specific running prior."""
    a, n0, d, eta = th
    n = len(uid); p = np.empty(n); hist = np.zeros(n, bool)
    S = np.zeros(nusers); C = np.zeros(nusers); Z = np.full(nusers, a); L = np.zeros(nusers)
    for k in range(n):
        j = uid[k]; P = (S[j] + n0 * a) / (C[j] + n0)
        Z[j] = P + (Z[j] - P) * np.exp(-d * (t[k] - L[j])); L[j] = t[k]
        p[k] = Z[j]; hist[k] = C[j] > 0
        Z[j] = (1 - eta) * Z[j] + eta * e[k]; S[j] += e[k]; C[j] += 1
    return np.clip(p, EPS, 1 - EPS), hist


_run_orig = E.run
def _run(method, th, uid, t, e, nusers):
    return run_rp(th, uid, t, e, nusers) if method == "FADE-LIN-RP" else _run_orig(method, th, uid, t, e, nusers)
E.run = _run
E.TRANS["FADE-LIN-RP"] = (lambda x: (expit(x[0]), np.exp(x[1]), np.exp(x[2]), expit(x[3])), [2.0, 0.0, -5.0, -1.0])


def metrics(p, y):
    return {"logloss": float(E.logloss(p, y).mean()), "brier": float(E.brier(p, y).mean()), "auc": float(E.auc(p, y))}


def cluster_boot(users, losses_a, losses_b, B=1000, seed=SEED):
    uu, inv = np.unique(users, return_inverse=True); cnt = np.bincount(inv)
    sa = np.bincount(inv, losses_a); sb = np.bincount(inv, losses_b); rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu)); n = np.sum(w * cnt)
        out.append((np.sum(w * sa) - np.sum(w * sb)) / n)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def rank_exchanges(th, D, test, min_test=5, check_sample=2000, seed=SEED):
    a, n0, d, eta = th
    uid, t, e = D["uid"].values, D["t"].values, D["e"].values; nu = uid.max() + 1
    tc = np.bincount(uid[test], minlength=nu); sel = np.where(tc >= min_test)[0]; idx = -np.ones(nu, int); idx[sel] = np.arange(len(sel))
    S = np.zeros(nu); C = np.zeros(nu); Z = np.full(nu, a); L = np.zeros(nu)
    t0 = t[test].min()
    # process training period fully (state carried across the split)
    k = 0; n = len(uid)
    while k < n and not test[k]:
        j = uid[k]; P = (S[j] + n0 * a) / (C[j] + n0); Z[j] = P + (Z[j] - P) * np.exp(-d * (t[k] - L[j])); L[j] = t[k]
        Z[j] = (1 - eta) * Z[j] + eta * e[k]; S[j] += e[k]; C[j] += 1; k += 1
    def grades(tt):
        P = (S[sel] + n0 * a) / (C[sel] + n0)
        return P + (Z[sel] - P) * np.exp(-d * (tt - L[sel])), P
    active = C[sel] > 0
    iu = np.triu_indices(len(sel), 1)
    ev_pair = np.zeros(len(iu[0]), int)   # number of distinct rating times of either user of the pair
    aging_ex = 0; jump_ex = 0; aging_per_pair = np.zeros(len(iu[0]), int); jump_per_pair = np.zeros(len(iu[0]), int)
    intervals = 0; cur = t0; rng = np.random.default_rng(seed); sample = []
    times = np.unique(t[k:][idx[uid[k:]] >= 0])   # rating times of the selected users
    ptr = k
    for tau in times:
        # interval (cur, tau): aging only
        g0, P0 = grades(cur); g1, _ = grades(tau)
        both = active[iu[0]] & active[iu[1]]
        s0 = np.sign(g0[iu[0]] - g0[iu[1]]); s1 = np.sign(g1[iu[0]] - g1[iu[1]])
        ex = both & (s0 * s1 < 0)
        aging_ex += int(ex.sum()); aging_per_pair += ex; intervals += 1
        if len(sample) < check_sample and ex.any():
            q = rng.choice(np.where(ex)[0], size=min(5, int(ex.sum())), replace=False)
            for qq in q: sample.append((cur, tau, iu[0][qq], iu[1][qq], g0.copy(), P0.copy(), L[sel].copy()))
        # events at tau: jumps
        gb = g1.copy()
        while ptr < n and t[ptr] <= tau:
            j = uid[ptr]; P = (S[j] + n0 * a) / (C[j] + n0); Z[j] = P + (Z[j] - P) * np.exp(-d * (t[ptr] - L[j])); L[j] = t[ptr]
            Z[j] = (1 - eta) * Z[j] + eta * e[ptr]; S[j] += e[ptr]; C[j] += 1; ptr += 1
        active = C[sel] > 0
        rated = np.zeros(len(sel), bool); rated[idx[uid[(t == tau)]][idx[uid[(t == tau)]] >= 0]] = True
        ev_pair += rated[iu[0]] | rated[iu[1]]
        ga, _ = grades(tau)
        both = active[iu[0]] & active[iu[1]]
        sb = np.sign(gb[iu[0]] - gb[iu[1]]); sa = np.sign(ga[iu[0]] - ga[iu[1]])
        jx = both & (sb * sa < 0); jump_ex += int(jx.sum()); jump_per_pair += jx
        cur = tau
    # fine-grid check of the per-interval bound (at most one zero, Theorem 4 with equal rates)
    worst = 0
    for (lo, hi, A, B, g0, P0, Ls) in sample[:check_sample]:
        ss = np.linspace(lo, hi, 400)
        gA = P0[A] + (g0[A] - P0[A]) * np.exp(-d * (ss - lo)); gB = P0[B] + (g0[B] - P0[B]) * np.exp(-d * (ss - lo))
        diff = np.sign(gA - gB); worst = max(worst, int(np.sum(diff[:-1] * diff[1:] < 0)))
    return {"bound_check_aging_le_N_plus_1": bool(np.all(aging_per_pair <= ev_pair + 1)),
            "bound_check_total_le_3N_plus_2": bool(np.all(aging_per_pair + jump_per_pair <= 3 * ev_pair + 2)),
            "users": int(len(sel)), "pairs": int(len(iu[0])), "intervals": intervals,
            "aging_exchanges": aging_ex, "jump_exchanges": jump_ex,
            "pairs_with_aging_exchange": int((aging_per_pair > 0).sum()),
            "max_aging_exchanges_per_pair": int(aging_per_pair.max()),
            "fine_grid_max_zeros_per_interval": worst, "fine_grid_checked": min(len(sample), check_sample)}


def analyse(name, path, split=0.6):
    D = E.load(path); uid, t, e, y = D["uid"].values, D["t"].values, D["e"].values, D["y"].values; nu = uid.max() + 1
    cut = D["t"].quantile(split); train = (D["t"] <= cut).values; test = ~train
    res = {"dataset": name}
    preds = {}
    # FADE-LIN (reference, refitted with the same protocol)
    th, _ = E.fit("FADE-LIN", D, train); p, m = E.evaluate("FADE-LIN", th, D, test); preds["FADE-LIN"] = p; M = m
    # EWMA-T: profile lambda
    def obj(x):
        lam = expit(x[0]); F, h = history_features(uid, t, e, nu, lam); X = ewma_t_design(F); mm = train & h
        w = logreg(X[mm], y[mm]); return E.logloss(predict(X[mm], w), y[mm]).mean()
    best = min((minimize(obj, [s], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7}) for s in (1.0, 2.5, -0.5)), key=lambda r: r.fun)
    lam = float(expit(best.x[0])); F, h = history_features(uid, t, e, nu, lam); X = ewma_t_design(F)
    w = logreg(X[train & h], y[train & h]); preds["EWMA-T"] = predict(X, w); res["EWMA-T_params"] = {"lambda": lam, "coef": w.tolist()}
    # LR-REC
    F, h = history_features(uid, t, e, nu, None); X = lr_rec_design(F); w = logreg(X[train & h], y[train & h])
    preds["LR-REC"] = predict(X, w); res["LR-REC_coef"] = w.tolist()
    # FADE-LIN-RP
    thr, _ = E.fit("FADE-LIN-RP", D, train); p, m2 = E.evaluate("FADE-LIN-RP", thr, D, test); preds["FADE-LIN-RP"] = p
    res["FADE-LIN-RP_params"] = [float(v) for v in thr]
    assert np.array_equal(m2, M)
    yt = y[M]; users = uid[M]
    res["test"] = {k: metrics(v[M], yt) for k, v in preds.items()}
    res["diff_FADE-LIN_minus_CI95"] = {}
    for k in preds:
        if k == "FADE-LIN": continue
        res["diff_FADE-LIN_minus_CI95"][k] = {
            "logloss_point": float(E.logloss(preds["FADE-LIN"][M], yt).mean() - E.logloss(preds[k][M], yt).mean()),
            "logloss": cluster_boot(users, E.logloss(preds["FADE-LIN"][M], yt), E.logloss(preds[k][M], yt)),
            "brier_point": float(E.brier(preds["FADE-LIN"][M], yt).mean() - E.brier(preds[k][M], yt).mean()),
            "brier": cluster_boot(users, E.brier(preds["FADE-LIN"][M], yt), E.brier(preds[k][M], yt))}
    res["FADE-LIN_refit_check"] = res["test"]["FADE-LIN"]
    res["rank_exchanges_FADE-LIN-RP"] = rank_exchanges(thr, D, test)
    return res


if __name__ == "__main__":
    OUT = [analyse("Bitcoin OTC", "data/soc-sign-bitcoinotc.csv"), analyse("Bitcoin Alpha", "data/soc-sign-bitcoinalpha.csv")]
    json.dump(OUT, open("extra_analyses.json", "w"), indent=1)
    print(json.dumps(OUT, indent=1))
