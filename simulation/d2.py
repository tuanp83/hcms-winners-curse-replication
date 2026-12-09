"""Design D2: patient-level data, machine-learning first step.

Usage: python3 d2.py <R> <seed>
Risk of death for patient j in hospital i: p = pi(z) * exp(U_i), with
pi(z) = 0.4 * expit(-1.8 + 0.7 z1 + 0.5 z2 + 0.15 z1^2), so p <= 0.8.
The pooled reference risk is kappa * pi(z), kappa = E exp(U), so the latent
log ratio is U - log(kappa) and the target is theta_m(U) - log(kappa).
"""
import sys, json, time
import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from simcore import simex_orderm, theta_true

R, seed = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
n, med, MS, K = 200, 100, (3, 5), 5
kappa = (np.exp(0.7) - 1) / 0.7


def pi_fun(z1, z2):
    return 0.4 * expit(-1.8 + 0.7 * z1 + 0.5 * z2 + 0.15 * z1 ** 2)


def gbm():
    return HistGradientBoostingClassifier(max_iter=60, learning_rate=0.15, max_leaf_nodes=15, early_stopping=False)


recs = []
t0 = time.time()
for r in range(R):
    U = rng.uniform(0, 0.7, n)
    h = rng.normal(0, 0.5, n)
    Et = np.exp(rng.normal(np.log(med), 0.6, n))
    # patients per hospital chosen so that expected reference deaths ~ Et
    pbar = np.array([pi_fun(rng.normal(hh, 1, 400), rng.binomial(1, 0.3, 400)).mean() for hh in h]) * kappa
    mi = np.maximum((Et / pbar).round().astype(int), 20)
    hosp = np.repeat(np.arange(n), mi)
    z1 = rng.normal(h[hosp], 1)
    z2 = rng.binomial(1, 0.3, len(hosp))
    z3 = rng.normal(0, 1, len(hosp))
    proxy = (U / 0.2 + rng.normal(0, 1, n))[hosp]          # hospital-level feature correlated with quality
    p = pi_fun(z1, z2) * np.exp(U[hosp])
    D = rng.binomial(1, p)
    O = np.bincount(hosp, weights=D, minlength=n)
    mu = np.bincount(hosp, weights=p, minlength=n)
    E_or = np.bincount(hosp, weights=kappa * pi_fun(z1, z2), minlength=n)
    fold = rng.permutation(n) % K
    pf = fold[hosp]
    Xl = np.column_stack([z1, z2, z1 ** 2, z1 * z2, z3])
    Xg = np.column_stack([z1, z2, z3])
    ph_log = np.zeros(len(hosp)); ph_gbm = np.zeros(len(hosp))
    for k in range(K):
        tr, te = pf != k, pf == k
        lr = LogisticRegression(max_iter=300).fit(Xl[tr], D[tr]); ph_log[te] = lr.predict_proba(Xl[te])[:, 1]
        g = gbm().fit(Xg[tr], D[tr]); ph_gbm[te] = g.predict_proba(Xg[te])[:, 1]
    Xp = np.column_stack([z1, z2, z3, proxy])
    ph_prox = gbm().fit(Xp, D).predict_proba(Xp)[:, 1]      # in-sample, with quality proxy (violates A5)
    Es = {'oracle': E_or,
          'logit_cf': np.bincount(hosp, weights=ph_log, minlength=n),
          'gbm_cf': np.bincount(hosp, weights=ph_gbm, minlength=n),
          'gbm_proxy_insample': np.bincount(hosp, weights=ph_prox, minlength=n)}
    rec = {}
    for name, Eh in Es.items():
        y = np.log((O + 0.5) / Eh); s2 = 1 / (O + 0.5)
        res = simex_orderm(y, s2, MS)
        delta = Eh / E_or - 1
        rec[name] = {'maxdelta': float(np.abs(delta).max()), 'meandelta': float(delta.mean()),
                     'slope': float(np.polyfit(np.log(mu / E_or), np.log((O + 0.5) / Eh), 1)[0])}
        for m in MS:
            th = theta_true('unif', m) - np.log(kappa)
            rr = res[m]
            rec[name][m] = {k: rr[k] - th for k in ('naive', 'quad', 'aug3')}
            rec[name][m]['cov_aug3'] = bool(abs(rr['aug3'] - th) <= 1.96 * rr['se_aug3'])
    rec['npat'] = int(len(hosp))
    recs.append(rec)
    if (r + 1) % 10 == 0:
        print(r + 1, round(time.time() - t0), 's', flush=True)
        json.dump(recs, open('d2_raw.json', 'w'))
json.dump(recs, open('d2_raw.json', 'w'))
