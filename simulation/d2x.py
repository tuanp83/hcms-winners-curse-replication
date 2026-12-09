"""Extended design D2: patient-level data, ML first step.

Usage: python3 d2x.py <design: a|b> <R> <seed> <outfile>
  a: n=2000 hospitals, median 50 reference deaths, simple case-mix
  b: n=500 hospitals, median 100, hard case-mix: three hospital types
     (general, cardiac, oncology) with type-specific case-mix and strong
     interactions in the true risk; logistic main-effects model is
     misspecified so delta_i is systematic by hospital type.
Variance estimators for SIMEX:
  pois   : 1/(O+0.5)
  bern   : sum pihat(1-pihat)/Ehat^2              (independent of O_i)
  berneb : sum pihat(1-s pihat)/(s Ehat^2), s = EB-shrunk SMR
  pbc    : 1/(O+1/2) - sum pihat^2/Ehat^2  (Poisson with Bernoulli correction)
"""
import sys, json, time
import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from simcore import simex_orderm, theta_true, eb_shrink

design, R, seed, outf = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rng = np.random.default_rng(seed)
K, MS = 5, (3, 5)
kappa = (np.exp(0.7) - 1) / 0.7
if design == 'a':
    n, med = 2000, 50
else:
    n, med = 500, 100


def gen_patients(U):
    Et = np.exp(rng.normal(np.log(med), 0.6, n))
    h = rng.normal(0, 0.5, n)
    if design == 'a':
        typ = np.zeros(n, int)
    else:
        typ = rng.choice(3, n, p=[0.7, 0.15, 0.15])
    # crude per-hospital mean risk to size hospitals
    pb = np.array([pi_of(*draw_z(400, h[i], typ[i])).mean() for i in range(n)]) * kappa
    mi = np.maximum((Et / pb).round().astype(int), 20)
    hosp = np.repeat(np.arange(n), mi)
    Z = draw_z_vec(hosp, h, typ)
    return hosp, Z, typ


def draw_z(k, hh, tt):
    return draw_z_vec(np.zeros(k, int), np.array([hh]), np.array([tt]))


def draw_z_vec(hosp, h, typ):
    N = len(hosp); t = typ[hosp]
    if design == 'a':
        z1 = rng.normal(h[hosp], 1); z2 = rng.binomial(1, 0.3, N); z3 = rng.normal(0, 1, N)
        return (z1, z2, z3)
    z1 = rng.normal(h[hosp] + 0.6 * (t == 1) + 0.3 * (t == 2), 1)       # age/severity
    z2 = rng.binomial(1, 0.3 + 0.35 * (t == 1))                          # cardiac dx
    z3 = rng.binomial(1, 0.08 + 0.55 * (t == 2))                         # cancer dx
    z4 = rng.normal(0, 1, N)                                             # lab value
    z5 = rng.binomial(1, 0.25 - 0.1 * (t == 2))                          # emergency admission
    z6 = rng.normal(0, 1, N)                                             # irrelevant
    return (z1, z2, z3, z4, z5, z6)


def pi_of(*Z):
    if design == 'a':
        z1, z2 = Z[0], Z[1]
        return 0.4 * expit(-1.8 + 0.7 * z1 + 0.5 * z2 + 0.15 * z1 ** 2)
    z1, z2, z3, z4, z5 = Z[:5]
    eta = (-2.2 + 0.6 * z1 + 0.5 * z2 + 0.7 * z3 + 0.4 * z4 + 0.5 * z5
           + 0.6 * z1 * z3 + 0.6 * (z4 > 1) * z2 + 0.2 * z1 ** 2 - 0.5 * z3 * z5)
    return 0.4 * expit(eta)


def gbm():
    return HistGradientBoostingClassifier(max_iter=60, learning_rate=0.15, max_leaf_nodes=15, early_stopping=False)


recs = []
t0 = time.time()
for r in range(R):
    U = rng.uniform(0, 0.7, n)
    hosp, Z, typ = gen_patients(U)
    pz = pi_of(*Z)
    p = pz * np.exp(U[hosp])
    D = rng.binomial(1, p)
    O = np.bincount(hosp, weights=D, minlength=n)
    mu = np.bincount(hosp, weights=p, minlength=n)
    pref = kappa * pz
    fold = rng.permutation(n) % K
    pf = fold[hosp]
    X = np.column_stack(Z)
    preds = {'oracle': pref}
    ph_g = np.zeros(len(hosp))
    if design == 'b':
        ph_l = np.zeros(len(hosp))
    for k in range(K):
        tr, te = pf != k, pf == k
        ph_g[te] = gbm().fit(X[tr], D[tr]).predict_proba(X[te])[:, 1]
        if design == 'b':
            ph_l[te] = LogisticRegression(max_iter=300).fit(X[tr], D[tr]).predict_proba(X[te])[:, 1]
    preds['gbm_cf'] = ph_g
    if design == 'b':
        preds['logit_cf'] = ph_l
    E_or = np.bincount(hosp, weights=pref, minlength=n)
    rec = {'npat': int(len(hosp))}
    for name, ph in preds.items():
        Eh = np.bincount(hosp, weights=ph, minlength=n)
        y = np.log((O + 0.5) / Eh)
        s2p = 1 / (O + 0.5)
        vb = np.bincount(hosp, weights=ph * (1 - ph), minlength=n)
        s2b = vb / Eh ** 2
        s = np.exp(eb_shrink(y, s2p))
        vbe = np.bincount(hosp, weights=ph * (1 - np.minimum(s[hosp] * ph, 0.99)), minlength=n)
        s2be = vbe / (s * Eh ** 2)
        s2pb = np.maximum(s2p - np.bincount(hosp, weights=ph ** 2, minlength=n) / Eh ** 2, 1e-6)   # 1/(O+1/2) - sum pihat^2/Ehat^2
        delta = Eh / E_or - 1
        ld = np.log(1 + delta)
        # weights of the order-3 L-statistic by rank of y (who is near the frontier)
        order = np.argsort(y); kk = np.arange(n)
        c3 = (1 - kk / n) ** 3 - (1 - (kk + 1) / n) ** 3
        w = np.empty(n); w[order] = c3
        info = {'maxd': float(np.abs(delta).max()), 'meand': float(ld.mean()), 'sdd': float(ld.std()),
                'wd': float(np.sum(w * ld)),
                'd_by_size': [float(ld[np.argsort(E_or)][j * n // 3:(j + 1) * n // 3].mean()) for j in range(3)]}
        if design == 'b':
            info['d_by_type'] = [float(ld[typ == t].mean()) for t in range(3)]
        for vname, s2 in (('pois', s2p), ('bern', s2b), ('berneb', s2be), ('pbc', s2pb)):
            res = simex_orderm(y, s2, MS)
            for m in MS:
                th = theta_true('unif', m) - np.log(kappa)
                rr = res[m]
                info[f'{vname}_m{m}'] = {k: rr[k] - th for k in ('naive', 'aug3', 'aug4')}
                info[f'{vname}_m{m}'].update({'cov3': bool(abs(rr['aug3'] - th) <= 1.96 * rr['se_aug3']),
                                              'cov4': bool(abs(rr['aug4'] - th) <= 1.96 * rr['se_aug4'])})
        rec[name] = info
    recs.append(rec)
    print(r + 1, round(time.time() - t0), 's', flush=True)
    json.dump(recs, open(outf, 'w'))
