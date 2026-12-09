"""Design D3: volume-outcome (returns-to-scale) test, Proposition 5.

Usage: python3 d3.py <R> <seed>
log(mu/E) = ell(E) + U, ell(E) = beta * log(E/median E)  (beta > 0: larger
hospitals have higher best-practice mortality ratio; beta < 0: volume-outcome).
Groups: tertiles of E (fixed cut points from the design distribution).
"""
import sys, json, time
import numpy as np
from scipy.stats import chi2
from simcore import simex_orderm

R, seed = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
n, med, m = 2000, 100, 3
cuts = np.exp(np.log(med) + 0.6 * np.array([-0.4307, 0.4307]))   # tertiles of the lognormal design
out = {}
t0 = time.time()
for beta in (0.0, -0.05, -0.10, 0.05):
    rej = {'naive': [], 'aug3': []}
    diffs = {'naive': [], 'aug3': []}
    for r in range(R):
        U = rng.uniform(0, 0.7, n)
        E = np.exp(rng.normal(np.log(med), 0.6, n))
        ell = beta * np.log(E / med)
        mu = E * np.exp(ell + U)
        O = rng.poisson(mu)
        y = np.log((O + 0.5) / E); s2 = 1 / (O + 0.5)
        g = np.digitize(E, cuts)
        est = {'naive': [], 'aug3': []}; var = {'naive': [], 'aug3': []}
        for k in range(3):
            idx = g == k
            res = simex_orderm(y[idx], s2[idx], (m,))[m]
            est['naive'].append(res['naive']); var['naive'].append(res['se_naive'] ** 2)
            est['aug3'].append(res['aug3']); var['aug3'].append(res['se_aug3'] ** 2)
        for k in est:
            th = np.array(est[k]); v = np.array(var[k]); w = 1 / v
            tb = np.sum(w * th) / np.sum(w)
            W = np.sum(w * (th - tb) ** 2)
            rej[k].append(W > chi2.ppf(0.95, 2))
            diffs[k].append(th[0] - th[2])          # small minus large group
    out[str(beta)] = {k: {'rej': float(np.mean(rej[k])), 'diff_small_minus_large': float(np.mean(diffs[k]))} for k in rej}
    print(beta, out[str(beta)], round(time.time() - t0), 's', flush=True)
    json.dump(out, open('d3.json', 'w'), indent=1)
