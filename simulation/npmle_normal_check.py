"""Supplement check: NPMLE with a normal likelihood for the log-SMR (known
s_i^2 = 1/(O_i+0.5)) versus the Poisson-likelihood NPMLE used in D4.
D1 design, U uniform, n = 2000, 30 replications per cell."""
import json, numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
from simcore import draw_U, theta_true
import importlib.util
spec = importlib.util.spec_from_file_location('d4', 'd4.py')
src = open('d4.py').read().split('part, R, seed')[0]
ns = {}
exec(src, ns)
npmle_pois, thm = ns['npmle'], ns['theta_m_discrete']

def npmle_norm(y, s2, K=200):
    t = np.linspace(y.min(), y.max(), K); s = np.sqrt(s2)
    L = norm.pdf((y[:, None] - t[None, :]) / s[:, None]) / s[:, None]
    L /= L.max(axis=1, keepdims=True); n = len(y)
    fg = lambda w: (-np.log(L @ w).sum() / n + w.sum(), -(L.T @ (1 / (L @ w))) / n + 1)
    r = minimize(fg, np.full(K, 1 / K), jac=True, method='L-BFGS-B', bounds=[(0, None)] * K,
                 options={'maxiter': 20000, 'maxfun': 40000, 'ftol': 1e-15, 'gtol': 1e-12})
    w = np.clip(r.x, 0, None); return t, w / w.sum()

rng = np.random.default_rng(77); out = {}
for med in (25, 100):
    res = {m: {'norm': [], 'pois': []} for m in (3, 5, 10)}
    for r in range(30):
        U = draw_U('unif', 2000, rng); E = np.exp(rng.normal(np.log(med), .6, 2000)); O = rng.poisson(E * np.exp(U))
        y = np.log((O + .5) / E); s2 = 1 / (O + .5)
        tn, wn = npmle_norm(y, s2); tp, wp = npmle_pois(O, E)
        for m in (3, 5, 10):
            res[m]['norm'].append(thm(tn, wn, m) - theta_true('unif', m)); res[m]['pois'].append(thm(tp, wp, m) - theta_true('unif', m))
    out[str(med)] = {str(m): {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in d.items()} for m, d in res.items()}
    print(med, out[str(med)], flush=True)
json.dump(out, open('npmle_normal_check.json', 'w'), indent=1)
