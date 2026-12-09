"""Kiem tra chan doan bo sung cho quy tac chon m (phan tich bo sung 09/12/2026):
co = |SIMEX ba ham - SIMEX bon ham| > SE(ba ham). Quy tac thich nghi: dung ba ham neu khong co co, bon ham neu co co.
Usage: python3 d9_diag.py <R> <seed>
"""
import sys, json
import numpy as np
from scipy.stats import gamma
from simcore import simex_orderm, draw_U, theta_true

R, seed = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
n = 2000
tt = np.linspace(0, 12, 120001); dtt = tt[1] - tt[0]
SC = {'mix': 0.15, 'gam': 0.2, 'mixW': 0.6}


def S_of(d, t):
    if d.startswith('mix'):
        return 0.1 * np.clip(1 - t / 0.7, 0, 1) + 0.9 * gamma.sf(t, 2, scale=SC[d])
    return gamma.sf(t, 2, scale=SC[d])


def draw(d, k):
    if d in ('unif', 'exp'):
        return draw_U(d, k, rng)
    if d.startswith('mix'):
        u = rng.random(k) < 0.1
        return np.where(u, rng.uniform(0, 0.7, k), rng.gamma(2, SC[d], k))
    return rng.gamma(2, SC[d], k)


def theta(d, m):
    if d in ('unif', 'exp'):
        return theta_true(d, m)
    s = S_of(d, tt) ** m
    return float((s.sum() - 0.5 * (s[0] + s[-1])) * dtt)


def f0hat(y, E):
    big = E >= np.quantile(E, 2 / 3)
    q01, q10 = np.quantile(y[big], [0.01, 0.10])
    return 0.09 / (q10 - q01)


CELLS = [('unif', 25, 3), ('unif', 25, 10), ('unif', 100, 3), ('unif', 100, 10), ('exp', 25, 3), ('exp', 100, 3), ('exp', 100, 10),
         ('mix', 25, 10), ('mix', 100, 10), ('gam', 25, 10), ('mixW', 25, 10)]
out = {}
for d, med, m in CELLS:
    th = theta(d, m); rec = []
    for r in range(R):
        U = draw(d, n); E = np.exp(rng.normal(np.log(med), 0.6, n))
        O = rng.poisson(E * np.exp(U)); y = np.log((O + .5) / E); s2 = 1 / (O + .5)
        sx = simex_orderm(y, s2, (m,))[m]
        flag = abs(sx['aug3'] - sx['aug4']) > sx['se_aug3']
        c3 = abs(sx['aug3'] - th) <= 1.96 * sx['se_aug3']; c4 = abs(sx['aug4'] - th) <= 1.96 * sx['se_aug4']
        rule = (m - 1) * f0hat(y, E) * float(np.median(np.sqrt(s2)))
        rec.append((flag, c3, c4, c4 if flag else c3, rule))
    a = np.array(rec, dtype=float)
    out[f'{d}_{med}_m{m}'] = {'cov_aug3': a[:, 1].mean(), 'cov_aug4': a[:, 2].mean(), 'flag_rate': a[:, 0].mean(),
                               'cov_adaptive': a[:, 3].mean(), 'cov_aug3_unflagged': float(a[a[:, 0] == 0, 1].mean()) if (a[:, 0] == 0).any() else None,
                               'rule_fhat_mean': a[:, 4].mean()}
    print(d, med, m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[f'{d}_{med}_m{m}'].items()}, flush=True)
json.dump(out, open('d9_diag.json', 'w'), indent=1)
