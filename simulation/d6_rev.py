"""Thiet ke bo sung (phan tich bo sung 09/12/2026).
D6: mat do tai bien nho (f0 = 0,143, giong du lieu Brazil) va mat do khong co buoc nhay (f0 = 0).
D7: ghi thieu tu vong o mot ty le nho benh vien.
D8: so benh vien gan co khi co qua phan tan (phi = 0,015, hai nam).
Usage: python3 d6_rev.py <R> <seed>
"""
import sys, json, time
import numpy as np
from scipy.stats import gamma, poisson
from simcore import simex_orderm, orderm_emp, theta_true, draw_U

R, seed = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
n = 2000
tt = np.linspace(0, 12, 120001); dtt = tt[1] - tt[0]


SC = {'mix': 0.15, 'gam': 0.2, 'mixW': 0.6, 'gamW': 0.6}   # W: phan bo rong nhu du lieu Brazil


def S_of(dist, t):
    if dist.startswith('mix'):   # 0,1 Deu[0;0,7] + 0,9 Gamma(2; scale)
        return 0.1 * np.clip(1 - t / 0.7, 0, 1) + 0.9 * gamma.sf(t, 2, scale=SC[dist])
    return gamma.sf(t, 2, scale=SC[dist])


def draw(dist, k):
    if dist.startswith('mix'):
        u = rng.random(k) < 0.1
        return np.where(u, rng.uniform(0, 0.7, k), rng.gamma(2, SC[dist], k))
    return rng.gamma(2, SC[dist], k)


def theta(dist, m):
    s = S_of(dist, tt) ** m
    return float((s.sum() - 0.5 * (s[0] + s[-1])) * dtt)


def f0hat(y, E):
    big = E >= np.quantile(E, 2 / 3)
    q01, q10 = np.quantile(y[big], [0.01, 0.10])
    return 0.09 / (q10 - q01)


out = {'R': R}
t0 = time.time()
# ---------------- D6 ----------------
MS = (3, 10)
for dist, f0 in (('mix', 0.1 / 0.7), ('gam', 0.0), ('mixW', 0.1 / 0.7), ('gamW', 0.0)):
    for med in (25, 100):
        recs = []
        th = {m: theta(dist, m) for m in MS}
        for r in range(R):
            U = draw(dist, n); E = np.exp(rng.normal(np.log(med), 0.6, n))
            O = rng.poisson(E * np.exp(U)); y = np.log((O + .5) / E); s2 = 1 / (O + .5)
            sx = simex_orderm(y, s2, MS)
            rec = {'f0hat': f0hat(y, E), 'smed': float(np.median(np.sqrt(s2))), 'full': y.min() - 0.0}
            for m in MS:
                for k in ('naive', 'aug3', 'aug4'):
                    rec[f'{k}{m}'] = sx[m][k] - th[m]
                    if k != 'naive' or True:
                        rec[f'cov_{k}{m}'] = abs(sx[m][k] - th[m]) <= 1.96 * sx[m]['se_' + k]
                    rec[f'se_{k}{m}'] = sx[m]['se_' + k]
            recs.append(rec)
        s = {'f0': f0, 'theta': th, 'f0hat_mean': float(np.mean([x['f0hat'] for x in recs])),
             'f0hat_sd': float(np.std([x['f0hat'] for x in recs], ddof=1)), 'smed': float(np.mean([x['smed'] for x in recs])),
             'full_bias': float(np.mean([x['full'] for x in recs]))}
        for m in MS:
            for k in ('naive', 'aug3', 'aug4'):
                a = np.array([x[f'{k}{m}'] for x in recs])
                s[f'{k}{m}'] = {'bias': float(a.mean()), 'sd': float(a.std(ddof=1)), 'bias_over_sd': float(a.mean() / a.std(ddof=1)),
                                'cov': float(np.mean([x[f'cov_{k}{m}'] for x in recs]))}
        out[f'D6_{dist}_{med}'] = s
        print('D6', dist, med, round(time.time() - t0), json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()}) for k, v in s.items()}), flush=True)

# D1 uniform/exp: f0hat check
for dist in ('unif', 'exp'):
    for med in (25, 100):
        fs = []
        for r in range(min(R, 100)):
            U = draw_U(dist, n, rng); E = np.exp(rng.normal(np.log(med), 0.6, n))
            O = rng.poisson(E * np.exp(U)); y = np.log((O + .5) / E); fs.append(f0hat(y, E))
        out[f'f0hat_{dist}_{med}'] = {'mean': float(np.mean(fs)), 'sd': float(np.std(fs, ddof=1))}
print('f0hat', {k: v for k, v in out.items() if k.startswith('f0hat')}, flush=True)

# ---------------- D7: ghi thieu tu vong ----------------
med, MS7 = 100, (3, 10)
for pi in (0.005, 0.02):
    recs = []
    for r in range(R):
        U = draw_U('unif', n, rng); E = np.exp(rng.normal(np.log(med), 0.6, n))
        O = rng.poisson(E * np.exp(U))
        bad = rng.random(n) < pi
        O = np.where(bad, rng.binomial(O, 0.3), O)
        y = np.log((O + .5) / E); s2 = 1 / (O + .5)
        sx = simex_orderm(y, s2, MS7)
        # sang loc Poisson: chuan tham chieu = order-10 khong hieu chinh
        ref = np.exp(sx[10]['naive'])
        keep = poisson.cdf(O, ref * E) >= 0.001
        sk = simex_orderm(y[keep], s2[keep], MS7)
        rec = {'full': float(y.min()), 'frontier_bad': bool(bad[np.argmin(y)]), 'n_screened': int((~keep).sum()),
               'screened_bad': int((~keep & bad).sum()), 'n_bad': int(bad.sum()), 'full_screen': float(y[keep].min())}
        for m in MS7:
            th = theta_true('unif', m)
            for k in ('naive', 'aug3'):
                rec[f'{k}{m}'] = sx[m][k] - th; rec[f'cov_{k}{m}'] = abs(sx[m][k] - th) <= 1.96 * sx[m]['se_' + k]
                rec[f's_{k}{m}'] = sk[m][k] - th; rec[f'scov_{k}{m}'] = abs(sk[m][k] - th) <= 1.96 * sk[m]['se_' + k]
        recs.append(rec)
    s = {k: float(np.mean([x[k] for x in recs])) for k in recs[0]}
    out[f'D7_{pi}'] = s
    print('D7', pi, round(time.time() - t0), json.dumps({k: round(v, 3) for k, v in s.items()}), flush=True)

# ---------------- D8: gan co khi co qua phan tan ----------------
phi, m = 0.015, 3
for med in (25, 100):
    rec = []
    for r in range(R):
        U = draw_U('unif', n, rng); E = np.exp(rng.normal(np.log(med), 0.6, n))
        O1 = rng.poisson(E * np.exp(U + rng.normal(0, np.sqrt(phi), n)))
        O2 = rng.poisson(E * np.exp(U + rng.normal(0, np.sqrt(phi), n)))
        y1, y2 = np.log((O1 + .5) / E), np.log((O2 + .5) / E)
        ph = max(0.0, float(np.mean((y1 - y2) ** 2 - 1 / (O1 + .5) - 1 / (O2 + .5)) / 2))
        O = O1 + O2; y = np.log((O + .5) / (2 * E)); s2 = 1 / (O + .5)
        v = s2 + ph / 2
        sx = simex_orderm(y, v, (m,))[m]; sx0 = simex_orderm(y, s2, (m,))[m]
        th = theta_true('unif', m)
        bench = {'full_naive': y.min(), 'full_true': 0.0, 'om_naive': sx['naive'], 'om_true': th,
                 'om_simex_phi': sx['aug3'], 'om_simex_nophi': sx0['aug3']}
        z = {k: (y - b) / np.sqrt(v) for k, b in bench.items()}
        rec.append({k: int((zz > 1.645).sum()) for k, zz in z.items()} | {'phi_hat': ph})
    out[f'D8_{med}'] = {k: float(np.mean([x[k] for x in rec])) for k in rec[0]}
    print('D8', med, round(time.time() - t0), out[f'D8_{med}'], flush=True)
json.dump(out, open('d6_rev.json', 'w'), indent=1)
