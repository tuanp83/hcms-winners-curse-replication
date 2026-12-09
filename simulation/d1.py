"""Design D1: canonical CRS model, Poisson deaths, known E.

Usage: python3 d1.py <dist> <R> <seed>
"""
import sys, json, time
import numpy as np
from simcore import simex_orderm, eb_shrink, orderm_emp, theta_true, draw_U

dist, R, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(seed)
MS = (3, 5, 10)
out = {}
t0 = time.time()
for n in (500, 2000):
    for med in (25, 100, 400):
        recs = []
        for r in range(R):
            U = draw_U(dist, n, rng)
            E = np.exp(rng.normal(np.log(med), 0.6, n))
            mu = E * np.exp(U)
            O = rng.poisson(mu)
            y = np.log((O + 0.5) / E)
            s2 = 1 / (O + 0.5)
            res = simex_orderm(y, s2, MS)
            yeb = eb_shrink(y, s2)
            rec = {'full_naive': y.min(), 'full_eb': yeb.min()}
            for m in MS:
                th = theta_true(dist, m)
                rr = res[m]
                rec[f'm{m}'] = {
                    'naive': rr['naive'] - th, 'eb': orderm_emp(yeb, m) - th,
                    'quad': rr['quad'] - th, 'aug3': rr['aug3'] - th, 'aug4': rr['aug4'] - th,
                    'cov_naive': abs(rr['naive'] - th) <= 1.96 * rr['se_naive'],
                    'cov_quad': abs(rr['quad'] - th) <= 1.96 * rr['se_quad'],
                    'cov_aug3': abs(rr['aug3'] - th) <= 1.96 * rr['se_aug3'],
                    'cov_aug4': abs(rr['aug4'] - th) <= 1.96 * rr['se_aug4'],
                    'se_aug3': rr['se_aug3'],
                }
            recs.append(rec)
        summ = {'sig_med': float(np.median(1 / np.sqrt(mu))),
                'full_naive_bias': float(np.mean([x['full_naive'] for x in recs])),
                'full_naive_sd': float(np.std([x['full_naive'] for x in recs])),
                'full_eb_bias': float(np.mean([x['full_eb'] for x in recs]))}
        for m in MS:
            d = {}
            for k in ('naive', 'eb', 'quad', 'aug3', 'aug4'):
                a = np.array([x[f'm{m}'][k] for x in recs])
                d[k] = {'bias': float(a.mean()), 'sd': float(a.std(ddof=1)), 'rmse': float(np.sqrt((a ** 2).mean()))}
            for k in ('naive', 'quad', 'aug3', 'aug4'):
                d[k]['cov'] = float(np.mean([x[f'm{m}']['cov_' + k] for x in recs]))
            d['aug3']['mean_se'] = float(np.mean([x[f'm{m}']['se_aug3'] for x in recs]))
            summ[f'm{m}'] = d
        out[f'{n}_{med}'] = summ
        print(dist, n, med, 'done', round(time.time() - t0), 's', flush=True)
        json.dump(out, open(f'd1_{dist}.json', 'w'), indent=1)
