"""Managerial illustration, design D1 (CRS, Poisson deaths).

(a) Flagging: how many hospitals are flagged as 'significantly worse than the
    benchmark' when the benchmark is the naive full frontier, the naive
    order-m frontier, or the SIMEX order-m frontier, versus the true order-m
    benchmark; who sits on the naive frontier; quartile changes after
    empirical-Bayes shrinkage.
(b) Funnel-plot figure for one simulated data set.
Usage: python3 d5_illus.py <R> <seed>
"""
import sys, json
import numpy as np
from simcore import simex_orderm, orderm_emp, eb_shrink, theta_true, draw_U

R, seed = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
n, m = 2000, 3
out = {}
for med in (25, 100):
    rec = []
    for r in range(R):
        U = draw_U('unif', n, rng)
        E = np.exp(rng.normal(np.log(med), 0.6, n))
        O = rng.poisson(E * np.exp(U))
        y = np.log((O + 0.5) / E)
        s2 = 1 / (O + 0.5)
        sx = simex_orderm(y, s2, (m,))[m]
        th = theta_true('unif', m)
        bench = {'full_naive': y.min(), 'full_true': 0.0, 'om_naive': sx['naive'], 'om_simex': sx['aug3'], 'om_simex4': sx['aug4'], 'om_true': th}
        z = {k: (y - b) / np.sqrt(s2) for k, b in bench.items()}
        flags = {k: int((v > 1.645).sum()) for k, v in z.items()}
        i0 = int(np.argmin(y))
        size_tercile = int(np.searchsorted(np.quantile(E, [1 / 3, 2 / 3]), E[i0]))
        u_pct = float((U < U[i0]).mean())
        yeb = eb_shrink(y, s2)
        q_raw = np.searchsorted(np.quantile(y, [.25, .5, .75]), y)
        q_eb = np.searchsorted(np.quantile(yeb, [.25, .5, .75]), yeb)
        q_true = np.searchsorted(np.quantile(U, [.25, .5, .75]), U)
        best_raw = q_raw == 0
        rec.append({'flags': flags, 'tercile': size_tercile, 'u_pct': u_pct,
                    'bench_err': {k: float(b - (0.0 if k.startswith('full') else th)) for k, b in bench.items()},
                    'q_change': float((q_raw != q_eb).mean()),
                    'raw_best_truly_best': float((q_true[best_raw] == 0).mean()),
                    'eb_best_truly_best': float((q_true[q_eb == 0] == 0).mean())})
    s = {'flags_mean': {k: float(np.mean([r_['flags'][k] for r_ in rec])) for k in rec[0]['flags']},
         'bench_err_mean': {k: float(np.mean([r_['bench_err'][k] for r_ in rec])) for k in rec[0]['bench_err']},
         'frontier_in_smallest_tercile': float(np.mean([r_['tercile'] == 0 for r_ in rec])),
         'frontier_u_pct_median': float(np.median([r_['u_pct'] for r_ in rec])),
         'frontier_u_pct_mean': float(np.mean([r_['u_pct'] for r_ in rec])),
         'q_change_mean': float(np.mean([r_['q_change'] for r_ in rec])),
         'raw_best_truly_best': float(np.mean([r_['raw_best_truly_best'] for r_ in rec])),
         'eb_best_truly_best': float(np.mean([r_['eb_best_truly_best'] for r_ in rec]))}
    out[str(med)] = s
    print(med, json.dumps(s), flush=True)
json.dump(out, open('d5_illus.json', 'w'), indent=1)

# ---------------- funnel figure ----------------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rng = np.random.default_rng(7)
n2 = 500
U = draw_U('unif', n2, rng)
E = np.exp(rng.normal(np.log(60), 0.8, n2))
O = rng.poisson(E * np.exp(U))
y = np.log((O + 0.5) / E)
s2 = 1 / (O + 0.5)
sx = simex_orderm(y, s2, (m,))[m]
smr = (O + 0.5) / E
b_full, b_simex, b_true = np.exp(y.min()), np.exp(sx['aug4']), np.exp(theta_true('unif', m))
xs = np.exp(np.linspace(np.log(E.min() * 0.9), np.log(E.max() * 1.1), 200))
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.scatter(E, smr, s=9, color='0.55', alpha=0.7, lw=0, label='Bệnh viện')
i0 = int(np.argmin(y))
ax.scatter([E[i0]], [smr[i0]], s=60, facecolor='none', edgecolor='#b2182b', lw=1.5,
           label='Bệnh viện xác định biên DEA')
ax.axhline(b_full, color='#b2182b', lw=1.3, ls='--', label='Biên DEA thông thường (min SMR)')
ax.axhline(b_simex, color='#2166ac', lw=1.6, label='Chuẩn order-3 hiệu chỉnh (SIMEX)')
ax.axhline(b_true, color='k', lw=0.9, ls=':', label='Chuẩn order-3 thật')
for zq, a in ((1.96, 0.9), (3.09, 0.5)):
    ax.plot(xs, b_simex * np.exp(zq / np.sqrt(xs * b_simex)), color='#2166ac', lw=0.7, alpha=a)
ax.set_xscale('log')
ax.set_xlabel('Số ca tử vong kỳ vọng $E_i$ (thang log)')
ax.set_ylabel('SMR quan sát')
ax.set_ylim(0, max(3.0, np.quantile(smr, 0.995)))
ax.legend(fontsize=7.5, loc='upper right', frameon=False)
fig.tight_layout()
fig.savefig('fig_funnel.pdf')
fig.savefig('fig_funnel.png', dpi=150)
print('funnel: frontier E =', round(float(E[i0]), 1), 'b_full', round(b_full, 3), 'b_simex', round(b_simex, 3), 'b_true', round(b_true, 3))
