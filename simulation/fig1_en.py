"""Figure 1: bieu do pheu mo phong; gioi han kiem soat quanh muc trung binh (Poisson + tau^2 DerSimonian-Laird), chuan la duong ngang."""
import numpy as np
from simcore import simex_orderm, theta_true, draw_U
m = 3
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
ax.scatter(E, smr, s=9, color='0.55', alpha=0.7, lw=0, label='Hospitals')
i0 = int(np.argmin(y))
ax.scatter([E[i0]], [smr[i0]], s=60, facecolor='none', edgecolor='#b2182b', lw=1.5,
           label='Hospital defining the DEA frontier')
ax.axhline(b_full, color='#b2182b', lw=1.3, ls='--', label='Conventional DEA frontier (min SMR)')
ax.axhline(b_simex, color='#2166ac', lw=1.6, label='Corrected order-3 benchmark (SIMEX)')
ax.axhline(b_true, color='k', lw=0.9, ls=':', label='True order-3 benchmark')
ybar = np.log(O.sum() / E.sum())
w = 1 / s2; yw = (w * y).sum() / w.sum(); Q = float((w * (y - yw) ** 2).sum())
tau2 = max(0.0, (Q - (n2 - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
for zq, a in ((1.96, 0.9), (3.09, 0.5)):
    for sg in (1, -1):
        ax.plot(xs, np.exp(ybar + sg * zq * np.sqrt(1 / (xs * np.exp(ybar)) + tau2)), color='0.25', lw=0.7, alpha=a,
                label=('95% and 99.8% limits around the overall mean' if (zq == 1.96 and sg == 1) else None))
ax.axhline(np.exp(ybar), color='0.25', lw=0.9, ls='-.', label='Overall mean (total O / total E)')
ax.set_xscale('log')
ax.set_xlabel('Expected deaths $E_i$ (log scale)')
ax.set_ylabel('Observed SMR')
ax.set_ylim(0, 3.9)
ax.legend(fontsize=7, loc="upper center", ncol=2, frameon=False)
fig.tight_layout()
fig.savefig('fig_funnel_en.pdf')
fig.savefig('fig_funnel_en.png', dpi=150)
print('tau2', round(tau2,4), 'ybar', round(float(np.exp(ybar)),3), 'flag95', int(((y-ybar)/np.sqrt(s2+tau2)>1.96).sum()))
