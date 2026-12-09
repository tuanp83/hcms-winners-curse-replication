"""Figure 2: coverage of 95% intervals against (m-1) f0 sigma_med, design D1 (36 cells), true f0."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter
F0 = {'unif': 1 / 0.7, 'exp': 4.0}
pts = {'quad': [], 'aug3': [], 'aug4': []}
for dist in ('unif', 'exp'):
    d = json.load(open(f'd1_{dist}.json'))
    for cell, v in d.items():
        for m in (3, 5, 10):
            x = (m - 1) * F0[dist] * v['sig_med']
            for b in pts:
                pts[b].append((x, v[f'm{m}'][b]['cov']))
fig, ax = plt.subplots(figsize=(6.4, 3.4))
sty = {'quad': ('o', '#d6604d', r'Quadratic $\{1,\zeta,\zeta^2\}$'),
       'aug3': ('s', '#f4a636', r'Three functions $\{1,1+\zeta,(1+\zeta)^{3/2}\}$'),
       'aug4': ('^', '#4a7fb0', r'Four functions (adds $(1+\zeta)^2$)')}
for b, (mk, c, lab) in sty.items():
    xs, ys = zip(*pts[b]); ax.scatter(xs, ys, marker=mk, s=18, color=c, label=lab, alpha=0.9, lw=0)
ax.axhline(0.95, color='0.5', ls='--', lw=0.8); ax.text(0.155, 0.96, '0.95', fontsize=7, color='0.5')
ax.set_xscale('log'); ax.xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5]))
ax.xaxis.set_major_formatter(FixedFormatter(['0.2', '0.5', '1', '2', '5'])); ax.xaxis.set_minor_formatter(FixedFormatter([]))
ax.set_xlabel(r'$(m-1)\,f_0\,\sigma_{\rm med}$'); ax.set_ylabel('Coverage of the 95% interval')
ax.set_ylim(-0.03, 1.02); ax.spines[['top', 'right']].set_visible(False)
ax.legend(fontsize=7, loc='lower left', frameon=False)
fig.tight_layout(); fig.savefig('fig_coverage_en.pdf')
print(len(pts['aug3']))
