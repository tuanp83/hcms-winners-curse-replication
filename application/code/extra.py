"""Phan tich bo sung (KE_HOACH, thay doi 09/12): mo hinh khong ICU; T1 loai 1% nhan luc/luot thap nhat."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import analysis as A
from scipy.stats import spearmanr
W = A.W
res = json.load(open(os.path.join(W, 'results.json')))
a = pd.read_parquet(os.path.join(W, 'adm_A.parquet')); pr = pd.read_parquet(os.path.join(W, 'pred_noicu_A.parquet'))
D = a['D'].values.astype(int)
oy = pd.Series(D).groupby([a['CNES'].astype(str).values, a['yr'].values]).sum().unstack()
A.EXCL.update(oy.index[(oy == 0).any(axis=1)])
g, yrs = A.hosp_table(a, pr['p_noicu'].values, D)
r = A.analyze(g, yrs, 'no_icu', full=False)
m = 10
r['vo'] = None
y = np.log((g[('O', yrs[0])] + g[('O', yrs[1])] + .5) / (g[('E', yrs[0])] + g[('E', yrs[1])])).values
O = (g[('O', yrs[0])] + g[('O', yrs[1])]).values; E = (g[('E', yrs[0])] + g[('E', yrs[1])]).values
S = (g[('S2', yrs[0])] + g[('S2', yrs[1])]).values
s2, _ = A.sig2(O, E, S); v = s2 + r['phi'] / 2
r['vo'] = A.volume_outcome(y, v, E, r['m'])
res['extra_no_icu'] = A.strip(r)
# T1 loai 1% nhan luc/luot thap nhat
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 't1.py')).read().split("te = dea_out_vrs")[0].split("res = json.load")[0])
staff_pa = (X[:, 2] + X[:, 3]) / df['n_all'].values
keep = staff_pa > np.quantile(staff_pa, 0.01)
te2 = dea_out_vrs(X[keep], Y[keep])
d2 = df[keep]
th = res['main']['orderm'][str(res['main']['m'])]['aug3']
qu = np.exp(d2['y'].min() - d2['y'].values); qc = np.exp(th - d2['yeb'].values)
res['extra_t1_trim'] = {'n': int(keep.sum()), 'te_median': float(np.median(te2)),
                        'spearman_uncorr': float(spearmanr(te2, qu)[0]), 'spearman_corr': float(spearmanr(te2, qc)[0])}
json.dump(res, open(os.path.join(W, 'results.json'), 'w'), indent=1)
print(json.dumps({k: res['extra_no_icu'][k] for k in ['n_hosp', 'phi', 'm', 'dea']}), res['extra_no_icu']['orderm']['10'], res['extra_no_icu']['orderm']['3'])
print(json.dumps(res['extra_no_icu']['vo'])); print(res['extra_t1_trim'])
