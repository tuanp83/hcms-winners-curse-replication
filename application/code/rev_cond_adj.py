"""Do nhay nhom benh: phuong sai nhieu dieu chinh theo phan phi_raw am vuot muc null Bernoulli (rev_phisim2.json)."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A
from rev import parts, vo_group, tert
from simcore import simex_orderm
a = pd.read_parquet(os.path.join(A.W, 'adm_A.parquet')); pr = pd.read_parquet(os.path.join(A.W, 'pred_A.parquet'))
D = a['D'].values.astype(int); p = pr['p_main'].values; H = a['CNES'].astype(str).values
oy = pd.Series(D).groupby([H, a['yr'].values]).sum().unstack(); A.EXCL.update(oy.index[(oy == 0).any(axis=1)])
dx = a['dx'].astype(str).values
nul = json.load(open(os.path.join(A.W, 'rev_phisim2.json')))
G = {'AMI_I21': dx == 'I21', 'Stroke_I60_I64': np.isin(dx, ['I60','I61','I62','I63','I64']), 'Pneumonia_J12_J18': np.isin(dx, ['J12','J13','J14','J15','J16','J17','J18'])}
out = {}
for nm, mk in G.items():
    g, yrs = A.hosp_table(a, p, D, mk); g = g[(g[('n', yrs[0])] + g[('n', yrs[1])]) >= 30]
    O, E, S, *_ = parts(g, yrs); y = np.log((O + .5) / E); s2, _ = A.sig2(O, E, S)
    c = nul[nm]['phi_raw_obs'] - nul[nm]['null_mean']
    v = np.maximum(s2 + c / 2, 0.25 * s2)
    sx = simex_orderm(y, v, (10,))[10]
    vo = vo_group(y, v, tert(E), 10)
    fl = lambda b: int(((y - b) / np.sqrt(v) > 1.645).sum())
    out[nm] = {'c': c, 'naive': sx['naive'], 'simex': sx['aug3'], 'se': sx['se_aug3'], 'shift': sx['aug3'] - sx['naive'],
               'flag_naive': fl(sx['naive']), 'flag_simex': fl(sx['aug3']), 'W_naive': vo['W_naive'], 'W_corr': vo['W_corr'], 'p_corr': vo['p_corr']}
    print(nm, json.dumps(out[nm]))
json.dump(out, open(os.path.join(A.W, 'rev_cond_adj.json'), 'w'), indent=1)
