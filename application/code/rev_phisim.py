"""Kiem tra: phi_raw am o nhom benh co phai do (5) lech am khi so ca nho (khong qua phan tan)."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A
from rev import parts, phi_raw
rng = np.random.default_rng(5)
a = pd.read_parquet(os.path.join(A.W, 'adm_A.parquet')); pr = pd.read_parquet(os.path.join(A.W, 'pred_A.parquet'))
D = a['D'].values.astype(int); p = pr['p_main'].values; H = a['CNES'].astype(str).values
oy = pd.Series(D).groupby([H, a['yr'].values]).sum().unstack(); A.EXCL.update(oy.index[(oy == 0).any(axis=1)])
dx = a['dx'].astype(str).values
G = {'AMI_I21': dx == 'I21', 'Stroke_I60_I64': np.isin(dx, ['I60','I61','I62','I63','I64']), 'Pneumonia_J12_J18': np.isin(dx, ['J12','J13','J14','J15','J16','J17','J18']), 'main': None}
out = {}
for nm, mk in G.items():
    g, yrs = A.hosp_table(a, p, D, mk)
    if mk is not None: g = g[(g[('n', yrs[0])] + g[('n', yrs[1])]) >= 30]
    O, E, S, y1, y2, s21, s22 = parts(g, yrs)
    E1, E2 = g[('E', yrs[0])].values, g[('E', yrs[1])].values
    S1, S2 = g[('S2', yrs[0])].values, g[('S2', yrs[1])].values
    smr = np.exp(A.eb_shrink(np.log((O + .5) / E), 1 / (O + .5)))
    sims = []
    for _ in range(200):
        N1, N2 = g[("n", yrs[0])].values.astype(int), g[("n", yrs[1])].values.astype(int); o1 = rng.binomial(N1, np.clip(E1 * smr / N1, 0, 1)); o2 = rng.binomial(N2, np.clip(E2 * smr / N2, 0, 1))
        t1, _ = A.sig2(o1, E1, S1); t2, _ = A.sig2(o2, E2, S2)
        sims.append(phi_raw(np.log((o1 + .5) / E1), np.log((o2 + .5) / E2), t1, t2))
    out[nm] = {'phi_raw_obs': phi_raw(y1, y2, s21, s22), 'phi_raw_null_mean': float(np.mean(sims)), 'phi_raw_null_sd': float(np.std(sims)),
               'E_year_median': float(np.median(E1))}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(A.W, 'rev_phisim.json'), 'w'), indent=1)
