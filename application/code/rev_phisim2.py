"""Null cap benh nhan (Bernoulli tung ca, SMR co dinh theo benh vien, khong qua phan tan) cho phi_raw o ba nhom benh."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A
from rev import parts, phi_raw
rng = np.random.default_rng(6)
a = pd.read_parquet(os.path.join(A.W, 'adm_A.parquet')); pr = pd.read_parquet(os.path.join(A.W, 'pred_A.parquet'))
D = a['D'].values.astype(int); p = pr['p_main'].values; H = a['CNES'].astype(str).values
oy = pd.Series(D).groupby([H, a['yr'].values]).sum().unstack(); A.EXCL.update(oy.index[(oy == 0).any(axis=1)])
dx = a['dx'].astype(str).values
G = {'AMI_I21': dx == 'I21', 'Stroke_I60_I64': np.isin(dx, ['I60','I61','I62','I63','I64']), 'Pneumonia_J12_J18': np.isin(dx, ['J12','J13','J14','J15','J16','J17','J18'])}
out = {}
for nm, mk in G.items():
    g, yrs = A.hosp_table(a, p, D, mk)
    g = g[(g[('n', yrs[0])] + g[('n', yrs[1])]) >= 30]
    O, E, S, y1, y2, s21, s22 = parts(g, yrs)
    smr = pd.Series(np.exp(A.eb_shrink(np.log((O + .5) / E), 1 / (O + .5))), index=g.index)
    sub = pd.DataFrame({'h': H[mk], 'yr': a['yr'].values[mk], 'p': p[mk]})
    sub = sub[sub['h'].isin(g.index)]
    pp = np.clip(sub['p'].values * smr.loc[sub['h']].values, 0, 1)
    sims = []
    for _ in range(100):
        d = (rng.random(len(pp)) < pp).astype(int)
        gs, _ = A.hosp_table(pd.DataFrame({'CNES': sub['h'].values, 'yr': sub['yr'].values}), sub['p'].values, d)
        gs = gs.loc[g.index]
        _, _, _, t1, t2, u1, u2 = parts(gs, yrs)
        sims.append(phi_raw(t1, t2, u1, u2))
    out[nm] = {'phi_raw_obs': phi_raw(y1, y2, s21, s22), 'null_mean': float(np.mean(sims)), 'null_sd': float(np.std(sims))}
    print(nm, out[nm], flush=True)
json.dump(out, open(os.path.join(A.W, 'rev_phisim2.json'), 'w'), indent=1)
