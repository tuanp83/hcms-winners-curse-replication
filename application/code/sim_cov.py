"""R11 (KE_HOACH_PHAN_TICH.md, 09/12/2026): sang loc do phu tu vong SIH/SIM theo co so.
Dung: python sim_cov.py -> work/sim_cov.json"""
import os, sys, glob, json, tempfile
import numpy as np, pandas as pd, pyreaddbc
from dbfread import DBF
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A

BASE = os.path.dirname(A.W)


def read_dbc(f, cols):
    with tempfile.TemporaryDirectory() as td:
        d = os.path.join(td, 'x.dbf'); pyreaddbc.dbc2dbf(f, d)
        return pd.DataFrame(iter(DBF(d, encoding='latin1', char_decode_errors='ignore')))[cols]


# SIM: giay chung tu tai benh vien (LOCOCOR = 1) theo CNES va nam
sim = []; blank = {}
files = sorted(glob.glob(os.path.join(BASE, 'sim', 'DO??20[12][89].dbc')))
assert len(files) == 54, len(files)
for f in files:
    d = read_dbc(f, ['LOCOCOR', 'CODESTAB', 'DTOBITO'])
    d = d[d['LOCOCOR'].astype(str).str.strip() == '1']
    uf = os.path.basename(f)[2:4]
    bl = blank.setdefault(uf, [0, 0]); bl[0] += int((d['CODESTAB'].astype(str).str.strip() == '').sum()); bl[1] += len(d)
    d = d[d['CODESTAB'].astype(str).str.strip() != '']
    d['yr'] = d['DTOBITO'].astype(str).str[-4:].astype(int)
    sim.append(d.groupby([d['CODESTAB'].astype(str).str.strip().str.zfill(7), 'yr']).size())
sim = pd.concat(sim).groupby(level=[0, 1]).sum().unstack(fill_value=0)
sim = sim[[2018, 2019]]

# SIH: luot co MORTE = 1, moi luot (IDENT = 1), theo nam ra vien
sih = []
for f in sorted(glob.glob(os.path.join(BASE, 'pq', 'RD??1[89]??.parquet')) + glob.glob(os.path.join(BASE, 'pq', 'RD??20??.parquet'))):
    d = pd.read_parquet(f, columns=['DT_SAIDA', 'MORTE', 'CNES'])
    d = d[d['MORTE'] == 1]
    d['yr'] = d['DT_SAIDA'].astype(str).str[:4]
    d = d[d['yr'].isin(['2018', '2019'])]
    sih.append(d.groupby([d['CNES'].astype(str).str.zfill(7), d['yr'].astype(int)]).size())
sih = pd.concat(sih).groupby(level=[0, 1]).sum().unstack(fill_value=0)[[2018, 2019]]

a = pd.read_parquet(os.path.join(A.W, 'adm_A.parquet'))
pr = pd.read_parquet(os.path.join(A.W, 'pred_A.parquet'))
D = a['D'].values.astype(int); p = pr['p_main'].values
H = a['CNES'].astype(str).values
oy = pd.Series(D).groupby([H, a['yr'].values]).sum().unstack()
ZERO = set(oy.index[(oy == 0).any(axis=1)])
A.EXCL.clear()
g_all, yrs = A.hosp_table(a, p, D)
hosp = g_all.index.astype(str).str.zfill(7)
ds = sim.reindex(hosp, fill_value=0); dh = sih.reindex(hosp, fill_value=0)
cov = dh.values / np.maximum(ds.values, 1)
out = {'n_hosp_before': int(len(hosp)), 'n_zero': len(ZERO),
       'sim_total': {str(k): int(v) for k, v in ds.sum().items()}, 'sih_total': {str(k): int(v) for k, v in dh.sum().items()},
       'coverage_ratio_total': float(dh.values.sum() / ds.values.sum()),
       'coverage_median_simge10': float(np.median(cov[(ds.values >= 10)])),
       'blank_codestab_share_by_uf': {k: v[0] / max(v[1], 1) for k, v in blank.items()},
       'blank_codestab_share_total': sum(v[0] for v in blank.values()) / sum(v[1] for v in blank.values()),
       'n_simlt10_both': int(((ds.values < 10).all(axis=1)).sum())}
zmask = np.isin(g_all.index.values, list(ZERO))
out['zero_hosp_coverage'] = {'n': int(zmask.sum()), 'n_sim_ge10_any': int(((ds.values >= 10).any(axis=1) & zmask).sum()),
                             'sim_median': float(np.median(ds.values[zmask].sum(axis=1)))}
res_main = json.load(open(os.path.join(A.W, 'results.json')))['main']
for thr in (0.25, 0.10, 0.50):
    bad = ((ds.values >= 10) & (cov < thr)).any(axis=1)
    drop = set(g_all.index.values[bad])
    A.EXCL.clear(); A.EXCL.update(drop)
    g, yrs = A.hosp_table(a, p, D)
    r = A.analyze(g, yrs, f'simcov_{thr}')
    E_all = (g_all[('E', yrs[0])] + g_all[('E', yrs[1])]).values
    te = np.searchsorted(np.quantile(E_all, [1 / 3, 2 / 3]), E_all)
    m = r['m']
    out[f'thr_{thr}'] = {'n_drop': int(bad.sum()), 'n_drop_by_E_tercile': [int((bad & (te == k)).sum()) for k in range(3)],
                         'overlap_zero': int((bad & zmask).sum()), 'zero_kept': int((~bad & zmask).sum()),
                         'n_hosp': r['n_hosp'], 'm': m, 'phi': r['phi'], 'f0': r['f0'], 'prod': r['f0'] * r['sigma_noise_median'],
                         'dea': r['dea'], 'dea_O': r['dea_hosp_O'], 'dea_E': r['dea_hosp_E'],
                         'naive': r['orderm'][m]['naive'], 'aug3': r['orderm'][m]['aug3'], 'se3': r['orderm'][m]['se_aug3'],
                         'aug4': r['orderm'][m]['aug4'], 'npmle': r['npmle'][m],
                         'm3': {k: r['orderm'][3][k] for k in ('naive', 'aug3', 'se_aug3')}, 'npmle_m3': r['npmle'][3],
                         'flags': r['flags'], 'vo': r['vo']}
    print(thr, json.dumps(out[f'thr_{thr}'], default=float)[:1500], flush=True)
json.dump(out, open(os.path.join(A.W, 'sim_cov.json'), 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if not k.startswith('thr')}, default=float))
