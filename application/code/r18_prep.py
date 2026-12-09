"""R18 (KE_HOACH_PHAN_TICH.md): mang cho mau sang loc SIM (nguong 0,25) va ty le cap cuu trong mau chinh.
Dung: python r18_prep.py -> work/rev2_arrays_sim.npz, work/r18_emer.json"""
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


sim = []
for f in sorted(glob.glob(os.path.join(BASE, 'sim', 'DO??20[12][89].dbc'))):
    d = read_dbc(f, ['LOCOCOR', 'CODESTAB', 'DTOBITO'])
    d = d[(d['LOCOCOR'].astype(str).str.strip() == '1') & (d['CODESTAB'].astype(str).str.strip() != '')]
    d['yr'] = d['DTOBITO'].astype(str).str[-4:].astype(int)
    sim.append(d.groupby([d['CODESTAB'].astype(str).str.strip().str.zfill(7), 'yr']).size())
sim = pd.concat(sim).groupby(level=[0, 1]).sum().unstack(fill_value=0)[[2018, 2019]]
sih = []
for f in sorted(glob.glob(os.path.join(BASE, 'pq', 'RD??1[89]??.parquet')) + glob.glob(os.path.join(BASE, 'pq', 'RD??20??.parquet'))):
    d = pd.read_parquet(f, columns=['DT_SAIDA', 'MORTE', 'CNES'])
    d = d[d['MORTE'] == 1]; d['yr'] = d['DT_SAIDA'].astype(str).str[:4]
    d = d[d['yr'].isin(['2018', '2019'])]
    sih.append(d.groupby([d['CNES'].astype(str).str.zfill(7), d['yr'].astype(int)]).size())
sih = pd.concat(sih).groupby(level=[0, 1]).sum().unstack(fill_value=0)[[2018, 2019]]

a = pd.read_parquet(os.path.join(A.W, 'adm_A.parquet'))
p = pd.read_parquet(os.path.join(A.W, 'pred_A.parquet'))['p_main'].values
D = a['D'].values.astype(int); H = a['CNES'].astype(str).values
oy = pd.Series(D).groupby([H, a['yr'].values]).sum().unstack()
ZERO = set(oy.index[(oy == 0).any(axis=1)])
A.EXCL.clear()
g_all, yrs = A.hosp_table(a, p, D)
hosp = g_all.index.astype(str).str.zfill(7)
ds = sim.reindex(hosp, fill_value=0).values; dh = sih.reindex(hosp, fill_value=0).values
bad = ((ds >= 10) & (dh / np.maximum(ds, 1) < 0.25)).any(axis=1)
A.EXCL.update(g_all.index.values[bad])
g, yrs = A.hosp_table(a, p, D)
res = json.load(open(os.path.join(A.W, 'results.json')))
out = {}
for k in ('O', 'E', 'S2'):
    out[f'simscr__{k}1'] = g[(k, yrs[0])].values.astype(float); out[f'simscr__{k}2'] = g[(k, yrs[1])].values.astype(float)
out['simscr__m'] = np.array([10])
sel = np.isin(H, g.index.values)
out['simscr__ph'] = pd.Index(g.index.values).get_indexer(H[sel]).astype(np.int32)
out['simscr__py'] = (a['yr'].values[sel] == yrs[1]).astype(np.int8)
out['simscr__pp'] = p[sel].astype(np.float64)
np.savez_compressed(os.path.join(A.W, 'rev2_arrays_sim.npz'), **out)
print('simscr n', len(g))
# (c) ty le cap cuu trong mau chinh
A.EXCL.clear(); A.EXCL.update(ZERO)
keep = ~np.isin(H, list(ZERO)) & np.isin(H, g_all.index.values)
emer = a['car'].astype(str).values != '01'
o = {'share_admissions': float(emer[keep].mean()), 'share_deaths': float(D[keep & emer].sum() / D[keep].sum()),
     'share_E': float(p[keep & emer].sum() / p[keep].sum())}
r = res['sens']
o['sens_keys'] = list(r.keys())
json.dump(o, open(os.path.join(A.W, 'r18_emer.json'), 'w'), indent=1, default=float)
print(o)
