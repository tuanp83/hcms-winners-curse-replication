"""R17 (KE_HOACH_PHAN_TICH.md, 09/12/2026): dot quy voi m = 9 theo quy tac khuyen nghi (nguong 0,35).
Dung: python r17_stroke.py -> work/r17_stroke.json"""
import os, sys, glob, json, tempfile
import numpy as np, pandas as pd, pyreaddbc
from dbfread import DBF
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A
from rev import parts, vo_group, tert

BASE = os.path.dirname(A.W)
ICU = {f'{c:02d}' for c in range(74, 87)} | {'51', '52'}


def read_dbc(f, cols):
    with tempfile.TemporaryDirectory() as td:
        d = os.path.join(td, 'x.dbf'); pyreaddbc.dbc2dbf(f, d)
        return pd.DataFrame(iter(DBF(d, encoding='latin1')))[cols]


lt = pd.concat([read_dbc(f, ['CNES', 'TP_LEITO', 'CODLEITO', 'QT_SUS']) for f in sorted(glob.glob(os.path.join(BASE, 'cnes', 'LT??1912.dbc')))])
lt = lt[lt['TP_LEITO'].astype(str) != '7']
lt['icu'] = lt['CODLEITO'].astype(str).str.zfill(2).isin(ICU)
icu_beds = lt[lt['icu']].groupby('CNES')['QT_SUS'].sum()

a = pd.read_parquet(os.path.join(A.W, 'adm_A.parquet'), columns=['CNES', 'yr', 'D', 'dx'])
p = pd.read_parquet(os.path.join(A.W, 'pred_A.parquet'))['p_main'].values
D = a['D'].values.astype(int); H = a['CNES'].astype(str).values
oy = pd.Series(D).groupby([H, a['yr'].values]).sum().unstack()
A.EXCL.clear(); A.EXCL.update(oy.index[(oy == 0).any(axis=1)])
mk = np.isin(a['dx'].astype(str).values, ['I60', 'I61', 'I62', 'I63', 'I64'])
g, yrs = A.hosp_table(a, p, D, mk)
g = g[(g[('n', yrs[0])] + g[('n', yrs[1])]) >= 30]
out = {}
for m in (9, 10):
    r = A.analyze(g, yrs, f'stroke_m{m}', m_fixed=m)
    y, E = r['_y'], r['_E']
    O, Ee, S, *_ = parts(g, yrs); s2, _ = A.sig2(O, Ee, S); v = s2 + r['phi'] / 2
    icu = pd.Series(r['_h']).map(icu_beds).fillna(0).values > 0
    out[f'm{m}'] = {'n': r['n_hosp'], 'f0': r['f0'], 'smed': r['sigma_noise_median'], 'prod': r['f0'] * r['sigma_noise_median'],
                    'naive': r['orderm'][m]['naive'], 'aug3': r['orderm'][m]['aug3'], 'se3': r['orderm'][m]['se_aug3'],
                    'aug4': r['orderm'][m]['aug4'], 'se4': r['orderm'][m]['se_aug4'], 'npmle': r['npmle'][m],
                    'flags': r['flags'], 'vo_E': r['vo'], 'n_icu': int(icu.sum()),
                    'vo_icu': vo_group(y[icu], v[icu], tert(E[icu]), m), 'vo_noicu': vo_group(y[~icu], v[~icu], tert(E[~icu]), m)}
    print(m, json.dumps(out[f'm{m}'], default=float), flush=True)
json.dump(out, open(os.path.join(A.W, 'r17_stroke.json'), 'w'), indent=1, default=float)
