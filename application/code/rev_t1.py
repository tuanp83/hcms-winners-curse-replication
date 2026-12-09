"""T1: DEA VRS huong dau ra nam 2019 va bang cheo voi hieu qua chat luong (KE_HOACH muc 6).
Dung: python t1.py  (can work/results.json, work/hosp_main.parquet, work/out_t1_A.parquet)"""
import os, glob, json, tempfile
import numpy as np, pandas as pd, pyreaddbc
from dbfread import DBF
from scipy.optimize import linprog
from scipy.stats import spearmanr

BASE = os.environ.get('K3M_DATA', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = os.path.join(BASE, 'work')
ICU = {f'{c:02d}' for c in range(74, 87)} | {'51', '52'}


def read_dbc(f, cols):
    with tempfile.TemporaryDirectory() as td:
        d = os.path.join(td, 'x.dbf'); pyreaddbc.dbc2dbf(f, d)
        t = DBF(d, encoding='latin1', load=False)
        return pd.DataFrame(({c: r[c] for c in cols} for r in t), columns=cols)


lt = pd.concat([read_dbc(f, ['CNES', 'TP_LEITO', 'CODLEITO', 'QT_SUS']) for f in sorted(glob.glob(os.path.join(BASE, 'cnes', 'LT??1912.dbc')))])
lt['CNES'] = lt['CNES'].astype(str).str.zfill(7)
lt['icu'] = lt['CODLEITO'].astype(str).str.zfill(2).isin(ICU)
lt['QT_SUS'] = pd.to_numeric(lt['QT_SUS'], errors='coerce').fillna(0)
lt = lt[lt['TP_LEITO'].astype(str) != '7']   # bo hospital-dia
beds = lt.groupby(['CNES', 'icu'])['QT_SUS'].sum().unstack(fill_value=0).rename(columns={False: 'beds', True: 'icu_beds'})

pfc = ['CNES', 'CBO', 'HORAOUTR', 'HORAHOSP', 'HORA_AMB']
pf = []
for f in sorted(glob.glob(os.path.join(BASE, 'cnes', 'PF??1912.dbc'))):
    d = read_dbc(f, pfc)
    d['CBO'] = d['CBO'].astype(str)
    d = d[d['CBO'].str.startswith('225') | d['CBO'].str.startswith('2235')]
    pf.append(d)
pf = pd.concat(pf)
pf['CNES'] = pf['CNES'].astype(str).str.zfill(7)
pf['h'] = sum(pd.to_numeric(pf[c], errors='coerce').fillna(0) for c in ['HORAOUTR', 'HORAHOSP', 'HORA_AMB'])
pf['grp'] = np.where(pf['CBO'].str.startswith('2235'), 'nurse_fte', np.where(pf['CBO'].str.startswith('225'), 'md_fte', 'x'))
staff = pf[pf['grp'] != 'x'].groupby(['CNES', 'grp'])['h'].sum().unstack(fill_value=0) / 40

out = pd.read_parquet(os.path.join(W, 'out_t1_A.parquet'))
hm = pd.read_parquet(os.path.join(W, 'hosp_main.parquet')).set_index('CNES')
df = hm.join(out, how='left').join(beds, how='left').join(staff, how='left')
X = df[['beds', 'icu_beds', 'md_fte', 'nurse_fte']].fillna(0).values; Y = df['y_sigtap'].values
ok = (X[:, 0] > 0) & (X[:, 2] > 0) & (X[:, 3] > 0) & (Y > 0)
df = df[ok]; X = X[ok]; Y = Y[ok]; n = len(df)


def dea_out_vrs(X, Y):
    n = len(Y); te = np.zeros(n)
    for o in range(n):
        # bien: [phi, lambda_1..n]; max phi
        c = np.r_[-1.0, np.zeros(n)]
        A_in = np.c_[np.zeros((X.shape[1], 1)), X.T]; b_in = X[o]
        A_out = np.r_[Y[o], -Y][None, :]; b_out = [0.0]
        A_eq = np.r_[0.0, np.ones(n)][None, :]
        r = linprog(c, A_ub=np.r_[A_in, A_out], b_ub=np.r_[b_in, b_out], A_eq=A_eq, b_eq=[1.0],
                    bounds=[(1, None)] + [(0, None)] * n, method='highs')
        te[o] = 1 / r.x[0]
    return te


# ===== phan tich bo sung 09/12/2026: R4 (T1 order-m) va R3b (so luong-ket qua theo co/khong giuong hoi suc) =====
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A


def orderm_out_te(X, Y, m):
    """Hieu qua order-m huong dau ra, mot dau ra: TE = Y_o / E[max Y_j trong m lan rut tu {j: X_j <= X_o}] (tinh chinh xac)."""
    te = np.zeros(len(Y))
    for o in range(len(Y)):
        dom = np.all(X <= X[o], axis=1)
        v = np.sort(Y[dom]); k = len(v); i = np.arange(1, k + 1)
        emax = float(np.sum(v * ((i / k) ** m - ((i - 1) / k) ** m)))
        te[o] = Y[o] / emax
    return te


res = json.load(open(os.path.join(W, 'results.json')))
m = res['main']['m']; th = res['main']['orderm'][str(m)]['aug3']
q_unc = np.exp(df['y'].min() - df['y'].values); q_cor = np.exp(th - df['yeb'].values)
out = {'n_hosp_t1': int(n)}
for mm in (25, 50):
    te = orderm_out_te(X, Y, mm)
    out[f'orderm_{mm}'] = {'te_median': float(np.median(te)), 'te_p25': float(np.quantile(te, .25)), 'te_p75': float(np.quantile(te, .75)),
                           'share_gt1': float((te > 1).mean()),
                           'spearman_uncorr': float(spearmanr(te, q_unc)[0]), 'spearman_corr': float(spearmanr(te, q_cor)[0])}
# R3b
arr = np.load(os.path.join(W, 'rev_main_arrays.npy'))
hm2 = pd.read_parquet(os.path.join(W, 'hosp_main.parquet'))
assert np.allclose(hm2['y'].values, arr[:, 0])
icu = hm2['CNES'].map(beds['icu_beds']).fillna(0).values > 0
y, v, E = arr[:, 0], arr[:, 1], arr[:, 2]
from rev import vo_group, tert
out['R3b'] = {'n_icu': int(icu.sum()), 'n_noicu': int((~icu).sum()),
              'E_median_icu': float(np.median(E[icu])), 'E_median_noicu': float(np.median(E[~icu]))}
for nm, s in (('icu', icu), ('noicu', ~icu)):
    out['R3b'][nm] = vo_group(y[s], v[s], tert(E[s]), m)
out['R3b']['by_icu_two_groups'] = vo_group(y, v, icu.astype(int), m)
rr = json.load(open(os.path.join(W, 'results_rev.json'))) if os.path.exists(os.path.join(W, 'results_rev.json')) else {}
rr['R4_t1_orderm'] = {k: v_ for k, v_ in out.items() if k != 'R3b'}; rr['R3b_vo_icu'] = out['R3b']
json.dump(rr, open(os.path.join(W, 'results_rev.json'), 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
