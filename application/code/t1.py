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


te = dea_out_vrs(X, Y)
res = json.load(open(os.path.join(W, 'results.json')))
m = res['main']['m']; th = res['main']['orderm'][str(m)]['aug3']
q_unc = np.exp(df['y'].min() - df['y'].values)          # khong hieu chinh: bien DEA tren SMR tho
q_cor = np.exp(th - df['yeb'].values)                    # co hieu chinh: chuan SIMEX, SMR co rut EB
qt = lambda v: np.searchsorted(np.quantile(v, [.25, .5, .75]), v)
tq = qt(te); qu = qt(q_unc); qc = qt(q_cor)
t1 = {'n_hosp_t1': int(n), 'te_median': float(np.median(te)), 'te_p25': float(np.quantile(te, .25)),
      'te_p75': float(np.quantile(te, .75)), 'share_te1': float((te > 0.9999).mean()),
      'inputs_median': dict(zip(['beds', 'icu_beds', 'md_fte', 'nurse_fte'], np.median(X, axis=0).tolist())),
      'spearman_te_quality_uncorr': float(spearmanr(te, q_unc)[0]), 'spearman_te_quality_corr': float(spearmanr(te, q_cor)[0]),
      'cross_uncorr': pd.crosstab(tq, qu).values.tolist(), 'cross_corr': pd.crosstab(tq, qc).values.tolist(),
      'quality_quartile_change': int((qu != qc).sum()),
      'top_te_top_q_uncorr': int(((tq == 3) & (qu == 3)).sum()), 'top_te_top_q_corr': int(((tq == 3) & (qc == 3)).sum()),
      'q_uncorr_median': float(np.median(q_unc)), 'q_corr_median': float(np.median(q_cor))}
res['t1'] = t1
json.dump(res, open(os.path.join(W, 'results.json'), 'w'), indent=1)
print(json.dumps(t1, indent=1))
