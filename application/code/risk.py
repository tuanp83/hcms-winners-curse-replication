"""Mo hinh rui ro cross-fit theo benh vien (KE_HOACH muc 4).
Dung: python risk.py A|B  -> work/pred_{P}.parquet (p_main, p_d7, p_dt, p_red) + work/risk_log_{P}.json
"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import roc_auc_score

BASE = os.environ.get('K3M_DATA', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = sys.argv[1]
NTRAIN = 3_000_000
rng = np.random.default_rng(2026)
a = pd.read_parquet(os.path.join(BASE, 'work', f'adm_{P}.parquet'))
n = len(a)
dx = a['dx'].astype(str)


def chapter(s):
    L = s.str[0]; num = pd.to_numeric(s.str[1:3], errors='coerce').fillna(0)
    ch = L.copy()
    ch[(L == 'D') & (num >= 50)] = 'D2'
    ch[(L == 'H') & (num >= 60)] = 'H2'
    return ch


ch = chapter(dx)
X = pd.DataFrame({
    'age': a['age'].astype(float).values,
    'sex': a['sex'].astype(int).values,
    'car': pd.Categorical(a['car'].astype(str)).codes,
    'chap': pd.Categorical(ch).codes,
    'pgrp': pd.Categorical(a['proc'].astype(str).str[:4]).codes,
    'nsec': a['nsec'].astype(int).values,
    'icu': a['icu'].astype(int).values,
    'yr': a['yr'].astype(int).values,
})
CAT_FULL = ['sex', 'car', 'chap', 'pgrp']
FULL = ['age', 'sex', 'car', 'chap', 'pgrp', 'nsec', 'icu', 'yr', 'te_dx', 'te_proc']
RED = ['age', 'sex', 'chap']
dxc = pd.Categorical(dx).codes
prc = pd.Categorical(a['proc'].astype(str)).codes
for c in ['car', 'chap', 'pgrp']:
    assert X[c].max() < 255, c

Y = {'main': a['D'].values.astype(int),
     'd7': ((a['D'].values == 1) & (a['los'].values <= 7)).astype(int),
     'dt': ((a['D'].values == 1) | (a['cob'].astype(str).values == '31')).astype(int)}
groups = a['CNES'].astype(str).values


def te(codes_tr, y_tr, codes_ap, prior, alpha=20.0):
    K = max(codes_tr.max(), codes_ap.max()) + 1
    s = np.bincount(codes_tr, weights=y_tr, minlength=K); c = np.bincount(codes_tr, minlength=K)
    return ((s + alpha * prior) / (c + alpha))[codes_ap]


def fit_predict(feats, y, tr, ho):
    """Huan luyen tren chi so tr (mau con), du bao cho ho. Ma hoa muc tieu: noi bo 5 nhom cho tap huan luyen."""
    prior = y[tr].mean()
    Xtr = X.iloc[tr].copy(); Xho = X.iloc[ho].copy()
    if 'te_dx' in feats:
        for name, codes in (('te_dx', dxc), ('te_proc', prc)):
            v = np.zeros(len(tr))
            for i_in, i_out in KFold(5, shuffle=True, random_state=1).split(tr):
                v[i_out] = te(codes[tr[i_in]], y[tr[i_in]], codes[tr[i_out]], prior)
            Xtr[name] = v
            Xho[name] = te(codes[tr], y[tr], codes[ho], prior)
    catmask = [f in CAT_FULL for f in feats]
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=200,
                                         categorical_features=catmask, early_stopping=True,
                                         validation_fraction=0.1, n_iter_no_change=20, random_state=0)
    clf.fit(Xtr[feats].values, y[tr])
    return clf.predict_proba(Xho[feats].values)[:, 1], clf.n_iter_


pred = {k: np.zeros(n) for k in ['p_main', 'p_d7', 'p_dt', 'p_red']}
gkf = GroupKFold(n_splits=5)
fold = np.zeros(n, dtype=np.int8)
log = {'iters': {}}
for k, (tr, ho) in enumerate(gkf.split(X, groups=groups)):
    fold[ho] = k
    trs = np.sort(rng.choice(tr, min(NTRAIN, len(tr)), replace=False))
    for name, y, feats in (('p_main', Y['main'], FULL), ('p_d7', Y['d7'], FULL),
                           ('p_dt', Y['dt'], FULL), ('p_red', Y['main'], RED)):
        pred[name][ho], it = fit_predict(feats, y, trs, ho)
        log['iters'][f'{name}_{k}'] = int(it)
    print('fold', k, 'done', flush=True)

out = pd.DataFrame(pred); out['fold'] = fold
out.to_parquet(os.path.join(BASE, 'work', f'pred_{P}.parquet'), index=False)
# hieu chuan tren du lieu giu lai
def calib(y, p):
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(pc / (1 - pc))
    from sklearn.linear_model import LogisticRegression
    sl = LogisticRegression(C=1e6).fit(lp[:, None], y)
    return {'O_over_E': float(y.sum() / p.sum()), 'slope': float(sl.coef_[0, 0]), 'intercept': float(sl.intercept_[0]),
            'auc': float(roc_auc_score(y, p))}

log['calib'] = {nm: calib(Y[o], pred[nm]) for nm, o in (('p_main', 'main'), ('p_d7', 'd7'), ('p_dt', 'dt'), ('p_red', 'main'))}
json.dump(log, open(os.path.join(BASE, 'work', f'risk_log_{P}.json'), 'w'), indent=1)
print(json.dumps(log['calib'], indent=1))
