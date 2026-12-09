"""Phan tich cap benh vien (KE_HOACH muc 5, 7, 8). Dung: python analysis.py -> work/results.json"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simcore import simex_orderm, orderm_emp, eb_shrink
from npmle_k import npmle, theta_m_discrete

BASE = os.environ.get('K3M_DATA', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = os.path.join(BASE, 'work')
rng = np.random.default_rng(42)
EXTRA_M = (2, 3, 5)
EXCL = set()   # benh vien khong ghi nhan tu vong trong it nhat mot nam (quy tac chat luong du lieu)


def hosp_table(a, p, D, mask=None):
    d = pd.DataFrame({'h': a['CNES'].astype(str).values, 'yr': a['yr'].values, 'D': D, 'p': p, 'p2': p ** 2})
    if mask is not None: d = d[mask]
    g = d.groupby(['h', 'yr']).agg(O=('D', 'sum'), E=('p', 'sum'), S2=('p2', 'sum'), n=('D', 'size')).unstack('yr')
    g = g.dropna()
    g = g[~g.index.isin(EXCL)]
    yrs = sorted(d['yr'].unique())
    return g, yrs


def sig2(O, E, S2):
    raw = 1 / (O + .5) - S2 / E ** 2
    floor = 0.1 / (O + .5)
    return np.maximum(raw, floor), int((raw < floor).sum())


def choose_m(f0, smed):
    m = 2
    while (m) * f0 * smed <= 0.7: m += 1   # (m+1-1) f0 s <= 0.7 -> m+1 hop le
    return min(max(m, 2), 10)   # tran m <= 10: vung da kiem chung trong mo phong


def se0_subsample(y, B=1000):
    n = len(y); b = int(n ** 0.7)
    mins = np.array([y[rng.choice(n, b, replace=False)].min() for _ in range(B)])
    return float(mins.std(ddof=1) * b / n)


def wald(th, se, ng):
    th, V = np.array(th), np.array(se) ** 2 * np.array(ng)
    wts = np.array(ng) / V
    tb = (wts * th).sum() / wts.sum()
    Wst = float((np.array(ng) * (th - tb) ** 2 / V).sum())
    return Wst, float(chi2.sf(Wst, len(th) - 1))


def analyze(g, yrs, label, m_fixed=None, full=True, vo=True):
    O1, O2 = g[('O', yrs[0])].values, g[('O', yrs[1])].values
    E1, E2 = g[('E', yrs[0])].values, g[('E', yrs[1])].values
    S1, S2_ = g[('S2', yrs[0])].values, g[('S2', yrs[1])].values
    y1, y2 = np.log((O1 + .5) / E1), np.log((O2 + .5) / E2)
    s21, _ = sig2(O1, E1, S1); s22, _ = sig2(O2, E2, S2_)
    phi = max(0.0, float(np.mean((y1 - y2) ** 2 - s21 - s22) / 2))
    O, E, S = O1 + O2, E1 + E2, S1 + S2_
    y = np.log((O + .5) / E)
    s2, nfloor = sig2(O, E, S)
    v = s2 + phi / 2
    n = len(y)
    big = E >= np.quantile(E, 2 / 3)
    q01, q10 = np.quantile(y[big], [0.01, 0.10])
    f0 = 0.09 / (q10 - q01)
    smed = float(np.median(np.sqrt(v)))
    m = m_fixed or choose_m(f0, smed)
    ms = sorted(set((m,) + EXTRA_M))
    sx = simex_orderm(y, v, ms)
    r = {'label': label, 'n_hosp': n, 'n_pat': int(g[('n', yrs[0])].sum() + g[('n', yrs[1])].sum()),
         'deaths': int(O.sum()), 'E_median': float(np.median(E)), 'E_p10': float(np.quantile(E, .1)),
         'O_over_E_total': float(O.sum() / E.sum()),
         'sigma_median': float(np.median(np.sqrt(s2))), 'sigma_p10': float(np.quantile(np.sqrt(s2), .1)),
         'sigma_p90': float(np.quantile(np.sqrt(s2), .9)), 'n_sigma_floor': nfloor,
         'phi': phi, 'f0': float(f0), 'sigma_noise_median': smed, 'rule_value': float((m - 1) * f0 * smed), 'm': m,
         'dea': float(y.min())}
    r['orderm'] = {int(k): {kk: float(vv) for kk, vv in sx[k].items()} for k in ms}
    if not full: return r
    se0 = se0_subsample(y)
    r['SE0'] = se0; r['Rn'] = float(np.quantile(np.sqrt(v), .9) * np.sqrt(2 * np.log(n)) / se0)
    yeb = eb_shrink(y, v)
    r['eb'] = {int(k): float(orderm_emp(yeb, k)) for k in ms}
    tg, wg = npmle(O, E, phi=phi / 2)
    r['npmle'] = {int(k): float(theta_m_discrete(tg, wg, k)) for k in ms}
    # khung phat hien benh vien xac dinh bien DEA
    i0 = int(np.argmin(y))
    r['dea_hosp_E_tercile'] = int(np.searchsorted(np.quantile(E, [1 / 3, 2 / 3]), E[i0]))
    r['dea_hosp_E'] = float(E[i0]); r['dea_hosp_O'] = int(O[i0])
    # gan co
    bench = {'dea': y.min(), 'naive': sx[m]['naive'], 'simex': sx[m]['aug3'], 'eb': r['eb'][m], 'npmle': r['npmle'][m]}
    z = {k: (y - b) / np.sqrt(v) for k, b in bench.items()}
    r['flags'] = {k: int((zz > 1.645).sum()) for k, zz in z.items()}
    r['flags_m3'] = {'naive': int(((y - sx[3]['naive']) / np.sqrt(v) > 1.645).sum()),
                     'simex': int(((y - sx[3]['aug3']) / np.sqrt(v) > 1.645).sum())}
    qr = np.searchsorted(np.quantile(y, [.25, .5, .75]), y)
    qe = np.searchsorted(np.quantile(yeb, [.25, .5, .75]), yeb)
    r['quartile_change'] = int((qr != qe).sum())
    r['_y'], r['_yeb'], r['_E'], r['_h'] = y, yeb, E, g.index.values
    if vo:
        r['vo'] = volume_outcome(y, v, E, m)
    return r


def volume_outcome(y, v, E, m):
    cut = np.quantile(E, [1 / 3, 2 / 3]); grp = np.searchsorted(cut, E)
    th_c, se_c, th_n, se_n, ng = [], [], [], [], []
    for k in range(3):
        s = grp == k
        sx = simex_orderm(y[s], v[s], (m,))[m]
        th_c.append(sx['aug3']); se_c.append(sx['se_aug3']); th_n.append(sx['naive']); se_n.append(sx['se_naive']); ng.append(int(s.sum()))
    Wc, pc = wald(th_c, se_c, ng); Wn, pn = wald(th_n, se_n, ng)
    return {'theta_corr': th_c, 'se_corr': se_c, 'theta_naive': th_n, 'se_naive': se_n, 'n': ng,
            'W_corr': Wc, 'p_corr': pc, 'W_naive': Wn, 'p_naive': pn}


def strip(r):
    return {k: v for k, v in r.items() if not k.startswith('_')}


if __name__ == '__main__':
    res = {}
    a = pd.read_parquet(os.path.join(W, 'adm_A.parquet'))
    pr = pd.read_parquet(os.path.join(W, 'pred_A.parquet'))
    D = a['D'].values.astype(int)
    oy = pd.Series(D).groupby([a['CNES'].astype(str).values, a['yr'].values]).sum().unstack()
    ZERO_A = set(oy.index[(oy == 0).any(axis=1)])
    res['excluded_zero_death_hosp'] = len(ZERO_A)
    EXCL.update(ZERO_A)
    los = a['los'].values; cob = a['cob'].astype(str).values; dx = a['dx'].astype(str).values
    g, yrs = hosp_table(a, pr['p_main'].values, D)
    main = analyze(g, yrs, 'main')
    res['main'] = strip(main)
    m = main['m']; th = main['orderm'][m]['aug3']; se = main['orderm'][m]['se_aug3']
    # case-mix delta: mo hinh rut gon
    gr, _ = hosp_table(a, pr['p_red'].values, D)
    red = analyze(gr, yrs, 'reduced', m_fixed=m, full=False)
    delta = abs(red['orderm'][m]['aug3'] - th)
    res['reduced'] = strip(red)
    res['robust_ci'] = {'delta': delta, 'ci': [th - 1.96 * se, th + 1.96 * se], 'ci_robust': [th - 1.96 * se, th + 1.96 * se + delta]}
    # hieu chuan nhom gan bien (thap phan vi thap nhat log-SMR EB)
    near = set(main['_h'][main['_yeb'] <= np.quantile(main['_yeb'], 0.1)])
    mk = a['CNES'].astype(str).isin(near).values
    p = pr['p_main'].values
    pc = np.clip(p[mk], 1e-6, 1 - 1e-6)
    lp = np.log(pc / (1 - pc))
    sl = LogisticRegression(C=1e6).fit(lp[:, None], D[mk])
    res['calib_near'] = {'n_hosp': len(near), 'auc': float(roc_auc_score(D[mk], p[mk])), 'slope': float(sl.coef_[0, 0]),
                         'O_over_E': float(D[mk].sum() / p[mk].sum())}
    res['calib_all'] = json.load(open(os.path.join(W, 'risk_log_A.json')))['calib']
    # nhom benh
    groups = {'AMI_I21': lambda s: s == 'I21', 'Stroke_I60_I64': lambda s: np.isin(s, ['I60', 'I61', 'I62', 'I63', 'I64']),
              'Pneumonia_J12_J18': lambda s: np.isin(s, ['J12', 'J13', 'J14', 'J15', 'J16', 'J17', 'J18'])}
    res['conditions'] = {}
    for nm, f in groups.items():
        mk = f(dx)
        gc, yc = hosp_table(a, p, D, mk)
        gc = gc[(gc[('n', yc[0])] + gc[('n', yc[1])]) >= 30]
        res['conditions'][nm] = strip(analyze(gc, yc, nm))
    # do nhay
    sens = {}
    gs, ys = hosp_table(a, pr['p_d7'].values, ((D == 1) & (los <= 7)).astype(int)); sens['death7'] = strip(analyze(gs, ys, 'death7'))
    mk = cob != '31'
    gs, ys = hosp_table(a, p, D, mk); sens['excl_transfer_out'] = strip(analyze(gs, ys, 'excl_transfer_out'))
    gs, ys = hosp_table(a, pr['p_dt'].values, ((D == 1) | (cob == '31')).astype(int)); sens['transfer_as_death'] = strip(analyze(gs, ys, 'transfer_as_death'))
    mk = a['car'].astype(str).values != '01'
    gs, ys = hosp_table(a, p, D, mk); gs = gs[(gs[('n', ys[0])] >= 50) & (gs[('n', ys[1])] >= 50)]
    sens['emergency'] = strip(analyze(gs, ys, 'emergency'))
    medlos = pd.Series(los).groupby(a['CNES'].astype(str).values).median()
    keep = set(medlos.index[medlos > medlos.quantile(0.1)])
    gs = g[g.index.isin(keep)]; sens['excl_short_los'] = strip(analyze(gs, yrs, 'excl_short_los'))
    EXCL.clear()
    gs, ys = hosp_table(a, p, D); sens['include_zero_death_hosp'] = strip(analyze(gs, ys, 'include_zero_death_hosp'))
    EXCL.update(ZERO_A)
    if os.path.exists(os.path.join(W, 'pred_B.parquet')):
        b = pd.read_parquet(os.path.join(W, 'adm_B.parquet')); pb = pd.read_parquet(os.path.join(W, 'pred_B.parquet'))
        Db = b['D'].values.astype(int)
        oyb = pd.Series(Db).groupby([b['CNES'].astype(str).values, b['yr'].values]).sum().unstack()
        EXCL.clear(); EXCL.update(oyb.index[(oyb == 0).any(axis=1)])
        res['excluded_zero_death_hosp_B'] = len(EXCL)
        gb, yb = hosp_table(b, pb['p_main'].values, Db)
        sens['period_2022_2023'] = strip(analyze(gb, yb, '2022-2023'))
        res['calib_B'] = json.load(open(os.path.join(W, 'risk_log_B.json')))['calib']
    res['sens'] = sens
    pd.DataFrame({'CNES': main['_h'], 'y': main['_y'], 'yeb': main['_yeb'], 'E': main['_E']}).to_parquet(os.path.join(W, 'hosp_main.parquet'))
    json.dump(res, open(os.path.join(W, 'results.json'), 'w'), indent=1, default=float)
    print(json.dumps(res['main'], indent=1, default=float))
