"""Phan tich bo sung 09/12/2026 (KE_HOACH, muc 'Thay doi', 09/12/2026, R1-R3a, R5-R9).
Dung: python rev.py -> work/results_rev.json (khong ghi de results.json)."""
import os, sys, json
import numpy as np, pandas as pd
from scipy.stats import poisson
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A
from simcore import simex_orderm

W = A.W
rng = np.random.default_rng(2026)
B_BOOT = 500


def parts(g, yrs):
    O1, O2 = g[('O', yrs[0])].values, g[('O', yrs[1])].values
    E1, E2 = g[('E', yrs[0])].values, g[('E', yrs[1])].values
    S1, S2 = g[('S2', yrs[0])].values, g[('S2', yrs[1])].values
    y1, y2 = np.log((O1 + .5) / E1), np.log((O2 + .5) / E2)
    s21, _ = A.sig2(O1, E1, S1); s22, _ = A.sig2(O2, E2, S2)
    return O1 + O2, E1 + E2, S1 + S2, y1, y2, s21, s22


def phi_raw(y1, y2, s21, s22):
    return float(np.mean((y1 - y2) ** 2 - s21 - s22) / 2)


def phi_boot(g, yrs):
    _, _, _, y1, y2, s21, s22 = parts(g, yrs)
    n = len(y1); est = phi_raw(y1, y2, s21, s22)
    bs = [phi_raw(*(a[idx] for a in (y1, y2, s21, s22))) for idx in (rng.integers(0, n, n) for _ in range(B_BOOT))]
    return {'phi_raw': est, 'phi_se_boot': float(np.std(bs, ddof=1)), 'phi_clipped': max(0.0, est)}


def f0_of(y, E):
    big = E >= np.quantile(E, 2 / 3)
    q01, q10 = np.quantile(y[big], [0.01, 0.10])
    return 0.09 / (q10 - q01)


def vo_group(y, v, grp, m):
    th_c, se_c, th_n, se_n, ng = [], [], [], [], []
    for k in sorted(np.unique(grp)):
        s = grp == k
        sx = simex_orderm(y[s], v[s], (m,))[m]
        th_c.append(sx['aug3']); se_c.append(sx['se_aug3']); th_n.append(sx['naive']); se_n.append(sx['se_naive']); ng.append(int(s.sum()))
    Wc, pc = A.wald(th_c, se_c, ng); Wn, pn = A.wald(th_n, se_n, ng)
    return {'theta_corr': th_c, 'se_corr': se_c, 'theta_naive': th_n, 'n': ng, 'W_corr': Wc, 'p_corr': pc, 'W_naive': Wn, 'p_naive': pn}


def tert(x):
    return np.searchsorted(np.quantile(x, [1 / 3, 2 / 3]), x)


if __name__ == '__main__':
    out = {}
    a = pd.read_parquet(os.path.join(W, 'adm_A.parquet'))
    pr = pd.read_parquet(os.path.join(W, 'pred_A.parquet'))
    D = a['D'].values.astype(int); p = pr['p_main'].values
    H = a['CNES'].astype(str).values
    oy = pd.Series(D).groupby([H, a['yr'].values]).sum().unstack()
    ZERO = set(oy.index[(oy == 0).any(axis=1)])
    A.EXCL.clear(); A.EXCL.update(ZERO)

    # ---- tai lap phan tich chinh ----
    g, yrs = A.hosp_table(a, p, D)
    main = A.analyze(g, yrs, 'main', vo=False)
    m = main['m']; th = main['orderm'][m]['aug3']
    out['check_main'] = {'n': main['n_hosp'], 'dea': main['dea'], 'naive10': main['orderm'][m]['naive'], 'simex10': th,
                         'flags': main['flags'], 'phi': main['phi'], 'f0': main['f0']}
    O, E, S, y1, y2, s21, s22 = parts(g, yrs)
    y = main['_y']; yeb = main['_yeb']; hosp = main['_h']
    s2, _ = A.sig2(O, E, S); v = s2 + main['phi'] / 2

    # ---- R5 phi ----
    out['R5_phi'] = {'main': phi_boot(g, yrs)}
    dx = a['dx'].astype(str).values
    groups = {'AMI_I21': lambda s: s == 'I21', 'Stroke_I60_I64': lambda s: np.isin(s, ['I60', 'I61', 'I62', 'I63', 'I64']),
              'Pneumonia_J12_J18': lambda s: np.isin(s, ['J12', 'J13', 'J14', 'J15', 'J16', 'J17', 'J18'])}
    out['R8_delta'] = {}
    for nm, f in groups.items():
        mk = f(dx)
        gc, yc = A.hosp_table(a, p, D, mk); keep = (gc[('n', yc[0])] + gc[('n', yc[1])]) >= 30
        gc = gc[keep]
        out['R5_phi'][nm] = phi_boot(gc, yc)
        rc = A.analyze(gc, yc, nm, full=False)
        gr, _ = A.hosp_table(a, pr['p_red'].values, D, mk); gr = gr.loc[gc.index]
        rr = A.analyze(gr, yc, nm + '_red', m_fixed=rc['m'], full=False)
        out['R8_delta'][nm] = {'m': rc['m'], 'simex_full': rc['orderm'][rc['m']]['aug3'], 'simex_red': rr['orderm'][rc['m']]['aug3'],
                               'delta': abs(rr['orderm'][rc['m']]['aug3'] - rc['orderm'][rc['m']]['aug3']),
                               'noise_shift': rc['orderm'][rc['m']]['aug3'] - rc['orderm'][rc['m']]['naive']}
    out['R8_delta']['main'] = {'delta': abs(json.load(open(os.path.join(W, 'results.json')))['robust_ci']['delta']),
                               'noise_shift': th - main['orderm'][m]['naive']}

    # ---- R6 f0 bootstrap ----
    n = len(y); smed = main['sigma_noise_median']
    fb = []
    for _ in range(B_BOOT):
        idx = rng.integers(0, n, n); fb.append(f0_of(y[idx], E[idx]))
    fb = np.array(fb)
    mrule = lambda f0: 1 + 0.7 / (f0 * smed)
    out['R6_f0'] = {'f0': main['f0'], 'se_boot': float(fb.std(ddof=1)), 'q025': float(np.quantile(fb, .025)), 'q975': float(np.quantile(fb, .975)),
                    'sigma_med_incl_phi': smed, 'sigma_med_excl_phi': main['sigma_median'],
                    'm_rule_point': float(mrule(main['f0'])), 'm_rule_at_q975': float(mrule(np.quantile(fb, .975))),
                    'm_rule_at_q025': float(mrule(np.quantile(fb, .025)))}

    # ---- R7 phieu + hieu qua chat luong ----
    ybar = float(np.log(O.sum() / E.sum()))
    w = 1 / v; yw = (w * y).sum() / w.sum(); Q = float((w * (y - yw) ** 2).sum())
    tau2 = max(0.0, (Q - (n - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    z = (y - ybar) / np.sqrt(v + tau2)
    lam = {k: np.exp(b - yeb) for k, b in {'dea': y.min(), 'naive': main['orderm'][m]['naive'], 'simex': th}.items()}
    out['R7_funnel'] = {'ybar': ybar, 'tau2': tau2, 'flag_1645': int((z > 1.645).sum()), 'flag_309': int((z > 3.09).sum()),
                        'flag_low_1645': int((z < -1.645).sum()),
                        'lambda': {k: {'median': float(np.median(l)), 'p25': float(np.quantile(l, .25)), 'p75': float(np.quantile(l, .75)),
                                       'share_ge_0.8': float((l >= 0.8).mean())} for k, l in lam.items()}}

    # ---- R9 dac diem bien ----
    los = a['los'].values; cob = a['cob'].astype(str).values; car = a['car'].astype(str).values
    hs = pd.DataFrame({'h': H, 'tr': cob == '31', 'c12': cob == '12', 'emer': car != '01', 'los': los, 'age': a['age'].values, 'D': D})
    hs = hs[hs['h'].isin(set(hosp))].groupby('h').agg(tr=('tr', 'mean'), c12=('c12', 'mean'), emer=('emer', 'mean'),
                                                    los_med=('los', 'median'), los_mean=('los', 'mean'), age=('age', 'mean'), mort=('D', 'mean'), n=('D', 'size'))
    hs = hs.loc[hosp]
    order = np.argsort(y)
    def summ(ix):
        s = hs.iloc[ix]
        return {'n_hosp': int(len(ix)), 'transfer_share': float(s['tr'].mean()), 'code12_share': float(s['c12'].mean()),
                'emergency_share': float(s['emer'].mean()), 'los_median': float(s['los_med'].median()), 'age_mean': float(s['age'].mean()),
                'crude_mort': float(s['mort'].mean()), 'admissions_median': float(s['n'].median()), 'smr_median': float(np.exp(np.median(y[ix])))}
    i0 = order[:1]; i1 = order[:int(round(0.01 * n))]; i2 = order[:int(round(0.02 * n))]; rest = order[int(round(0.02 * n)):]
    out['R9_frontier'] = {'frontier': summ(i0), 'bottom1pct': summ(i1), 'bottom2pct': summ(i2), 'rest': summ(rest),
                          'frontier_poisson_p_at_0.27': float(poisson.cdf(O[i0[0]], E[i0[0]] * np.exp(th)))}
    out['emergency_share_admissions'] = float((car != '01').mean())
    out['car_dist'] = pd.Series(car).value_counts(normalize=True).round(4).to_dict()
    out['transfer_share_admissions'] = float((cob == '31').mean())

    # ---- R2 sua nam vien ngan ----
    rk = hs.sort_values(['los_med', 'los_mean']).index.values
    drop = set(rk[:int(round(0.1 * n))])
    medlos_all = pd.Series(los).groupby(H).median()
    q10 = medlos_all.quantile(0.1)
    out['R2_short_los'] = {'old_cut_value': float(q10), 'old_n_at_or_below_cut_in_main': int((hs['los_med'] <= q10).sum()),
                           'n_dropped_new': len(drop)}
    gs = g[~g.index.isin(drop)]
    out['R2_short_los']['res'] = A.strip(A.analyze(gs, yrs, 'excl_short_los_fixed'))

    # ---- R3a so luong-ket qua theo so luot ----
    nadm = (g[('n', yrs[0])] + g[('n', yrs[1])]).values
    out['R3a_vo_by_admissions'] = vo_group(y, v, tert(nadm), m)
    out['R3a_vo_by_E'] = vo_group(y, v, tert(E), m)
    out['R3a_spearman_E_nadm'] = float(pd.Series(E).corr(pd.Series(nadm), method='spearman'))
    np.save(os.path.join(W, 'rev_main_arrays.npy'), np.c_[y, v, E, nadm, yeb])

    # ---- R1 sang loc Poisson ----
    A.EXCL.clear()
    gall, _ = A.hosp_table(a, p, D)
    pv = np.c_[[poisson.cdf(gall[('O', t)].values, 0.25 * gall[('E', t)].values) for t in yrs]].T
    bad = (pv < 0.001).any(axis=1)
    BAD = set(gall.index[bad])
    Eall = (gall[('E', yrs[0])] + gall[('E', yrs[1])]).values
    tE = tert(Eall)
    out['R1_poisson'] = {'n_start': int(len(gall)), 'n_excluded': int(bad.sum()), 'excluded_by_E_tercile': [int((bad & (tE == k)).sum()) for k in range(3)],
                         'overlap_zero_death': int(len(BAD & ZERO)), 'zero_death_kept': int(len(ZERO - BAD)),
                         'main_hosp_excluded': int(len(BAD - ZERO)),
                         'zero_death_by_E_tercile': [int((gall.index.isin(ZERO) & (tE == k)).sum()) for k in range(3)]}
    A.EXCL.update(BAD)
    g1, _ = A.hosp_table(a, p, D)
    r1 = A.analyze(g1, yrs, 'poisson_screen')
    out['R1_poisson']['res'] = A.strip(r1)
    json.dump(out, open(os.path.join(W, 'results_rev.json'), 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != 'R2_short_los'}, indent=1, default=float)[:6000])
