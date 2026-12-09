"""Phan tich bo sung (2) (KE_HOACH_PHAN_TICH.md, muc 09/12/2026, R12-R16).
Dung: python rev2.py prep | r12 | r13 | r14 | r15 | r16  -> work/rev2_<muc>.json
Khong ghi de results.json / results_rev.json."""
import os, sys, json, time
import numpy as np, pandas as pd, multiprocessing as mp
from scipy.stats import poisson
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A
from simcore import simex_orderm, eb_shrink, orderm_emp
from npmle_k import npmle, theta_m_discrete

W = A.W
NPZ = os.environ.get('REV2_NPZ', os.path.join(W, 'rev2_arrays.npz'))
SUF = os.environ.get('REV2_SUF', '')
NAMES = ['main', 'AMI_I21', 'Stroke_I60_I64', 'Pneumonia_J12_J18']
NPROC = 10


# ------------------------------------------------------------------ du lieu
def prep():
    a = pd.read_parquet(os.path.join(W, 'adm_A.parquet'), columns=['CNES', 'yr', 'D', 'dx'])
    p = pd.read_parquet(os.path.join(W, 'pred_A.parquet'))['p_main'].values
    D = a['D'].values.astype(int); H = a['CNES'].astype(str).values
    oy = pd.Series(D).groupby([H, a['yr'].values]).sum().unstack()
    A.EXCL.clear(); A.EXCL.update(oy.index[(oy == 0).any(axis=1)])
    dx = a['dx'].astype(str).values
    masks = {'main': None, 'AMI_I21': dx == 'I21', 'Stroke_I60_I64': np.isin(dx, ['I60', 'I61', 'I62', 'I63', 'I64']),
             'Pneumonia_J12_J18': np.isin(dx, ['J12', 'J13', 'J14', 'J15', 'J16', 'J17', 'J18'])}
    res = json.load(open(os.path.join(W, 'results.json')))
    out = {}
    yrv = a['yr'].values
    for nm, mk in masks.items():
        g, yrs = A.hosp_table(a, p, D, mk)
        if mk is not None:
            g = g[(g[('n', yrs[0])] + g[('n', yrs[1])]) >= 30]
        for k in ('O', 'E', 'S2'):
            out[f'{nm}__{k}1'] = g[(k, yrs[0])].values.astype(float)
            out[f'{nm}__{k}2'] = g[(k, yrs[1])].values.astype(float)
        out[f'{nm}__m'] = np.array([res['main']['m'] if nm == 'main' else res['conditions'][nm]['m']])
        # du lieu cap benh nhan cho null Bernoulli (R12)
        sel = np.isin(H, g.index.values) if mk is None else (mk & np.isin(H, g.index.values))
        code = pd.Index(g.index.values).get_indexer(H[sel])
        out[f'{nm}__ph'] = code.astype(np.int32)
        out[f'{nm}__py'] = (yrv[sel] == yrs[1]).astype(np.int8)
        out[f'{nm}__pp'] = p[sel].astype(np.float64)
    np.savez_compressed(NPZ, **out)
    print({nm: int(len(out[f'{nm}__O1'])) for nm in NAMES})


def load(nm):
    Z = np.load(NPZ)
    d = {k.split('__')[1]: Z[k] for k in Z.files if k.startswith(nm + '__')}
    d['m'] = int(os.environ.get('REV2_M', d['m'][0]))
    return d


# ------------------------------------------------------------------ cong cu
def sig2(O, E, S):
    return A.sig2(O, E, S)[0]


def var_exact(mu, fac):
    """Var[log(Y+1/2)], Y ~ Poisson(mu), tinh dung bang tong ham khoi, nhan he so Bernoulli."""
    out = np.empty(len(mu))
    for i, (m_, f) in enumerate(zip(mu, fac)):
        sd = np.sqrt(m_)
        k = np.arange(int(max(0, m_ - 12 * sd - 5)), int(m_ + 12 * sd + 25) + 1)
        pm = poisson.pmf(k, m_); pm /= pm.sum()
        l = np.log(k + .5); e = (pm * l).sum()
        out[i] = (pm * (l - e) ** 2).sum() * max(f, 0.05)
    return out


def rule(f0, smed):
    """Quy tac chon m va co so (muc 5 cua bai)."""
    pr = f0 * smed
    if pr <= 0.04:
        m = 2
        while m < 10 and m * pr <= 0.35: m += 1
        return m, 'aug3'
    m = 2
    while m < 3 and m * pr <= 1.4: m += 1
    return m, 'aug4'


def variances(O1, O2, E1, E2, S1, S2, mode):
    O, E, S = O1 + O2, E1 + E2, S1 + S2
    y = np.log((O + .5) / E)
    if mode == 'delta':
        return sig2(O1, E1, S1), sig2(O2, E2, S2), sig2(O, E, S)
    r = np.exp(eb_shrink(y, sig2(O, E, S)))
    return (var_exact(E1 * r, 1 - r * S1 / E1), var_exact(E2 * r, 1 - r * S2 / E2), var_exact(E * r, 1 - r * S / E))


def pipeline(O1, O2, E1, E2, S1, S2, m, mode='delta', want_npmle=False, ms_extra=()):
    y1, y2 = np.log((O1 + .5) / E1), np.log((O2 + .5) / E2)
    O, E = O1 + O2, E1 + E2
    y = np.log((O + .5) / E)
    s21, s22, s2 = variances(O1, O2, E1, E2, S1, S2, mode)
    phr = float(np.mean((y1 - y2) ** 2 - s21 - s22) / 2); phi = max(0.0, phr)
    v = s2 + phi / 2
    big = E >= np.quantile(E, 2 / 3)
    q01, q10 = np.quantile(y[big], [0.01, 0.10])
    f0 = 0.09 / (q10 - q01); smed = float(np.median(np.sqrt(v)))
    mr, basis = rule(f0, smed)
    ms = sorted(set((m, mr) + tuple(ms_extra)))
    sx = simex_orderm(y, v, ms)
    r = {'phi_raw': phr, 'phi': phi, 'f0': float(f0), 'smed': smed, 'prod': float(f0 * smed), 'm_rule': mr, 'basis_rule': basis,
         'naive': sx[m]['naive'], 'aug3': sx[m]['aug3'], 'se3': sx[m]['se_aug3'], 'aug4': sx[m]['aug4'], 'se4': sx[m]['se_aug4'],
         'rule_est': sx[mr][basis], 'rule_se': sx[mr]['se_' + basis]}
    for k in ms_extra:
        r[f'aug3_m{k}'] = sx[k]['aug3']; r[f'naive_m{k}'] = sx[k]['naive']
    if want_npmle:
        tg, wg = npmle(O, E, phi=phi / 2)
        r['npmle'] = theta_m_discrete(tg, wg, m)
        r['_G'] = (tg, wg)
    return r


def draw_two_years(tg, wg, E1, E2, phi, rng):
    th = rng.choice(tg, size=len(E1), p=wg)
    e1 = rng.normal(0, np.sqrt(phi), len(E1)) if phi > 0 else 0.0
    e2 = rng.normal(0, np.sqrt(phi), len(E1)) if phi > 0 else 0.0
    return rng.poisson(E1 * np.exp(th + e1)).astype(float), rng.poisson(E2 * np.exp(th + e2)).astype(float)


def draw_pooled(tg, wg, E, phi2, rng):
    th = rng.choice(tg, size=len(E), p=wg)
    e = rng.normal(0, np.sqrt(phi2), len(E)) if phi2 > 0 else 0.0
    return rng.poisson(E * np.exp(th + e)).astype(float)


def fitG(nm):
    d = load(nm)
    r = pipeline(d['O1'], d['O2'], d['E1'], d['E2'], d['S21'], d['S22'], d['m'], want_npmle=True)
    return d, r


# ------------------------------------------------------------------ R12
def r12():
    out = {}
    rng = np.random.default_rng(1212)
    for nm in NAMES:
        d = load(nm); m = d['m']
        args = (d['O1'], d['O2'], d['E1'], d['E2'], d['S21'], d['S22'], m)
        rd = pipeline(*args, mode='delta', want_npmle=True)
        re_ = pipeline(*args, mode='exact', want_npmle=True)
        res = {}
        for k, r in (('delta', rd), ('exact', re_)):
            res[k] = {kk: vv for kk, vv in r.items() if not kk.startswith('_')}
            res[k]['npmle_minus_aug3_over_se'] = (r['npmle'] - r['aug3']) / r['se3']
        # null cap benh nhan: Bernoulli tung ca, SMR co dinh = EB (delta), khong qua phan tan
        O, E, S = d['O1'] + d['O2'], d['E1'] + d['E2'], d['S21'] + d['S22']
        smr = np.exp(eb_shrink(np.log((O + .5) / E), 1 / (O + .5)))
        ph, py, pp = d['ph'], d['py'], d['pp']
        pr = np.clip(pp * smr[ph], 0, 1)
        nh = len(O); B = 30 if nm == 'main' else 100
        nd, nx = [], []
        for _ in range(B):
            dd = (rng.random(len(pr)) < pr).astype(float)
            O1s = np.bincount(ph[py == 0], weights=dd[py == 0], minlength=nh)
            O2s = np.bincount(ph[py == 1], weights=dd[py == 1], minlength=nh)
            for mode, acc in (('delta', nd), ('exact', nx)):
                y1, y2 = np.log((O1s + .5) / d['E1']), np.log((O2s + .5) / d['E2'])
                s21, s22, _ = variances(O1s, O2s, d['E1'], d['E2'], d['S21'], d['S22'], mode)
                acc.append(float(np.mean((y1 - y2) ** 2 - s21 - s22) / 2))
        res['null'] = {'B': B, 'delta_mean': float(np.mean(nd)), 'delta_sd': float(np.std(nd)),
                       'exact_mean': float(np.mean(nx)), 'exact_sd': float(np.std(nx))}
        out[nm] = res
        print(nm, json.dumps(res, default=float)[:900], flush=True)
    json.dump(out, open(os.path.join(W, 'rev2_r12.json'), 'w'), indent=1, default=float)


# ------------------------------------------------------------------ R13
def _boot_one(task):
    tg, wg, E, phi2, m, seed = task
    rng = np.random.default_rng(seed)
    Os = draw_pooled(tg, wg, E, phi2, rng)
    t2, w2 = npmle(Os, E, phi=phi2)
    return theta_m_discrete(t2, w2, m), theta_m_discrete(t2, w2, 3)


def r13(B=200):
    names = sys.argv[2].split(',') if len(sys.argv) > 2 else NAMES
    out = {}
    with mp.get_context('fork').Pool(NPROC) as pool:
        for j, nm in enumerate(names):
            d, r = fitG(nm); tg, wg = r['_G']; m = d['m']
            E = d['E1'] + d['E2']; phi2 = r['phi'] / 2
            t0 = time.time()
            bs = np.array(pool.map(_boot_one, [(tg, wg, E, phi2, m, 13000 + 1000 * j + b) for b in range(B)]))
            tm, t3 = theta_m_discrete(tg, wg, m), theta_m_discrete(tg, wg, 3)
            out[nm] = {'m': m, 'npmle': r['npmle'], 'theta_m_G': tm, 'phi_used': phi2, 'B': B,
                       'se_boot': float(bs[:, 0].std(ddof=1)), 'bias_boot': float(bs[:, 0].mean() - tm),
                       'q025': float(np.quantile(bs[:, 0], .025)), 'q975': float(np.quantile(bs[:, 0], .975)),
                       'pct_ci': [float(2 * tm - np.quantile(bs[:, 0], .975)), float(2 * tm - np.quantile(bs[:, 0], .025))],
                       'm3': {'theta': t3, 'se_boot': float(bs[:, 1].std(ddof=1)), 'bias_boot': float(bs[:, 1].mean() - t3)},
                       'simex_aug3': r['aug3'], 'simex_se3': r['se3'], 'secs': time.time() - t0}
            print(nm, json.dumps(out[nm], default=float), flush=True)
    json.dump(out, open(os.path.join(W, f'rev2_r13{SUF}.json'), 'w'), indent=1, default=float)


# ------------------------------------------------------------------ R14
G14 = {}


def theta_m_smooth(tg, wg, h, m):
    """theta_m cua G_hat lam tron N(0,h^2): lo + tich phan (1-G)^m."""
    from scipy.special import ndtr
    t = np.linspace(tg.min() - 8 * h, tg.max() + 8 * h, 6000)
    G = (wg[None, :] * ndtr((t[:, None] - tg[None, :]) / h)).sum(axis=1)
    g = (1 - G) ** m
    return float(t[0] + (g.sum() - 0.5 * (g[0] + g[-1])) * (t[1] - t[0]))


def _cal_one(task):
    seed, nested, h = task
    d, tg, wg, phi, m = G14['d'], G14['tg'], G14['wg'], G14['phi'], G14['m']
    rng = np.random.default_rng(seed)
    nh = len(d['E1'])
    th = rng.choice(tg, size=nh, p=wg) + (rng.normal(0, h, nh) if h > 0 else 0.0)
    eps = rng.normal(0, np.sqrt(phi), (2, nh)) if phi > 0 else np.zeros((2, nh))
    ph, py, pp = d['ph'], d['py'], d['pp']
    pr = np.clip(pp * np.exp(th[ph] + eps[py, ph]), 0, 1)
    dd = (rng.random(len(pr)) < pr).astype(float)
    O1 = np.bincount(ph[py == 0], weights=dd[py == 0], minlength=nh)
    O2 = np.bincount(ph[py == 1], weights=dd[py == 1], minlength=nh)
    r = pipeline(O1, O2, d['E1'], d['E2'], d['S21'], d['S22'], m, mode='delta', want_npmle=True)
    rx = pipeline(O1, O2, d['E1'], d['E2'], d['S21'], d['S22'], m, mode='exact')
    o = {k: v for k, v in r.items() if not k.startswith('_')}
    o.update({'x_' + k: rx[k] for k in ('phi_raw', 'aug3', 'se3', 'aug4', 'se4', 'naive')})
    if nested:
        tgs, wgs = r['_G']; E = d['E1'] + d['E2']
        bs = []
        for b in range(nested):
            Os = draw_pooled(tgs, wgs, E, r['phi'] / 2, rng)
            t2, w2 = npmle(Os, E, phi=r['phi'] / 2)
            bs.append(theta_m_discrete(t2, w2, m))
        o['npmle_se_nested'] = float(np.std(bs, ddof=1))
        o['npmle_bias_nested'] = float(np.mean(bs) - theta_m_discrete(tgs, wgs, m))
    return o


def r14(R=int(os.environ.get('REV2_R', 200)), NEST=int(os.environ.get('REV2_NEST', 40)), NB=50,
        HS=tuple(float(x) for x in os.environ.get('REV2_HS', '0,0.05,0.1').split(','))):
    r13o = json.load(open(os.path.join(W, os.environ.get('REV2_R13', 'rev2_r13.json'))))
    names = sys.argv[2].split(',') if len(sys.argv) > 2 else NAMES
    fn = os.path.join(W, f'rev2_r14{SUF}.json')
    out = json.load(open(fn)) if os.path.exists(fn) else {}
    for j, nm in enumerate(names):
        d, r = fitG(nm); tg, wg = r['_G']; m = d['m']
        G14.update({'d': d, 'tg': tg, 'wg': wg, 'phi': r['phi'], 'm': m})
        out[nm] = {}
        for hi, h in enumerate(HS):
            tm = theta_m_discrete(tg, wg, m) if h == 0 else theta_m_smooth(tg, wg, h, m)
            tasks = [(14000 + 1000 * j + 300 * hi + i, NB if (h == 0 and i < NEST) else 0, h) for i in range(R)]
            t0 = time.time()
            with mp.get_context('fork').Pool(NPROC) as pool:
                res = pool.map(_cal_one, tasks, chunksize=1)
            df = pd.DataFrame(res)
            seb = r13o[nm]['se_boot']
            cov = lambda est, se: float((np.abs(df[est] - tm) <= 1.96 * (df[se] if isinstance(se, str) else se)).mean())
            o = {'m': m, 'h': h, 'truth': tm, 'R': R, 'phi_true': r['phi'], 'secs': time.time() - t0,
                 'phi_raw_mean': float(df['phi_raw'].mean()), 'x_phi_raw_mean': float(df['x_phi_raw'].mean()),
                 'phi_mean': float(df['phi'].mean()),
                 'prod_mean': float(df['prod'].mean()), 'm_rule_dist': {str(k): int(v) for k, v in df['m_rule'].value_counts().items()},
                 'basis_rule_dist': df['basis_rule'].value_counts().to_dict()}
            for est, se in (('naive', None), ('aug3', 'se3'), ('aug4', 'se4'), ('x_aug3', 'x_se3'), ('x_aug4', 'x_se4'), ('npmle', None)):
                o[est] = {'bias': float(df[est].mean() - tm), 'sd': float(df[est].std(ddof=1)),
                          'rmse': float(np.sqrt(((df[est] - tm) ** 2).mean()))}
                if se: o[est].update({'mean_se': float(df[se].mean()), 'cover': cov(est, se)})
            o['npmle']['cover_seR13'] = cov('npmle', seb); o['npmle']['se_R13'] = seb
            if h == 0 and NEST > 0:
                nd = df.iloc[:NEST]
                o['npmle']['nested'] = {'n': NEST, 'B': NB, 'mean_se': float(nd['npmle_se_nested'].mean()),
                                        'cover': float((np.abs(nd['npmle'] - tm) <= 1.96 * nd['npmle_se_nested']).mean()),
                                        'cover_biascorr': float((np.abs(nd['npmle'] - nd['npmle_bias_nested'] - tm) <= 1.96 * nd['npmle_se_nested']).mean())}
            trule = df['m_rule'].map(lambda k: theta_m_discrete(tg, wg, int(k)) if h == 0 else theta_m_smooth(tg, wg, h, int(k)))
            o['rule_cover'] = float((np.abs(df['rule_est'] - trule) <= 1.96 * df['rule_se']).mean())
            out[nm][f'h{h}'] = o
            print(nm, json.dumps(o, default=float), flush=True)
            json.dump(out, open(fn, 'w'), indent=1, default=float)


# ------------------------------------------------------------------ R15
def _pb_one(task):
    d, m, seed = task
    rng = np.random.default_rng(seed)
    n = len(d['E1']); idx = rng.integers(0, n, n)
    r = pipeline(*(d[k][idx] for k in ('O1', 'O2', 'E1', 'E2', 'S21', 'S22')), m)
    return {k: v for k, v in r.items() if not k.startswith('_')}


def r15(B=500):
    out = {}
    with mp.get_context('fork').Pool(NPROC) as pool:
        for j, nm in enumerate(NAMES):
            d = load(nm); m = d['m']
            r0 = pipeline(d['O1'], d['O2'], d['E1'], d['E2'], d['S21'], d['S22'], m)
            df = pd.DataFrame(pool.map(_pb_one, [(d, m, 15000 + 1000 * j + b) for b in range(B)]))
            out[nm] = {'m_paper': m, 'point': {k: v for k, v in r0.items()}, 'B': B,
                       'sd_aug3_fixed_m': float(df['aug3'].std(ddof=1)), 'if_se3': r0['se3'],
                       'sd_rule_est': float(df['rule_est'].std(ddof=1)), 'mean_rule_se': float(df['rule_se'].mean()),
                       'm_rule_dist': df['m_rule'].value_counts().sort_index().to_dict(),
                       'basis_rule_dist': df['basis_rule'].value_counts().to_dict(),
                       'phi_sd': float(df['phi'].std(ddof=1)), 'phi_zero_share': float((df['phi'] == 0).mean()),
                       'prod_q': [float(x) for x in np.quantile(df['prod'], [.025, .5, .975])],
                       'rule_est_q': [float(x) for x in np.quantile(df['rule_est'], [.025, .5, .975])]}
            print(nm, json.dumps(out[nm], default=float), flush=True)
    json.dump(out, open(os.path.join(W, 'rev2_r15.json'), 'w'), indent=1, default=float)


# ------------------------------------------------------------------ R16
def r16():
    d = load('main'); m = d['m']
    O, E, S = d['O1'] + d['O2'], d['E1'] + d['E2'], d['S21'] + d['S22']
    r = pipeline(d['O1'], d['O2'], d['E1'], d['E2'], d['S21'], d['S22'], m, want_npmle=True, ms_extra=(2, 3))
    y = np.log((O + .5) / E); s2 = sig2(O, E, S); v = s2 + r['phi'] / 2
    ybar = float(np.log(O.sum() / E.sum()))

    def dl(yy, vv):
        w = 1 / vv; yw = (w * yy).sum() / w.sum(); Q = float((w * (yy - yw) ** 2).sum())
        return max(0.0, (Q - (len(yy) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    lo, hi = np.quantile(y, [.025, .975])
    t_full, t_win = dl(y, v), dl(np.clip(y, lo, hi), v)
    out = {'ybar': ybar, 'tau2_full': t_full, 'tau2_winsor': t_win}
    for k, vv in (('full', v + t_full), ('winsor', v + t_win), ('poisson_only', s2)):
        z = (y - ybar) / np.sqrt(vv)
        out['flags_' + k] = {'hi_1645': int((z > 1.645).sum()), 'hi_309': int((z > 3.09).sum()), 'lo_1645': int((z < -1.645).sum())}
    yeb = eb_shrink(y, v)
    bench = {'dea': y.min(), 'naive_m10': r['naive'], 'simex_m10': r['aug3'], 'simex_m3': r['aug3_m3'], 'simex_m2': r['aug3_m2'],
             'npmle_m10': r['npmle']}
    out['lambda'] = {k: {'bench': float(b), 'smr': float(np.exp(b)), 'median': float(np.median(np.exp(b - yeb))),
                         'p25': float(np.quantile(np.exp(b - yeb), .25)), 'p75': float(np.quantile(np.exp(b - yeb), .75)),
                         'share_ge_0.8': float((np.exp(b - yeb) >= 0.8).mean())} for k, b in bench.items()}
    json.dump(out, open(os.path.join(W, 'rev2_r16.json'), 'w'), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    {'prep': prep, 'r12': r12, 'r13': r13, 'r14': r14, 'r15': r15, 'r16': r16}[sys.argv[1]]()
