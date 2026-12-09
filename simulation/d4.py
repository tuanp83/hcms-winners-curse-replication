"""Design D4: NPMLE competitor, overdispersion, hidden case-mix.

Usage: python3 d4.py <part> <R> <seed>
  part = npmle : D1 cells (n=2000), SIMEX vs Kiefer-Wolfowitz NPMLE plug-in
  part = od    : overdispersion (hospital-year log-normal shock), two years of data
  part = cm    : unobserved case-mix concentrated among the truly best hospitals
"""
import sys, json, time
import numpy as np
from scipy.special import gammaln
from scipy.optimize import minimize
from simcore import simex_orderm, orderm_emp, theta_true, draw_U


def npmle(O, E, phi=0.0, K=200):
    """Kiefer-Wolfowitz NPMLE of the latent log-SMR distribution G with a
    Poisson likelihood O_i ~ Poisson(E_i exp(theta_i)), theta_i ~ G, on a fixed
    grid. With phi > 0 the likelihood is Poisson-lognormal (hospital-year shock
    with log-variance phi), integrated by Gauss-Hermite quadrature.
    Solved as min -mean log(Lw) + sum(w), w >= 0 (optimum has sum w = 1),
    by 300 EM steps followed by L-BFGS-B, which reaches a higher likelihood than
    20,000 EM steps."""
    y = np.log((O + 0.5) / E)
    t = np.linspace(y.min(), y.max(), K)
    if phi > 0:
        x, wq = np.polynomial.hermite_e.hermegauss(12)
        wq = wq / wq.sum()
        L = np.zeros((len(O), K))
        for xq, wqq in zip(x, wq):
            lam = E[:, None] * np.exp(t[None, :] + np.sqrt(phi) * xq)
            L += wqq * np.exp(O[:, None] * np.log(lam) - lam - gammaln(O + 1)[:, None])
    else:
        lam = E[:, None] * np.exp(t)[None, :]
        L = np.exp(O[:, None] * np.log(lam) - lam - gammaln(O + 1)[:, None])
    L /= L.max(axis=1, keepdims=True)
    n = len(O)

    def fg(w):
        f = np.maximum(L @ w, 1e-300)
        return -np.log(f).sum() / n + w.sum(), -(L.T @ (1 / f)) / n + 1

    # warm start: 300 EM steps from the uniform weights (a cold start can make
    # L-BFGS-B stop abnormally when the likelihood is very peaked, e.g. few deaths)
    w0 = np.full(K, 1.0 / K)
    for _ in range(300):
        w0 = w0 * (L.T @ (1.0 / (L @ w0))) / n
    r = minimize(fg, w0, jac=True, method='L-BFGS-B',
                 bounds=[(0, None)] * K,
                 options={'maxiter': 20000, 'maxfun': 40000, 'ftol': 1e-15, 'gtol': 1e-12})
    w = np.clip(r.x, 0, None)
    return t, w / w.sum()


def theta_m_discrete(t, w, m):
    S = 1.0 - np.cumsum(w)
    S = np.clip(S, 0.0, 1.0)
    Sprev = np.concatenate([[1.0], S[:-1]])
    return float(np.sum(t * (Sprev ** m - S ** m)))


def summarize(recs, keys, ms):
    out = {}
    for m in ms:
        d = {}
        for k in keys:
            a = np.array([r[m][k] for r in recs])
            d[k] = {'bias': float(a.mean()), 'sd': float(a.std(ddof=1)),
                    'rmse': float(np.sqrt((a ** 2).mean()))}
            ck = 'cov_' + k
            if ck in recs[0][m]:
                d[k]['cov'] = float(np.mean([r[m][ck] for r in recs]))
        for extra in ('cov_robust3', 'cov_robust4'):
            if extra in recs[0][m]:
                d[extra] = float(np.mean([r[m][extra] for r in recs]))
        out[str(m)] = d
    return out


part, R, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(seed)
n = 2000
t0 = time.time()
res_all = {}

if part == 'npmle':
    MS = (3, 5, 10)
    for dist in ('unif', 'exp'):
        for med in (25, 100, 400):
            recs = []
            for r in range(R):
                U = draw_U(dist, n, rng)
                E = np.exp(rng.normal(np.log(med), 0.6, n))
                O = rng.poisson(E * np.exp(U))
                y = np.log((O + 0.5) / E)
                s2 = 1 / (O + 0.5)
                sx = simex_orderm(y, s2, MS)
                tg, wg = npmle(O, E)
                rec = {}
                for m in MS:
                    th = theta_true(dist, m)
                    rr = sx[m]
                    rec[m] = {'naive': rr['naive'] - th, 'aug3': rr['aug3'] - th,
                              'aug4': rr['aug4'] - th,
                              'npmle': theta_m_discrete(tg, wg, m) - th,
                              'cov_aug3': abs(rr['aug3'] - th) <= 1.96 * rr['se_aug3'],
                              'cov_aug4': abs(rr['aug4'] - th) <= 1.96 * rr['se_aug4']}
                recs.append(rec)
            res_all[f'{dist}_{med}'] = summarize(recs, ('naive', 'aug3', 'aug4', 'npmle'), MS)
            print(part, dist, med, round(time.time() - t0), 's', flush=True)
            json.dump(res_all, open('d4_npmle.json', 'w'), indent=1)

elif part == 'od':
    MS = (3, 5)
    dist, med = 'unif', 100
    for phi in (0.0, 0.0025, 0.01):
        recs = []
        phis = []
        for r in range(R):
            U = draw_U(dist, n, rng)
            E = np.exp(rng.normal(np.log(med), 0.6, n))
            O1 = rng.poisson(E * np.exp(U + rng.normal(0, np.sqrt(phi), n)))
            O2 = rng.poisson(E * np.exp(U + rng.normal(0, np.sqrt(phi), n)))
            y1, s1 = np.log((O1 + 0.5) / E), 1 / (O1 + 0.5)
            y2, s2_ = np.log((O2 + 0.5) / E), 1 / (O2 + 0.5)
            phihat = max(0.0, float(np.mean((y1 - y2) ** 2 - s1 - s2_)) / 2)
            phis.append(phihat)
            yp = np.log((O1 + O2 + 0.5) / (2 * E))
            sp = 1 / (O1 + O2 + 0.5)
            a = simex_orderm(y1, s1, MS)
            b = simex_orderm(y1, s1 + phihat, MS)
            c = simex_orderm(yp, sp + phihat / 2, MS)
            tg, wg = npmle(O1, E)
            tg2, wg2 = npmle(O1, E, phi=phihat)
            rec = {}
            for m in MS:
                th = theta_true(dist, m)
                rec[m] = {'naive': a[m]['naive'] - th,
                          'simex_ign': a[m]['aug4'] - th, 'cov_simex_ign': abs(a[m]['aug4'] - th) <= 1.96 * a[m]['se_aug4'],
                          'simex_od': b[m]['aug4'] - th, 'cov_simex_od': abs(b[m]['aug4'] - th) <= 1.96 * b[m]['se_aug4'],
                          'simex_pool': c[m]['aug4'] - th, 'cov_simex_pool': abs(c[m]['aug4'] - th) <= 1.96 * c[m]['se_aug4'],
                          'npmle_ign': theta_m_discrete(tg, wg, m) - th,
                          'npmle_od': theta_m_discrete(tg2, wg2, m) - th}
            recs.append(rec)
        s = summarize(recs, ('naive', 'simex_ign', 'simex_od', 'simex_pool', 'npmle_ign', 'npmle_od'), MS)
        s['phihat_mean'] = float(np.mean(phis))
        s['phihat_sd'] = float(np.std(phis, ddof=1))
        res_all[f'phi_{phi}'] = s
        print(part, phi, round(time.time() - t0), 's', flush=True)
        json.dump(res_all, open('d4_od.json', 'w'), indent=1)

elif part == 'cm':
    MS = (3, 5)
    dist, med = 'unif', 100
    for dlt in (0.0, 0.02, 0.05):
        recs = []
        for r in range(R):
            U = draw_U(dist, n, rng)
            E = np.exp(rng.normal(np.log(med), 0.6, n))
            kappa = -dlt * (U <= np.quantile(U, 0.2))
            O = rng.poisson(E * np.exp(U + kappa))
            y = np.log((O + 0.5) / E)
            s2 = 1 / (O + 0.5)
            sx = simex_orderm(y, s2, MS)
            tg, wg = npmle(O, E)
            rec = {}
            for m in MS:
                th = theta_true(dist, m)
                rr = sx[m]
                lo3, hi3 = rr['aug3'] - 1.96 * rr['se_aug3'], rr['aug3'] + 1.96 * rr['se_aug3'] + dlt
                lo4, hi4 = rr['aug4'] - 1.96 * rr['se_aug4'], rr['aug4'] + 1.96 * rr['se_aug4'] + dlt
                rec[m] = {'naive': rr['naive'] - th, 'aug3': rr['aug3'] - th, 'aug4': rr['aug4'] - th,
                          'npmle': theta_m_discrete(tg, wg, m) - th,
                          'cov_aug3': abs(rr['aug3'] - th) <= 1.96 * rr['se_aug3'],
                          'cov_aug4': abs(rr['aug4'] - th) <= 1.96 * rr['se_aug4'],
                          'cov_robust3': lo3 <= th <= hi3, 'cov_robust4': lo4 <= th <= hi4,
                          'shift': orderm_emp(U + kappa, m) - orderm_emp(U, m)}
            recs.append(rec)
        s = summarize(recs, ('naive', 'aug3', 'aug4', 'npmle', 'shift'), MS)
        res_all[f'delta_{dlt}'] = s
        print(part, dlt, round(time.time() - t0), 's', flush=True)
        json.dump(res_all, open('d4_cm.json', 'w'), indent=1)
