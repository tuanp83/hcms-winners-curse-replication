"""Core estimators for the K3-M Monte Carlo study.

Order-m lower frontier of log risk-standardised mortality ratios with
analytic SIMEX (Proposition 4): Theta_hat(lambda) = theta_m(G_hat_lambda),
where G_hat_lambda is the empirical CDF smoothed by N(0, lambda*s_i^2).
"""
import numpy as np
from scipy.special import ndtr

LAMS = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
BASES = {
    'quad': [lambda l: np.ones_like(l), lambda l: l, lambda l: l ** 2],
    'aug3': [lambda l: np.ones_like(l), lambda l: 1 + l, lambda l: (1 + l) ** 1.5],
    'aug4': [lambda l: np.ones_like(l), lambda l: 1 + l, lambda l: (1 + l) ** 1.5, lambda l: (1 + l) ** 2],
}


def extrap_weights(lams=LAMS):
    W = {}
    for k, b in BASES.items():
        X = np.column_stack([f(lams) for f in b])
        x0 = np.array([f(np.array([-1.0]))[0] for f in b])
        W[k] = x0 @ np.linalg.pinv(X)
    return W


WEIGHTS = extrap_weights()


def orderm_emp(y, m):
    """theta_m of the empirical distribution (exact)."""
    s = np.sort(y)
    n = len(s)
    k = np.arange(n)
    return float(np.sum(s * ((1 - k / n) ** m - (1 - (k + 1) / n) ** m)))


def simex_orderm(y, s2, ms, T=2000, want_if=True):
    """Analytic SIMEX for several m at once.

    Returns dict m -> dict with naive, quad, aug3, aug4 estimates and
    influence-function standard errors for quad and aug3 (and naive).
    """
    n = len(y)
    smax = np.sqrt(s2.max() * LAMS.max())
    lo = min(y.min() - 7 * smax, -0.05)
    hi = y.max() + 7 * smax
    t = np.linspace(lo, hi, T)
    dt = t[1] - t[0]
    out = {m: {'vals': np.zeros(len(LAMS)), 'xi': np.zeros((len(LAMS), n))} for m in ms}
    for li, lam in enumerate(LAMS):
        if lam == 0:
            K = (y[:, None] <= t[None, :]).astype(float)
        else:
            K = ndtr((t[None, :] - y[:, None]) / np.sqrt(lam * s2)[:, None])
        G = K.mean(axis=0)
        for m in ms:
            if lam == 0:
                out[m]['vals'][li] = orderm_emp(y, m)
            else:
                g = (1 - G) ** m
                out[m]['vals'][li] = lo + (g.sum() - 0.5 * (g[0] + g[-1])) * dt   # trapezoid rule
            if want_if:
                wgt = (1 - G) ** (m - 1)
                out[m]['xi'][li] = -m * ((K - G[None, :]) @ wgt) * dt
    res = {}
    for m in ms:
        v = out[m]['vals']
        r = {'naive': v[0]}
        if want_if:
            r['se_naive'] = out[m]['xi'][0].std(ddof=1) / np.sqrt(n)
        for k, w in WEIGHTS.items():
            r[k] = float(w @ v)
            if want_if:
                xi = w @ out[m]['xi']
                r['se_' + k] = xi.std(ddof=1) / np.sqrt(n)
        res[m] = r
    return res


def eb_shrink(y, s2):
    """Normal-normal empirical Bayes shrinkage of log SMRs (method of moments)."""
    ybar = np.average(y, weights=1 / s2)
    tau2 = max(np.var(y, ddof=1) - np.mean(s2), 1e-8)
    b = tau2 / (tau2 + s2)
    return ybar + b * (y - ybar)


def theta_true(dist, m):
    if dist == 'unif':
        return 0.7 / (m + 1)
    if dist == 'exp':
        return 0.25 / m
    raise ValueError(dist)


def draw_U(dist, n, rng):
    if dist == 'unif':
        return rng.uniform(0, 0.7, n)
    if dist == 'exp':
        return rng.exponential(0.25, n)
    raise ValueError(dist)


F0 = {'unif': 1 / 0.7, 'exp': 4.0}
