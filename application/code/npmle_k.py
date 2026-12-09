import numpy as np
from scipy.special import gammaln
from scipy.optimize import minimize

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

