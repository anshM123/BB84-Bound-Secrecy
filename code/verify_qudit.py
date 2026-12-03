"""Qudit check: d-dim Bell-diagonal with symmetric errors; contraction of C_x  iff  alpha <= d * harmonic_mean(lam_{m0})."""
import numpy as np
rng = np.random.default_rng(3)
def run(d, lam0, err):
    # lam0: weights lam_{m0} (m=0..d-1); err: total weight of n != 0 sectors, spread equally
    om = np.exp(2j * np.pi / d); p0 = lam0.sum()
    E = np.array([[np.sqrt(lam0[m]) * om ** (m * x) for m in range(d)] for x in range(d)]) / np.sqrt(p0)  # rows e_x
    G = E.conj() @ E.T
    eps = err; alpha = 1 - d * eps / (d - 1); w = alpha / p0
    V = np.conj(np.linalg.inv(G)) @ E
    assert np.allclose(V.conj() @ E.T, np.eye(d))
    F = [w * np.outer(V[x], V[x].conj()) for x in range(d)]
    Fp = np.eye(d) - sum(F)
    worst = 0
    for x in range(d):
        Wx = {x: w, 'p': 1 - w}
        cols = [F[x] @ E[x] / np.sqrt(w), Fp @ E[x] / np.sqrt(1 - w)]
        worst = max(worst, np.linalg.norm(np.array(cols).T, 2))
    H = d / np.sum(1 / lam0)
    return worst <= 1 + 1e-9, alpha <= d * H + 1e-12
bad = 0
for t in range(3000):
    d = rng.integers(3, 6)
    tot = rng.dirichlet(np.ones(d + 1))
    lam0, err = tot[:d], tot[d]
    if 1 - d * err / (d - 1) <= 0: continue
    a, b = run(d, lam0, err)
    bad += (a != b)
print("qudit mismatches:", bad)
# isotropic qutrit thresholds
for r in [5.0, 5.09, 5.1, 5.2, 5.8, 5.9]:
    mu = 1 / (r + 8); F = r * mu
    lam0 = np.array([F, mu, mu]); err = 6 * mu
    p0 = lam0.sum(); g = (F - mu) / p0
    print(r, "converse holds:", run(3, lam0, err)[0], " AD works:", 3 * mu / p0 < g ** 2)
