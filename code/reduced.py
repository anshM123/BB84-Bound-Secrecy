"""Symmetry-reduced subset construction for isotropic qudit sources (weight F on Phi_00, mu on the others).
J = subset S (size k), X,Y iid uniform on S.  Conditions (derived by hand):
 decomposition: sum_k pi_k C(d-1,k-1)/k^2 = p0/d ; sum_k pi_k C(d-2,k-2)/k^2 = mu ; alpha_k = pi_k d/(k^2 p0)
 (b) sum_k beta_k C(d-2,k-2) = g
 (c) sum_k beta_k^2/alpha_k C(d-3,k-2) <= 1-g
 (d) sum_k beta_k^2/alpha_k [C(d-2,k-2)+(d-2)C(d-3,k-3)] <= 1+(d-2) g
Feasible => converse (zero classical key)."""
import numpy as np, cvxpy as cp
from math import comb
def C(n, k): return comb(n, k) if 0 <= k <= n else 0
def feas(d, r):
    mu = 1 / (r + d * d - 1); F = r * mu; p0 = F + (d - 1) * mu; g = (F - mu) / p0
    pi = cp.Variable(d + 1, nonneg=True); beta = cp.Variable(d + 1); s = cp.Variable()
    alpha = [pi[k] * d / (k * k * p0) for k in range(1, d + 1)]
    cons = [sum(pi[k] * C(d - 1, k - 1) / k ** 2 for k in range(1, d + 1)) == p0 / d,
            sum(pi[k] * C(d - 2, k - 2) / k ** 2 for k in range(1, d + 1)) == mu, pi[0] == 0, beta[0] == 0, beta[1] == 0,
            sum(beta[k] * C(d - 2, k - 2) for k in range(2, d + 1)) == g]
    qc = sum(C(d - 3, k - 2) * cp.quad_over_lin(beta[k], alpha[k - 1]) for k in range(2, d + 1) if C(d - 3, k - 2) > 0)
    qd = sum((C(d - 2, k - 2) + (d - 2) * C(d - 3, k - 3)) * cp.quad_over_lin(beta[k], alpha[k - 1]) for k in range(2, d + 1))
    cons += [qc <= s * (1 - g) if d >= 3 else s >= 0, qd <= s * (1 + (d - 2) * g)]
    prob = cp.Problem(cp.Minimize(s), cons); prob.solve(solver=cp.CLARABEL)
    return s.value, (pi.value, beta.value)
def ad(d):
    rs = np.linspace(1, 60, 600001); mu = 1 / (rs + d * d - 1); F = rs * mu
    return rs[np.argmax(d * mu * (F + (d - 1) * mu) < (F - mu) ** 2)]
for d in [2, 3, 4, 5, 6]:
    lo, hi = 1.0, 60.0
    for _ in range(40):
        mid = (lo + hi) / 2; sv = feas(d, mid)[0]
        if sv is not None and sv <= 1 + 1e-9: lo = mid
        else: hi = mid
    print(f"d={d}: reduced converse up to r={lo:.6f}; AD works beyond r={ad(d):.6f}", flush=True)
