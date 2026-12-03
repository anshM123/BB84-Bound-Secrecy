"""Two-basis qutrit protocol: search over attacks consistent with the observed statistics
(Z-basis error distribution p(n)=D/2 for n=1,2 and Fourier-basis error distribution q(m)=D/2 for m=1,2),
looking for one where the auxiliary-variable SDP certifies zero key below 29.31%."""
import numpy as np, sys
import sdp_converse as S
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
D = float(sys.argv[1]); d = 3
best = (9, None)
def lam_of(M):     # M: 2x2 block lam_{mn}, m,n in {1,2}
    l = np.zeros((3, 3)); l[1:, 1:] = M
    for n in (1, 2): l[0, n] = D / 2 - M[:, n - 1].sum()
    for m in (1, 2): l[m, 0] = D / 2 - M[m - 1, :].sum()
    l[0, 0] = 1 - l.sum(); return l
cands = [np.zeros((2, 2)), np.diag([1, 1]) * 0.02, np.array([[0, 1], [1, 0]]) * 0.02, np.full((2, 2), 0.01)]
cands += [rng.uniform(0, D / 4, (2, 2)) * rng.uniform(0, 1) for _ in range(12)]
for M in cands:
    l = lam_of(M)
    if l.min() < -1e-12: continue
    st, k = S.feasible(np.clip(l, 0, None))
    print(np.round(M.ravel(), 4), None if k is None else round(float(k), 6), flush=True)
    if k is not None and k < best[0]: best = (k, M)
print("best kappa", best)
