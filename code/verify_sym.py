"""Explicit Lemma-1 certificate for qutrit Weyl noise with flat bit errors (lam_mn = mu, n != 0) and SYMMETRIC
phase errors lam_10 = lam_20 = u*mu, lam_00 = r*mu, at the AD threshold (r-u)^2 = 3(r+2u).
Components: singletons {x}x{x}, uniform pairs SxS (|S|=2), full set; W1 = 1-2e+gamma^3, W2 = e-gamma^3, W3 = gamma^3.
F_S on span(e): E^{-+} (W_S K|_S) E^{-1} with K = I + (G-I)/e; on error states: F_S f_z = W(S|z) f_z.
Checks: (i) <e_z|F_S|e_z> = W(S|z) and F_S e_z = 0 off support; reproduction of P; (ii) contraction norm per outcome."""
import numpy as np, itertools as it, sys
sys.path.insert(0, '.')
from sdp_converse import source
def run(u):
    r = ((2 * u + 3) + np.sqrt(36 * u + 9)) / 2
    mu = 1 / (r + 2 * u + 6); lam = np.full((3, 3), mu); lam[0, 0] = r * mu; lam[1, 0] = lam[2, 0] = u * mu
    P, e = source(lam); p0 = np.trace(P); E = np.stack([e[(x, x)] for x in range(3)], 1)
    G = E.conj().T @ E; gam = G[0, 1]; eps = 3 * P[0, 1] / p0
    assert abs(abs(gam) ** 2 - eps) < 1e-12 and abs(gam.imag) < 1e-12 and gam.real > 0
    g3 = gam.real ** 3; Wsz = {1: 1 - 2 * eps + g3, 2: eps - g3, 3: g3}
    K = np.eye(3) + (G - np.eye(3)) / eps
    Einv = np.linalg.pinv(E)                      # 3 x 9, Einv @ E = I
    subsets = [S for k in (1, 2, 3) for S in it.combinations(range(3), k)]
    F, pi = {}, {}
    for S in subsets:
        W = Wsz[len(S)]; M = np.zeros((3, 3), complex)
        for x in S:
            for y in S: M[y, x] = W * K[y, x]
        Fs = Einv.conj().T @ M @ Einv
        pi[S] = W * len(S) ** 2 * p0 / 3
        for x in S:
            for y in S:
                if x != y:
                    fz = e[(x, y)]; Wz = pi[S] / len(S) ** 2 / P[x, y]
                    Fs = Fs + Wz * np.outer(fz, fz.conj())
        F[S] = Fs
    # reproduction of P
    Prec = np.zeros((3, 3))
    for S in subsets:
        for x in S:
            for y in S: Prec[x, y] += pi[S] / len(S) ** 2
    worst_i, worst_norm = 0, 0
    for z in e:
        x, y = z; ez = e[z]
        act = [S for S in subsets if x in S and y in S]
        for S in subsets:
            if S not in act: worst_i = max(worst_i, np.linalg.norm(F[S] @ ez))
        Wz = {S: pi[S] / len(S) ** 2 / P[x, y] for S in act}
        for S in act: worst_i = max(worst_i, abs(np.vdot(ez, F[S] @ ez) - Wz[S]))
        T = np.stack([F[S] @ ez / np.sqrt(Wz[S]) for S in act], 1)   # contraction <=> ||T|| <= 1
        worst_norm = max(worst_norm, np.linalg.norm(T, 2))
    print('u=%.3f r*=%.5f gamma=%.5f e=%.5f W=(%.4f,%.4f,%.4f) |P err|=%.1e (i)err=%.1e max||T||=%.12f' % (
        u, r, gam.real, eps, Wsz[1], Wsz[2], Wsz[3], abs(Prec - P).max(), worst_i, worst_norm))
for u in [0.05, 0.3, 1.0, 2.0, 5.0, 20.0]: run(u)
