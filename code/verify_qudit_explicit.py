"""Explicit subset construction for the isotropic qudit source at the AD threshold r = ((d+2)+d sqrt5)/2.
J = subset S in {singletons} u {size-k subsets, k = floor(g d + 2 g^2)} u {full set}; X,Y iid uniform on S given J.
alpha_k = g^4 / C(d-3,k-2), alpha_d = g^3 - g^4 (k-2)/(d-k), alpha_1 = 1 - sum_{k>=2} C(d-1,k-1) alpha_k, beta = phi*alpha.
Checks in the full d^2-dim Eve space: decomposition = P, <e_z|F_S|e_z> = W(S|z), F_S e_z = 0 off-support, contraction for all z."""
import numpy as np, itertools as it, sys
from math import comb, floor
g = (np.sqrt(5) - 1) / 2; phi = 1 / g
def run(d, r=None):
    if r is None: r = ((d + 2) + d * np.sqrt(5)) / 2
    mu = 1 / (r + d * d - 1); F = r * mu; p0 = F + (d - 1) * mu; om = np.exp(2j * np.pi / d); D = d * d
    lam = np.full((d, d), mu); lam[0, 0] = F
    e, P = {}, np.zeros((d, d))
    for x in range(d):
        for y in range(d):
            n = (y - x) % d; v = np.zeros(D, complex)
            for m in range(d): v[m * d + n] = np.sqrt(lam[m, n]) * om ** (m * x) / np.sqrt(d)
            P[x, y] = np.vdot(v, v).real; e[x, y] = v / np.sqrt(P[x, y])
    gg = (F - mu) / p0; ee = d * mu / p0
    assert abs(gg - g) < 1e-9 and abs(ee - g * g) < 1e-9
    k = floor(g * d + 2 * g * g) if d >= 3 else 2
    al = {}
    if d == 2: al = {2: g ** 2}   # qubit: only full set (= size 2)
    else:
        al[k] = g ** 4 / comb(d - 3, k - 2)
        al[d] = al.get(d, 0) + g ** 3 - g ** 4 * (k - 2) / (d - k)
    al1 = 1 - sum(comb(d - 1, kk - 1) * a for kk, a in al.items())
    assert al1 >= -1e-12, al1
    al[1] = al1
    subsets = [S for kk in al for S in it.combinations(range(d), kk)]
    # dual vectors on equal sector
    E = np.array([e[x, x] for x in range(d)]); G = E.conj() @ E.T
    V = np.conj(np.linalg.inv(G)) @ E
    assert np.allclose(V.conj() @ E.T, np.eye(d))
    # decomposition weights pi_S = alpha_k k^2 p0 / d
    Pdec = np.zeros((d, d)); Fs = {}; Wz = {}
    for S in subsets:
        kk = len(S); piS = al[kk] * kk * kk * p0 / d
        for x in S:
            for y in S: Pdec[x, y] += piS / kk ** 2
        M = np.zeros((D, D), complex)
        for a in S:
            for b in S:
                coef = al[kk] if a == b else phi * al[kk]
                M += coef * np.outer(V[a], V[b].conj())
        # error sector part: sum_{z in S x S, x!=y} W(S|z) |e_z><e_z|
        for x in S:
            for y in S:
                if x != y: M += (piS / kk ** 2 / P[x, y]) * np.outer(e[x, y], e[x, y].conj())
        Fs[S] = M
    assert np.allclose(Pdec, P), np.abs(Pdec - P).max()
    worst_id, worst_off, worst_norm = 0, 0, 0
    for z in e:
        x, y = z; cols = []
        for S in subsets:
            kk = len(S); W = (al[kk] * kk * kk * p0 / d) / kk ** 2 / P[x, y] if (x in S and y in S) else 0
            u = Fs[S] @ e[z]
            if W == 0: worst_off = max(worst_off, np.linalg.norm(u)); continue
            worst_id = max(worst_id, abs(np.vdot(e[z], u) - W))
            cols.append(u / np.sqrt(W))
        worst_norm = max(worst_norm, np.linalg.norm(np.array(cols).T, 2))
    herm = max(np.abs(Fs[S] - Fs[S].conj().T).max() for S in subsets)
    return k, al1, worst_id, worst_off, worst_norm, herm
for d in [2, 3, 4, 5, 6, 7, 8, 9, 10]:
    print(d, run(d), flush=True)
