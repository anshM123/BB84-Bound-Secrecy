"""Numerical check of the converse argument for general Bell-diagonal two-qubit sources, Z or X basis.
lam = weights of (Phi+, Phi-, Psi+, Psi-).  Eve holds the purification.
Checks: (i) orthogonality of equal/unequal sectors, (ii) <e_z|F_j|e_z> = W(j|z), (iii) contraction norm of C_z <= 1
iff (l1-l2)^2 <= (l1+l2)(l3+l4)  [Z basis; X basis with l2<->l3], (iv) n=2 tensor identities (15),(16)."""
import numpy as np, itertools as it
rng = np.random.default_rng(7)
s2 = 1 / np.sqrt(2)
bell = [np.array([1, 0, 0, 1]) * s2, np.array([1, 0, 0, -1]) * s2, np.array([0, 1, 1, 0]) * s2, np.array([0, 1, -1, 0]) * s2]
H = np.array([[1, 1], [1, -1]]) * s2
def eve_states(lam, basis):
    psi = sum(np.sqrt(lam[i]) * np.kron(bell[i], np.eye(4)[i]) for i in range(4)).reshape(2, 2, 4)   # A,B,E
    if basis == 'X': psi = np.einsum('ai,bj,ije->abe', H, H, psi)
    p = np.einsum('abe,abe->ab', psi.conj(), psi).real
    e = {(x, y): psi[x, y] / np.sqrt(p[x, y]) if p[x, y] > 1e-15 else np.zeros(4) for x in (0, 1) for y in (0, 1)}
    return p, e
def construct(p, e):
    q = p[0, 1] + p[1, 0]                       # error prob
    alpha = 1 - 2 * q                           # weight of perfectly-correlated part
    w = (alpha / 2) / p[0, 0]                   # W(b|bb)
    s = np.vdot(e[0, 0], e[1, 1])
    v = {b: (e[b, b] - s * e[1 - b, 1 - b]) / (1 - abs(s) ** 2) for b in (0, 1)}
    F = {0: w * np.outer(v[0], v[0].conj()), 1: w * np.outer(v[1], v[1].conj())}
    F['n'] = np.eye(4) - F[0] - F[1]
    W = {}
    for z in e:
        x, y = z
        W[z] = {0: w if z == (0, 0) else 0, 1: w if z == (1, 1) else 0, 'n': (1 - w) if x == y else 1.0}
    return q, s, w, F, W
def check(lam, basis):
    p, e = eve_states(lam, basis)
    q, s, w, F, W = construct(p, e)
    orth = max(abs(np.vdot(e[a], e[b])) for a in [(0, 0), (1, 1)] for b in [(0, 1), (1, 0)])
    idw = max(abs(np.vdot(e[z], F[j] @ e[z]) - W[z][j]) for z in e for j in F)
    # contraction: matrix C_z with columns F_j e_z / sqrt(W(j|z)) over support
    cn = 0
    for z in e:
        cols = [F[j] @ e[z] / np.sqrt(W[z][j]) for j in F if W[z][j] > 1e-14]
        cn = max(cn, np.linalg.norm(np.array(cols).T, 2))
    l = np.array(lam) if basis == 'Z' else np.array([lam[0], lam[2], lam[1], lam[3]])
    cond = (l[0] - l[1]) ** 2 <= (l[0] + l[1]) * (l[2] + l[3]) + 1e-12
    return orth, idw, cn, cond, q, abs(s), w
bad = 0
for t in range(3000):
    lam = rng.dirichlet(np.ones(4) * rng.uniform(0.3, 3))
    for basis in ('Z', 'X'):
        orth, idw, cn, cond, q, s, w = check(lam, basis)
        if q >= 0.5: continue
        assert orth < 1e-8 and idw < 1e-7, (orth, idw)
        if (cn <= 1 + 1e-9) != cond: bad += 1
print("contraction <-> condition mismatches:", bad, "of 6000")
# BB84 attack threshold
for qq in [0.19, 0.2, 0.21]:
    lam = [1 - 2 * qq, qq, qq, 0]
    print(qq, [check(lam, b)[2] for b in 'ZX'])
# n = 2 identities (15),(16)
lam = [1 - 2 * 0.22, 0.22, 0.22, 0]
for basis in 'ZX':
    p, e = eve_states(lam, basis); q, s, w, F, W = construct(p, e)
    J = [0, 1, 'n']
    for trial in range(200):
        g = {jj: rng.uniform(-1, 1) for jj in it.product(J, J)}
        Hg = sum(g[j1, j2] * np.kron(F[j1], F[j2]) for (j1, j2) in g)
        for z1 in e:
            for z2 in e:
                ez = np.kron(e[z1], e[z2])
                mean = sum(g[j1, j2] * W[z1][j1] * W[z2][j2] for (j1, j2) in g)
                sec = sum(g[j1, j2] ** 2 * W[z1][j1] * W[z2][j2] for (j1, j2) in g)
                assert abs(np.vdot(ez, Hg @ ez) - mean) < 1e-10
                assert np.vdot(ez, Hg @ Hg @ ez).real <= sec + 1e-10
    print("n=2 identities OK basis", basis)
