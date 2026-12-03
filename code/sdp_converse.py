"""Best 'auxiliary variable + transfer' converse as an SDP.
Source: d x d Bell-diagonal lam[m,n] (Phi_mn = d^-1/2 sum_k w^{mk}|k,k+n>), computational-basis measurement, Eve purifies.
Dictionary of product components j: (uniform on S_A) x (uniform on S_B), S_A,S_B nonempty subsets.
Variables: pi_j >= 0 with sum_j pi_j Q_j = P;  Hermitian F_j on H_E (dim d^2).
Constraints for each z: <e_z|F_j|e_z> = W(j|z) := pi_j Q_j(z)/P(z);  F_j e_z = 0 if Q_j(z)=0;
   [[I, U_z],[U_z^dag, diag(W(.|z))]] >= 0  with U_z = [F_j e_z]_j  (contraction).
Feasible => zero classical key (same argument as Sun-Bhatti-Elkouss)."""
import numpy as np, cvxpy as cp, itertools as it, sys

def source(lam):
    d = lam.shape[0]; om = np.exp(2j * np.pi / d); D = d * d
    P = np.zeros((d, d)); e = {}
    for x in range(d):
        for y in range(d):
            n = (y - x) % d
            v = np.zeros(D, complex)
            for m in range(d): v[m * d + n] = np.sqrt(lam[m, n]) * om ** (m * x) / np.sqrt(d)
            P[x, y] = np.vdot(v, v).real
            e[(x, y)] = v / np.sqrt(P[x, y]) if P[x, y] > 1e-14 else v
    return P, e

def components(d, maxsize=None):
    subs = [S for k in range(1, d + 1) for S in it.combinations(range(d), k)]
    comps = []
    for SA in subs:
        for SB in subs:
            Q = np.zeros((d, d))
            for x in SA:
                for y in SB: Q[x, y] = 1 / (len(SA) * len(SB))
            comps.append(Q)
    return comps

def feasible(lam, comps=None, verbose=False):
    d = lam.shape[0]; D = d * d
    P, e = source(lam)
    if comps is None: comps = components(d)
    k = len(comps)
    pi = cp.Variable(k, nonneg=True); kap = cp.Variable()
    F = [cp.Variable((D, D), hermitian=True) for _ in range(k)]
    cons = [sum(pi[j] * comps[j] for j in range(k)) == P]
    for z in e:
        x, y = z
        if P[x, y] < 1e-14: continue
        ez = e[z]
        act = [j for j in range(k) if comps[j][x, y] > 0]
        for j in range(k):
            if comps[j][x, y] == 0: cons.append(F[j] @ ez == 0)
        Wz = [pi[j] * comps[j][x, y] / P[x, y] for j in act]
        for jj, j in enumerate(act):
            cons.append(cp.real(cp.quad_form(ez, F[j])) == Wz[jj]) if False else cons.append(cp.real(np.conj(ez) @ F[j] @ ez) == Wz[jj])
        U = cp.hstack([cp.reshape(F[j] @ ez, (D, 1), order='C') for j in act])
        M = cp.bmat([[kap * np.eye(D), U], [U.H, cp.diag(cp.hstack(Wz))]])
        cons.append((M + M.H) / 2 >> 0)
    prob = cp.Problem(cp.Minimize(kap), cons)
    try: prob.solve(solver=cp.CLARABEL, verbose=verbose)
    except Exception:
        prob.solve(solver=cp.SCS, eps=1e-9, max_iters=300000, verbose=verbose)
    feasible.last = (pi.value, [f.value for f in F], comps)
    return prob.status, kap.value

def iso(d, F):
    mu = (1 - F) / (d * d - 1); lam = np.full((d, d), mu); lam[0, 0] = F; return lam

if __name__ == '__main__':
    # qubit sanity: BB84-type (1-2q, q, q, 0) -> lam[m,n]: Phi+ = (0,0), Phi- = (1,0), Psi+ = (0,1), Psi- = (1,1)
    for q in [0.19, 0.21]:
        lam = np.array([[1 - 2 * q, q], [q, 1e-9]])
        print("qubit q", q, feasible(lam), flush=True)
