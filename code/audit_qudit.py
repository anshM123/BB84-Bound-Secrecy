"""Audit of the qudit subset construction (Theorem 2) at the threshold.
Part A (all subsets enumerated, 60-digit arithmetic, d=3..14): build A = sum_{S ni x} m_S m_S^T / alpha_|S| directly
        from its definition, compare with G = (1-g)I + g 11^T; check decomposition sums and W normalization.
Part B (closed forms, d=3..200000): k in [2, d-1], alpha_k > 0, alpha_d >= 0, alpha_1 >= 4g-2-g^5 > 0."""
import itertools as it
from math import comb, floor
import mpmath as mp
mp.mp.dps = 60
g = (mp.sqrt(5) - 1) / 2; phi = 1 / g
def weights(d):
    k = int(mp.floor(g * d + 2 * g * g))
    ak = g ** 4 / comb(d - 3, k - 2)
    ad = g ** 3 - g ** 4 * mp.mpf(k - 2) / (d - k)
    a1 = 1 - comb(d - 1, k - 1) * ak - ad
    return k, {1: a1, k: ak, d: ad}
worstA = 0
for d in range(3, 15):
    k, al = weights(d)
    x = 0
    A = mp.zeros(d, d)
    diag = 0; off = 0
    for size, a in al.items():
        for S in it.combinations(range(d), size):
            if 0 in S: diag += a                         # sum_{S ni x} W(S|xx)
            if 0 in S and 1 in S: off += a               # sum_{S ni x,y} alpha  (should equal e = g^2)
            if x not in S: continue
            m = [0] * d
            for b in S: m[b] = a if b == x else phi * a
            for i in range(d):
                for j in range(d): A[i, j] += m[i] * m[j] / a
    G = mp.matrix([[1 if i == j else g for j in range(d)] for i in range(d)])
    err = max(abs(A[i, j] - G[i, j]) for i in range(d) for j in range(d))
    worstA = max(worstA, err)
    print(f"d={d} k={k} alpha1={mp.nstr(al[1],8)} alphak={mp.nstr(al[k],8)} alphad={mp.nstr(al[d],8)} |A-G|={mp.nstr(err,3)} sumW_xx-1={mp.nstr(diag-1,3)} offsum-g^2={mp.nstr(off-g*g,3)}")
print("max |A-G| over d=3..14:", mp.nstr(worstA, 3))
# Part B with float closed forms (exact integers for k)
import math
gf = (math.sqrt(5) - 1) / 2
bad = []
for d in range(3, 200001):
    k = math.floor(gf * d + 2 * gf * gf)
    if not (2 <= k <= d - 1): bad.append((d, 'k')); continue
    ratio_ok = (k - 2) / (d - k) <= 1 / gf + 1e-12          # alpha_d >= 0
    extra = gf ** 4 * (d - k - 1) / (k - 1)
    a1 = 4 * gf - 2 - extra
    if not ratio_ok or a1 <= 0 or extra > gf ** 5 + 1e-15: bad.append((d, ratio_ok, a1, extra))
print("Part B failures for d in [3, 200000]:", bad[:10], len(bad))
