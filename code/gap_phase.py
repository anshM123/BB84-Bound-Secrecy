"""d=3 Weyl sources with flat bit-error sectors (lam_{mn}=mu for n!=0) but arbitrary phase-error weights
lam_{10}=u*mu, lam_{20}=v*mu. Compare SDP-converse crossover (all rectangle components) with AD crossover in r=F/mu."""
import numpy as np, sys
import sdp_converse as S
d = 3; u, v = float(sys.argv[1]), float(sys.argv[2])
def lam(r):
    mu = 1 / (r + u + v + 6); l = np.full((3, 3), mu); l[0, 0] = r * mu; l[1, 0] = u * mu; l[2, 0] = v * mu; return l
def ad_works(l):
    p0 = l[:, 0].sum(); e = max(l[:, 1].sum(), l[:, 2].sum()) / p0
    w = np.exp(2j * np.pi / 3); g = max(abs(sum(l[m, 0] * w ** (m * k) for m in range(3)) / p0) ** 2 for k in (1, 2))
    return g > e
rs = np.linspace(1, 40, 390001); r_ad = rs[np.argmax([ad_works(lam(r)) for r in rs[::100]]) * 100]
lo, hi = max(1.0, r_ad - 2), r_ad + 0.5
ad_fine = [r for r in np.linspace(lo, hi, 20001) if ad_works(lam(r))][0]
a, b = max(1.0, ad_fine - 1.5), ad_fine + 0.3
st0, k0 = S.feasible(lam(a), S.components(3)); print("check lower end feasible:", a, k0, flush=True)
for _ in range(11):
    m = (a + b) / 2; st, k = S.feasible(lam(m), S.components(3))
    if k is not None and k <= 1 + 2e-6: a = m
    else: b = m
print(f"u={u} v={v}: AD works for r > {ad_fine:.5f}; SDP converse up to r in [{a:.5f},{b:.5f}]", flush=True)
