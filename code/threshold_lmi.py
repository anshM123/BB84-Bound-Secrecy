"""At the exact AD threshold |gamma|^2 = e (d=3, flat bit errors), Cauchy-Schwarz tightness forces
<e_y|F_S|e_x> = W_S G_yx / e for uniform diagonal subsets S. Necessary condition (e-block of contraction at x=0):
  N(W3) := W1 E00 + W2 (u01 u01^+ + u02 u02^+) + W3 u012 u012^+  <=  G     (coefficient form, G = Gram)
with W2 + W3 = e, W1 = 1 - 2 W2 - W3. Scan phase of gamma."""
import numpy as np
def check(e, phi, n=2001):
    g = np.sqrt(e) * np.exp(1j * phi)
    G = np.array([[1, g, np.conj(g)], [np.conj(g), 1, g], [g, np.conj(g), 1]])   # G[x,y] = <e_x|e_y>
    best = -1e9; bw = None
    for W3 in np.linspace(0, e, n):
        W2 = e - W3; W1 = 1 - 2 * W2 - W3
        if W1 < 0: continue
        K = np.eye(3) + (G - np.eye(3)) / e      # K[y,x] = <e_y|e_x>/e off-diag
        col = K[:, 0]
        def u(S): v = np.zeros(3, complex); v[list(S)] = col[list(S)]; return v
        N = W1 * np.outer(u([0]), u([0]).conj()) + W2 * (np.outer(u([0, 1]), u([0, 1]).conj()) + np.outer(u([0, 2]), u([0, 2]).conj())) + W3 * np.outer(u([0, 1, 2]), u([0, 1, 2]).conj())
        m = np.linalg.eigvalsh(G - N).min()
        if m > best: best, bw = m, W3
    return best, bw
for e in [0.25, 0.3, 0.382, 0.45]:
    print('e=%.3f' % e, ' '.join('phi=%.3f:%+.2e' % (p, check(e, p)[0]) for p in [0, 0.02, 0.05, 0.1, 0.2, np.pi / 3]))
