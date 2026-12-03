"""Fig. 1. Run from the repository root: python code/make_fig.py"""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.6})
def h(p):
    p = np.clip(p, 1e-15, 1 - 1e-15); return -p * np.log2(p) - (1 - p) * np.log2(1 - p)
fig, axs = plt.subplots(1, 2, figsize=(5.8, 2.55), gridspec_kw={'width_ratios': [1.05, 1]})
# (a) BB84 phase diagram over Pauli channels, q_Z, q_X
ax = axs[0]; n = 700
qz, qx = np.meshgrid(np.linspace(0, 0.32, n), np.linspace(0, 0.32, n))
ent = qz + qx < 0.5                                   # Eve cannot make the state separable
adZ = (1 - qz - 2 * qx) ** 2 > qz * (1 - qz)           # Z-key advantage distillation (worst case lambda4 = 0)
adX = (1 - qx - 2 * qz) ** 2 > qx * (1 - qx)
classical = adZ | adX
oneway = (1 - h(qz) - h(qx)) > 0
reg = np.zeros_like(qz); reg[ent] = 1; reg[classical] = 2; reg[oneway] = 3
cols = ['#ffffff', '#e8c7c0', '#a9c4e0', '#5d8fc4']
ax.contourf(qz, qx, reg, levels=[-0.5, 0.5, 1.5, 2.5, 3.5], colors=cols)
ax.contour(qz, qx, classical.astype(float), levels=[0.5], colors='k', linewidths=1.0)
ax.contour(qz, qx, ent.astype(float), levels=[0.5], colors='k', linewidths=0.6, linestyles='--')
ax.plot([0, 0.32], [0, 0.32], color='0.35', lw=0.5, ls=':')
# point labels sit in the wedge between the lines through each point
for q, lab, fc, dx, ha in [(0.11, '11%', cols[2], 5, 'left'), (0.2, '20%', cols[2], -6, 'right'), (0.25, '25%', cols[1], -5, 'right')]:
    ax.plot(q, q, 'o', ms=3, color='k', zorder=5)
    ax.annotate(lab, (q, q), xytext=(dx, 0), textcoords='offset points', fontsize=7, va='center', ha=ha, zorder=6)
ax.text(0.03, 0.035, 'one-way key', fontsize=7, color='w')
ax.text(0.175, 0.072, 'two-way\nclassical key', fontsize=7)
ax.text(0.284, 0.177, 'bound' + chr(10) + 'secrecy', fontsize=6.5, rotation=-42, rotation_mode='anchor', ha='center', va='center', multialignment='center', linespacing=1.0)
ax.text(0.218, 0.297, 'no key', fontsize=7)
ax.set_xlabel(r'$q_Z$'); ax.set_ylabel(r'$q_X$'); ax.set_xlim(0, 0.32); ax.set_ylim(0, 0.32); ax.set_aspect('equal')
ax.set_xticks([0, 0.1, 0.2, 0.3]); ax.set_yticks([0, 0.1, 0.2, 0.3])
ax.set_title('(a) BB84 over Pauli channels', fontsize=8, loc='left')
# (b) isotropic qudit thresholds vs d
ax = axs[1]; d = np.arange(2, 17); phi = (1 + np.sqrt(5)) / 2
eps_c = (d - 1) / (d + phi); eps_e = (d - 1) / (d + 1)
ax.fill_between(d, eps_c, eps_e, color='#e8c7c0', lw=0)
ax.plot(d, eps_c, 'k-o', ms=2.5, lw=1.0, label=r'classical, exact: $(d-1)/(d+\varphi)$')
ax.plot(d, eps_e, 'k--', lw=0.7, label=r'entanglement: $(d-1)/(d+1)$')
ax.annotate('bound secrecy', xy=(11.5, 0.82), xytext=(9.2, 0.58), fontsize=7,
            arrowprops=dict(arrowstyle='-', lw=0.5, color='0.3'))
ax.set_xlabel(r'dimension $d$'); ax.set_ylabel(r'error rate $\epsilon$'); ax.set_xlim(2, 16); ax.set_ylim(0.2, 1); ax.set_xticks(range(2, 17, 2))
ax.legend(frameon=False, fontsize=6.5, loc='lower right'); ax.set_title(r'(b) isotropic qudit sources', fontsize=8, loc='left')
plt.tight_layout(w_pad=1.5); plt.savefig('paper/figs/phase.pdf'); plt.savefig('paper/figs/phase.png', dpi=250)
