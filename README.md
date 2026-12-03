# Resolution of the BB84 bound-secrecy problem and exact limits of classical key distillation

Ansh Mishra and Aryan Senthilkumar

This repository has the manuscript (`paper/`) and the scripts we used to find and check the constructions (`code/`). A compiled PDF of the Letter with its Supplemental Material is in `paper/bb84_bound_secrecy.pdf`.

## The question

Alice and Bob share many copies of a two-qubit state and measure in a fixed basis. If they can only process the resulting bits classically, with public two-way communication, when can they still get a secret key? For BB84, repetition-code advantage distillation works up to a 20% error rate (Chau 2002), while the underlying state stays entangled up to 25%. Whether a cleverer classical protocol closes this window has been open for more than two decades; it is the BB84 instance of the bound-secrecy question of Gisin and Wolf. We prove that no classical protocol does better than 20%.

## Results

- **Theorem 1 (qubits).** For every Bell-diagonal (Pauli-channel) qubit source, classical post-processing gives key if and only if advantage distillation does. Consequences:
  - The BB84 threshold under classical two-way post-processing is exactly 20%.
  - The exact key region for BB84 with unequal error rates in the two bases.
  - The exact six-state condition for arbitrary Pauli noise.
- **Theorem 2 (qudits).** For the depolarized qudit source, in every dimension d, the exact threshold is (d-1)/(d+φ), with φ the golden ratio. The proof needs an auxiliary variable that takes values in subsets of the alphabet; symbol-or-flag variables provably cannot reach the threshold for any d ≥ 3.
- **Theorem 3 (qutrit phase noise).** For qutrit noise with depolarized bit errors and phase-error weights λ00 ≥ λ10 = λ20, there is no key exactly when (λ00 − λ10)² ≤ 3μ(λ00 + 2λ10), which again is the advantage-distillation threshold.
- **Limits of the method.**
  - When the two smaller phase-error weights differ, a Bargmann phase of Eve's states, which does not appear in the key-basis data, provably prevents every converse of this type from reaching the advantage-distillation threshold (Lemmas S4–S5). At ratio 1:9 the best certificate we found stops at λ00/μ ≈ 4.45 while advantage distillation starts at 5.55. This case is open.
  - For two-basis qudit protocols the method stops at 29.3% for d = 3, while advantage distillation reaches 27.4%. This case is also open.

The converse is a single-letter criterion abstracted from Sun, Bhatti and Elkouss, arXiv:2611.37185, who used it for the six-state protocol.

## Scripts

Python 3 with numpy, scipy, cvxpy, mpmath and matplotlib (`pip install -r requirements.txt`). Run from the repository root, e.g. `python code/verify.py`.

| script | what it checks |
|---|---|
| `verify.py` | Theorem 1: the contraction holds if and only if the Bae–Acín condition fails (6000 random Bell-diagonal states, Z and X bases); two-copy identities; BB84 threshold 1/5. |
| `verify_qudit.py` | Symbol-or-flag construction: the contraction holds if and only if α ≤ d·H (harmonic mean). |
| `verify_qudit_explicit.py` | Theorem 2: the explicit subset construction in the full d²-dimensional space for d = 2,…,10 (decomposition, property (i), contraction norm 1). |
| `audit_qudit.py` | Theorem 2: A = G by enumerating all subsets in 60-digit arithmetic (d ≤ 14); non-negativity of the weights for 3 ≤ d ≤ 200000. |
| `verify_sym.py` | Theorem 3: the explicit certificate at the threshold in the 9-dimensional space for six values of λ10/μ (contraction norm 1, constraints to machine precision). |
| `threshold_lmi.py` | Lemma S5: at the advantage-distillation threshold the necessary condition holds only when the Bargmann phase vanishes. |
| `gap_phase.py` | Unequal phase errors: semidefinite-program crossover versus advantage distillation, e.g. `python code/gap_phase.py 1 9`. |
| `sdp_converse.py` | The semidefinite program over rectangular product components (min κ; κ ≤ 1 certifies zero key). |
| `reduced.py` | The symmetry-reduced program for depolarized qudits; matches the advantage-distillation threshold for d = 2,…,6. |
| `scan2basis.py` | Two-basis qutrit protocol: attacks consistent with the observed statistics. |
| `make_fig.py` | Fig. 1. |

The semidefinite programs are numerical evidence only. The theorems rest on the explicit constructions in the Supplemental Material; the scripts check those constructions numerically.

## Citation

See `CITATION.cff`.

## License

MIT.
