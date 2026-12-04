# Checks of the MDWF operator equations

Independent NumPy checks of the equations implemented in `src/experimental/mdwf/MDWFWilsonKernel.h`,
`MDWFMobiusMapping.h` / `MDWFMobiusEvenOdd.h`, `MDWFEofaFermionAction.h`, `MDWFResidualMass.h`,
`MDWFDSDRFermionActions.h` and `MDWFPionDynamics.h`. They use no SIMULATeQCD code.
Sources: RBC/UKQCD, T. Blum et al., arXiv:1411.7017, Sec. II.A, Eqs. (1), (2), (4), (5), (7), in the Norman Christ /
RBC-UKQCD convention D₋ = 1 − c D_W; for the EOFA, C. Jung, C. Kelly, R. D. Mawhinney, D. J. Murphy, arXiv:1706.05843,
and Y.-C. Chen, T.-W. Chiu, arXiv:1403.1683; for the residual mass, T. Blum et al., arXiv:hep-lat/0007038; for the DSDR factor, HotQCD, A. Bazavov et al.,
arXiv:1205.3535, Sec. II.B; for the conserved currents, arXiv:1411.7017 App. A.2, R. C. Brower, H. Neff,
K. Orginos, arXiv:1206.5214, Sec. 6, and V. Furman, Y. Shamir, hep-lat/9405004.

| script | checks |
|---|---|
| `check_gamma_basis.py` | chiral γ basis: Clifford algebra, hermiticity, γ5 = γ1γ2γ3γ4, P± projectors |
| `check_free_field_wilson.py` | Eqs. (1)-(2) on plane waves = (M+4−Σcos p) + iΣγ sin p; dense 4⁴ lattice; γ5-hermiticity |
| `check_mobius_mee_inverse.py` | clover-free site-diagonal block of D₋D⁵_GDW from Eqs. (4), (5), (7) and its closed-form inverse |
| `check_mobius_operator.py` | D₋D⁵_GDW from Eqs. (4), (5) equals the code's D_W Din + Shift for a generic D_W; even/odd Schur complement: det M = det M_oo det Mhat and the Schur solve |
| `check_eofa.py` | EOFA (`MDWFEofaFermionAction.h`): the 4D operator K from low-rank boundary-mass updates and the matrix determinant lemma, det K = det M(m2)/det M(m1), relation to arXiv:1706.05843 Eqs. (10), (20), (21), the shifted-mass heatbath, the force against a finite difference, and E M⁻¹ D₋ I_u = (D_ov⁻¹ − 1)/(1 − m) (arXiv:1411.7017 Eqs. (13), (23), (24)) |
| `check_mres.py` | residual-mass correlators (`MDWFResidualMass.h`): the code's source/sink and midpoint fields are arXiv:1411.7017 Eqs. (6), (7) and arXiv:hep-lat/0007038 Eqs. (8), (9); γ5-R5 hermiticity makes C_PP = Σ_a \|q_a\|², C_J5q = Σ_a \|p_a\|² the Wick contractions; the integrated axial Ward identity (hep-lat/0007038 Eq. (10), 1411.7017 Eq. (A54)) m Tr SS† + Tr S_mw S_mw† = Re Tr S holds exactly (negative controls: shifted midpoint, swapped projectors) |
| `check_dsdr.py` | DSDR factor (`MDWFDSDRFermionActions.h`): M(μ) = D_W(−M5) + iμγ5 is arXiv:1205.3535 Eq. (2); M†M = D_W†D_W + μ², so the twisted-mass determinant ratio is the weight W of Eq. (3); even/odd: det M = det d_oo det Mhat (constant factor); heatbath S = η†η; the force against a finite difference; the twist ladder telescopes to W(ε_0, ε_k) |
| `check_conserved_current.py` | conserved vector and axial currents (`MDWFPionDynamics.h`), the code's formula on a random SU(3) lattice: the source-extended field obeys the homogeneous 5D equation; the vector current (arXiv:1411.7017 Eqs. (A42), (A50)) is conserved at every site; the axial current (Eqs. (A51)-(A53)) satisfies the Ward identity Eq. (A54) at every site but the source, where the contact term is -2 Re tr S(x0, x0); Mobius and Shamir; negative controls (1/(b-c), wrong split, no source terms) |

Run (needs NumPy), from this folder:

```shell
for f in check_*.py; do python3 "$f" || echo "FAILED: $f"; done
```

Each script exits with 0 when all its checks pass.
