#!/usr/bin/env python3
"""
Check of the clover-free site-diagonal Mobius block and its closed-form inverse.

Source: RBC/UKQCD, T. Blum et al., arXiv:1411.7017, Sec. II.A, Eqs. (4), (5), (7)
(Norman Christ / RBC-UKQCD convention):
  D_+ = b D_W + 1,  D_- = 1 - c D_W,  solved system D_- D^5_GDW psi = D_- eta,
  D^5_GDW: D~ on the diagonal, -P_- above, -P_+ below, m P_+ top-right, m P_- bottom-left.
Without clover the site-diagonal part of D_W is the scalar d = 4 + M (M = -M5), so with
d_+ = b d + 1 and d_- = 1 - c d (paper indexing s = 1..Ls):
  on P_+: (A_+ psi)_s = d_+ psi_s - d_- psi_{s-1},  corner + m d_- psi_{Ls} at s = 1
  on P_-: (A_- psi)_s = d_+ psi_s - d_- psi_{s+1},  corner + m d_- psi_1  at s = Ls
Derived closed form: A_pm = d_+ (1 - r S_pm), r = d_-/d_+, S_pm^{Ls} = -m 1, so
  A_pm^{-1} = (1/d_+) sum_{k=0}^{Ls-1} r^k S_pm^k / (1 + m r^{Ls}).

Checks, for several (Ls, b, c, M5, m), including Shamir b = 1, c = 0:
  1. A_pm built from the rows of D_- D^5_GDW (explicit 4-spin x Ls matrix with P_pm) equals the
     chirality blocks above;
  2. S_pm^{Ls} = -m;
  3. A_pm A_pm^{-1} = 1 for the closed form.

Usage: python3 check_mobius_mee_inverse.py      (exit code 0 = pass)
"""
import sys

import numpy as np

from check_gamma_basis import GAMMA5

CASES = [
    (8, 2.0, 1.0, 1.8, 0.00133),
    (12, 1.0, 0.0, 1.8, 0.2),
    (16, 1.5, 0.5, 1.8, 0.05),
    (24, 2.0, 1.0, 1.8, 0.0006),
]


def site_diagonal_5d(Ls, b, c, M5, m):
    """Site-diagonal part of D_- D^5_GDW on (s, spin), D_W -> d = 4 - M5 (Eqs. 4, 5, 7)."""
    one = np.eye(4)
    pp, pm = (one + GAMMA5) / 2, (one - GAMMA5) / 2
    d = 4.0 - M5
    dplus, dminus = b * d + 1.0, 1.0 - c * d
    A = np.zeros((4 * Ls, 4 * Ls), dtype=complex)
    blk = lambda s, t, mat: A.__setitem__((slice(4 * s, 4 * s + 4), slice(4 * t, 4 * t + 4)), A[4 * s:4 * s + 4, 4 * t:4 * t + 4] + mat)
    for s in range(Ls):
        blk(s, s, dplus * one)                      # D_- D~ = D_+
        if s + 1 < Ls:
            blk(s, s + 1, -dminus * pm)             # D_- (-P_-) psi_{s+1}
        if s - 1 >= 0:
            blk(s, s - 1, -dminus * pp)             # D_- (-P_+) psi_{s-1}
    blk(0, Ls - 1, m * dminus * pp)                 # corner m P_+ (row 1)
    blk(Ls - 1, 0, m * dminus * pm)                 # corner m P_- (row Ls)
    return A, dplus, dminus


def chirality_blocks(Ls, dplus, dminus, m):
    Ap, Am = np.zeros((Ls, Ls)), np.zeros((Ls, Ls))
    Sp, Sm = np.zeros((Ls, Ls)), np.zeros((Ls, Ls))
    for s in range(Ls):
        Ap[s, s] = Am[s, s] = dplus
        if s > 0:
            Ap[s, s - 1] = -dminus; Sp[s, s - 1] = 1.0
        if s < Ls - 1:
            Am[s, s + 1] = -dminus; Sm[s, s + 1] = 1.0
    Ap[0, Ls - 1] = m * dminus; Sp[0, Ls - 1] = -m
    Am[Ls - 1, 0] = m * dminus; Sm[Ls - 1, 0] = -m
    return (Ap, Sp), (Am, Sm)


def closed_form_inverse(S, Ls, dplus, dminus, m):
    r = dminus / dplus
    return sum(r ** k * np.linalg.matrix_power(S, k) for k in range(Ls)) / (dplus * (1.0 + m * r ** Ls))


def main():
    ok = True
    for Ls, b, c, M5, m in CASES:
        A, dplus, dminus = site_diagonal_5d(Ls, b, c, M5, m)
        (Ap, Sp), (Am, Sm) = chirality_blocks(Ls, dplus, dminus, m)
        # spin components 0, 1 have g5 = +1 (P_+), 2, 3 have g5 = -1 (P_-)
        g1 = all(np.allclose(A[spin::4, spin::4], Ap if spin < 2 else Am) for spin in range(4))
        g1 &= np.allclose(A[0::4, 2::4], 0) and np.allclose(A[2::4, 0::4], 0)
        g2 = np.allclose(np.linalg.matrix_power(Sp, Ls), -m * np.eye(Ls)) and \
            np.allclose(np.linalg.matrix_power(Sm, Ls), -m * np.eye(Ls))
        err = max(abs(Ap @ closed_form_inverse(Sp, Ls, dplus, dminus, m) - np.eye(Ls)).max(),
                  abs(Am @ closed_form_inverse(Sm, Ls, dplus, dminus, m) - np.eye(Ls)).max())
        g3 = err < 1e-13
        print(f"{'PASS' if g1 and g2 and g3 else 'FAIL'}  Ls={Ls:2d} b={b} c={c} M5={M5} m={m}: "
              f"blocks {g1}, S^Ls=-m {g2}, |A A^-1 - 1| = {err:.1e}")
        ok &= bool(g1 and g2 and g3)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
