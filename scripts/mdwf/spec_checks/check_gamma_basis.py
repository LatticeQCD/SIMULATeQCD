#!/usr/bin/env python3
"""
Check of the gamma-matrix convention of the MDWF Wilson kernel.

The basis is a convention (not taken from arXiv:1411.7017, which does not fix
one). It is the chiral basis used by all existing MDWF outputs. Checks:
  - Clifford algebra {g_mu, g_nu} = 2 delta_{mu nu},
  - hermiticity g_mu^+ = g_mu,
  - g5 = g1 g2 g3 g4 (index 1..4 = x, y, z, t), g5 hermitian, g5^2 = 1,
  - g5 anticommutes with every g_mu,
  - P_+ + P_- = 1, P_+ P_- = 0 for P_pm = (1 pm g5)/2.

Usage: python3 check_gamma_basis.py      (exit code 0 = pass)
"""
import sys

import numpy as np

I = 1j
GAMMA = {
    1: np.array([[0, 0, 0, I], [0, 0, I, 0], [0, -I, 0, 0], [-I, 0, 0, 0]]),
    2: np.array([[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=complex),
    3: np.array([[0, 0, I, 0], [0, 0, 0, -I], [-I, 0, 0, 0], [0, I, 0, 0]]),
    4: np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=complex),
}
GAMMA5 = np.diag([1, 1, -1, -1]).astype(complex)


def main():
    one = np.eye(4)
    checks = []
    checks.append(("Clifford algebra", all(
        np.allclose(GAMMA[a] @ GAMMA[b] + GAMMA[b] @ GAMMA[a], 2 * (a == b) * one)
        for a in GAMMA for b in GAMMA)))
    checks.append(("g_mu hermitian", all(np.allclose(g, g.conj().T) for g in GAMMA.values())))
    checks.append(("g5 = g1 g2 g3 g4", np.allclose(GAMMA[1] @ GAMMA[2] @ GAMMA[3] @ GAMMA[4], GAMMA5)))
    checks.append(("g5 hermitian, g5^2 = 1", np.allclose(GAMMA5, GAMMA5.conj().T) and np.allclose(GAMMA5 @ GAMMA5, one)))
    checks.append(("g5 anticommutes with g_mu", all(np.allclose(GAMMA5 @ g + g @ GAMMA5, 0) for g in GAMMA.values())))
    pp, pm = (one + GAMMA5) / 2, (one - GAMMA5) / 2
    checks.append(("P+ + P- = 1, P+ P- = 0", np.allclose(pp + pm, one) and np.allclose(pp @ pm, 0)))
    ok = True
    for name, passed in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
        ok &= bool(passed)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
