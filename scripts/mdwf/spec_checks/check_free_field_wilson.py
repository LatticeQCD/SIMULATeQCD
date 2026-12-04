#!/usr/bin/env python3
"""
Free-field check of the Wilson kernel.

Source: RBC/UKQCD, T. Blum et al., arXiv:1411.7017, Sec. II.A:
  Eq. (1)  D_W(M) = M + 4 - (1/2) D_hop
  Eq. (2)  D_hop  = (1 - g_mu) U_mu(x) delta_{x+mu,y} + (1 + g_mu) U_mu^+(y) delta_{x-mu,y}
With U = 1 and psi(x) = e^{i p x} u, Eq. (1)-(2) give the analytic momentum-space form
  D_W(p) = (M + 4 - sum_mu cos p_mu) + i sum_mu g_mu sin p_mu .

Two checks:
  1. the stencil of Eqs. (1)-(2) applied to a plane wave equals the analytic D_W(p);
  2. the same on an explicit small lattice (4^4, periodic, U = 1): the real-space operator built from
     Eqs. (1)-(2) is applied to e^{ipx} u for an allowed momentum and compared with D_W(p) u,
     and gamma5-hermiticity g5 D_W g5 = D_W^+ is checked on that lattice.
The hopping term of the code is out = -(1/2) D_hop psi; the diagonal (4 + M) is separate.
M = -M5 (M5 = 1.8 in production).

Usage: python3 check_free_field_wilson.py      (exit code 0 = pass)
"""
import itertools
import sys

import numpy as np

from check_gamma_basis import GAMMA, GAMMA5

M = -1.8


def dw_momentum(p):
    one = np.eye(4)
    return (M + 4 - np.cos(p).sum()) * one + 1j * sum(GAMMA[mu + 1] * np.sin(p[mu]) for mu in range(4))


def dw_stencil_on_plane_wave(p):
    """(M + 4) - (1/2) sum_mu [(1 - g_mu) e^{+i p_mu} + (1 + g_mu) e^{-i p_mu}] (U = 1)."""
    one = np.eye(4)
    hop = sum((one - GAMMA[mu + 1]) * np.exp(1j * p[mu]) + (one + GAMMA[mu + 1]) * np.exp(-1j * p[mu])
              for mu in range(4))
    return (M + 4) * one - 0.5 * hop


def dw_real_space(L):
    """Dense D_W on an L^4 periodic lattice with U = 1, spin-major index (site, spin)."""
    sites = list(itertools.product(range(L), repeat=4))
    index = {x: n for n, x in enumerate(sites)}
    n = len(sites)
    one = np.eye(4)
    D = np.zeros((4 * n, 4 * n), dtype=complex)
    for x in sites:
        i = index[x]
        D[4 * i:4 * i + 4, 4 * i:4 * i + 4] += (M + 4) * one
        for mu in range(4):
            xp = list(x); xp[mu] = (xp[mu] + 1) % L
            xm = list(x); xm[mu] = (xm[mu] - 1) % L
            jp, jm = index[tuple(xp)], index[tuple(xm)]
            D[4 * i:4 * i + 4, 4 * jp:4 * jp + 4] += -0.5 * (one - GAMMA[mu + 1])
            D[4 * i:4 * i + 4, 4 * jm:4 * jm + 4] += -0.5 * (one + GAMMA[mu + 1])
    return D, sites


def main():
    ok = True
    rng = np.random.default_rng(1411)
    for _ in range(5):
        p = rng.uniform(-np.pi, np.pi, 4)
        good = np.allclose(dw_stencil_on_plane_wave(p), dw_momentum(p), atol=1e-14)
        ok &= good
    print(f"{'PASS' if ok else 'FAIL'}  stencil on plane wave = (M+4-sum cos p) + i sum g sin p (5 random p)")

    L = 4
    D, sites = dw_real_space(L)
    k = np.array([1, 0, 3, 2])
    p = 2 * np.pi * k / L
    u = rng.normal(size=4) + 1j * rng.normal(size=4)
    psi = np.concatenate([np.exp(1j * p @ np.array(x)) * u for x in sites])
    expect = np.concatenate([np.exp(1j * p @ np.array(x)) * (dw_momentum(p) @ u) for x in sites])
    good = np.allclose(D @ psi, expect, atol=1e-12)
    print(f"{'PASS' if good else 'FAIL'}  {L}^4 lattice: D_W e^(ipx) u = D_W(p) e^(ipx) u")
    ok &= good

    G5 = np.kron(np.eye(len(sites)), GAMMA5)
    good = np.allclose(G5 @ D @ G5, D.conj().T, atol=1e-13)
    print(f"{'PASS' if good else 'FAIL'}  {L}^4 lattice: g5 D_W g5 = D_W^+")
    ok &= good
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
