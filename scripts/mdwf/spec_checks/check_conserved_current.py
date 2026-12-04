#!/usr/bin/env python3
"""
Checks of the Mobius conserved vector and axial currents of MDWFPionDynamics.h (dense matrices, NumPy only).

[A] RBC/UKQCD, arXiv:1411.7017v2: Eq. (1) D_W, Eqs. (4), (5), (7) operator and linear system, App. A.2:
    Eqs. (A24), (A25) Wilson current, (A42) conserved vector current, (A46)-(A50) construction from the 5D solution
    with the source eliminating the contact term, (A51)-(A53) axial current (Gamma(s) = -1 for s < Ls/2),
    Eq. (A54) Ward identity  Delta^-_mu <A_mu(y) ...> = <2 m P(y) + 2 J5q(y) ...>.
[BNO] R. C. Brower, H. Neff, K. Orginos, arXiv:1206.5214v2, Sec. 6: Eq. (6.14) Mobius 5D vector current
    b Psibar_s V Psi_s + c Psibar_s V P_- Psi_s+1 + c Psibar_s V P_+ Psi_s-1 (+ mass boundary terms), Eq. (6.11)
    4D current = sum over s, Eqs. (6.16)ff axial current from the split at Ls/2.
[FS] V. Furman, Y. Shamir, hep-lat/9405004, Eq. (2.21): the c = 0 case.

Code (MDWFPionDynamics.h, MDWFPionConservedKernel), transcribed independently here:
    psi_jc = 5D solution of M psi = D_- I_u eta_jc (eta_jc = point source, spin j, colour c; as MDWFResidualMass.h)
    Q(k) = psi(k) (0 <= k < Ls),  Q(-1) = -m psi(Ls-1) + eta,  Q(Ls) = -m psi(0) + eta
    Y(a) = b Q(a) + c [P_+ Q(a-1) + P_- Q(a+1)]
    B_jj'(x, mu) = sum_c sum_s w_s (-1/(2(b+c))) { <Y_j(Ls-1-s)(x), g5 (1 - g_mu) U_mu(x) Y_j'(s)(x+mu)>
                                                  - <U_mu(x) Y_j(Ls-1-s)(x+mu), g5 (1 + g_mu) Y_j'(s)(x)> }
    w_s = +1 (vector), w_s = -1 for s < Ls/2 and +1 otherwise (axial); channel value tr[B X g5] for source X.
    PP(y) = sum |q|^2, q = P_- psi(0) + P_+ psi(Ls-1);  J5qP(y) = sum |P_+ psi(Ls/2-1) + P_- psi(Ls/2)|^2.

Checks (per site y, 2 x 2 x 2 x 4 lattice with random SU(3) links, antiperiodic t):
  1  the extended field obeys the homogeneous 5D equation D_W Y(s) + Q(s) - P_- Q(s+1) - P_+ Q(s-1) = 0 (all s)
  2  vector current conserved: sum_mu [V_mu(y) - V_mu(y-mu)] = 0 for source X = g5, gT, 1, gX g5 ([A] (A42), [BNO] (6.11))
  3  axial Ward identity with X = g5: sum_mu [A_mu(y) - A_mu(y-mu)] = 2 m PP(y) + 2 J5qP(y) for y != x0 ([A] Eq. (A54));
     at y = x0 the contact term -2 Re tr S(x0, x0) (its size follows from the integrated identity of check_mres.py);
     hence A0cP(t) - A0cP(t-1) = 2 [m PP(t) + J5qP(t)] for t != t0, as logged by the code
  4  the same for Shamir (b = 1, c = 0, [FS]), and for b5 = 2.0 (c = 1), Ls = 6, another mass
  negative controls (must fail): normalisation 1/(b-c) instead of 1/(b+c), split at Ls/2 - 1, no source terms.
"""
import itertools
import sys

import numpy as np

rng = np.random.default_rng(20261203)
I = 1j
GAM = {0: np.array([[0, 0, 0, I], [0, 0, I, 0], [0, -I, 0, 0], [-I, 0, 0, 0]]),
       1: np.array([[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=complex),
       2: np.array([[0, 0, I, 0], [0, 0, 0, -I], [-I, 0, 0, 0], [0, I, 0, 0]]),
       3: np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=complex)}   # x, y, z, t
G5 = np.diag([1, 1, -1, -1]).astype(complex)
PP4, PM4 = (np.eye(4) + G5) / 2, (np.eye(4) - G5) / 2


def su3():
    z = (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    q = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    return q / np.linalg.det(q) ** (1 / 3)


class Lattice:
    def __init__(self, dims=(2, 2, 2, 4)):
        self.dims = dims
        self.sites = list(itertools.product(*[range(n) for n in dims]))
        self.idx = {x: i for i, x in enumerate(self.sites)}
        self.V = len(self.sites)
        self.U = {(x, mu): su3() for x in self.sites for mu in range(4)}
        for x in self.sites:                         # antiperiodic fermion BCs in t: phase on the last t links
            if x[3] == dims[3] - 1:
                self.U[(x, 3)] = -self.U[(x, 3)]

    def up(self, x, mu):
        y = list(x)
        y[mu] = (y[mu] + 1) % self.dims[mu]
        return tuple(y)

    def dn(self, x, mu):
        y = list(x)
        y[mu] = (y[mu] - 1) % self.dims[mu]
        return tuple(y)

    def DW(self, M):
        """[A] Eq. (1), SIMULATeQCD layout: dof = 12 site + 3 spin + colour."""
        n = 12 * self.V
        D = (4 + M) * np.eye(n, dtype=complex)
        for x in self.sites:
            i = self.idx[x]
            for mu in range(4):
                f, b = self.idx[self.up(x, mu)], self.idx[self.dn(x, mu)]
                D[12 * i:12 * i + 12, 12 * f:12 * f + 12] += -0.5 * np.kron(np.eye(4) - GAM[mu], self.U[(x, mu)])
                D[12 * i:12 * i + 12, 12 * b:12 * b + 12] += -0.5 * np.kron(np.eye(4) + GAM[mu],
                                                                         self.U[(self.dn(x, mu), mu)].conj().T)
        return D


def spin_op(lat, S):
    return np.kron(np.eye(lat.V), np.kron(S, np.eye(3)))


def solve(lat, M5, m, b, Ls):
    """psi[j, c] = 5D solution (Ls, 12 V) of M psi = D_- I_u eta, [A] Eqs. (4), (5), (7)."""
    c = b - 1.0
    n = 12 * lat.V
    DW = lat.DW(-M5)
    Dp, Dm = b * DW + np.eye(n), np.eye(n) - c * DW
    Pp, Pm = spin_op(lat, PP4), spin_op(lat, PM4)
    Mbig = np.zeros((Ls * n, Ls * n), complex)
    blk = lambda s, t: (slice(s * n, (s + 1) * n), slice(t * n, (t + 1) * n))
    for s in range(Ls):
        Mbig[blk(s, s)] = Dp
        if s + 1 < Ls:
            Mbig[blk(s, s + 1)] = -Dm @ Pm
        if s > 0:
            Mbig[blk(s, s - 1)] = -Dm @ Pp
    Mbig[blk(0, Ls - 1)] = m * Dm @ Pp
    Mbig[blk(Ls - 1, 0)] = m * Dm @ Pm
    return DW, Pp, Pm, Mbig, Dm


def measure(lat, M5, m, b, Ls, x0, norm='b+c', split=None, source_terms=True):
    c = b - 1.0
    n = 12 * lat.V
    DW, Pp, Pm, Mbig, Dm = solve(lat, M5, m, b, Ls)
    split = Ls // 2 if split is None else split
    i0 = lat.idx[x0]
    rhs = np.zeros((Ls * n, 12), complex)
    etas = np.zeros((n, 12), complex)
    for j in range(4):
        for col in range(3):
            e = np.zeros(n, complex)
            e[12 * i0 + 3 * j + col] = 1
            etas[:, 3 * j + col] = e
            rhs[:n, 3 * j + col] = Dm @ (Pp @ e)
            rhs[(Ls - 1) * n:, 3 * j + col] = Dm @ (Pm @ e)
    psi = np.linalg.solve(Mbig, rhs).reshape(Ls, n, 12)        # psi[s, dof, column]
    eta = etas if source_terms else 0 * etas
    Q = np.zeros((Ls + 2, n, 12), complex)                    # Q[k + 1] = Q(k), k = -1 ... Ls
    Q[1:Ls + 1] = psi
    Q[0] = -m * psi[Ls - 1] + eta
    Q[Ls + 1] = -m * psi[0] + eta
    Y = np.array([b * Q[a + 1] + c * (Pp @ Q[a] + Pm @ Q[a + 2]) for a in range(Ls)])
    # check 1: homogeneous 5D equation of the extended field
    hom = max(np.abs(DW @ Y[s] + Q[s + 1] - Pm @ Q[s + 2] - Pp @ Q[s]).max() for s in range(Ls))
    # local densities
    q = Pm @ psi[0] + Pp @ psi[Ls - 1]
    p = Pp @ psi[Ls // 2 - 1] + Pm @ psi[Ls // 2]
    PP = np.array([np.sum(np.abs(q[12 * i:12 * i + 12]) ** 2) for i in range(lat.V)])
    J5 = np.array([np.sum(np.abs(p[12 * i:12 * i + 12]) ** 2) for i in range(lat.V)])
    pref = -0.5 / ((b + c) if norm == 'b+c' else (b - c))
    # B[mu][site][w] = 4 x 4 (j, j'), summed over source colour
    B = {(mu, w): np.zeros((lat.V, 4, 4), complex) for mu in range(4) for w in ('lo', 'hi')}
    sp = lambda v, i: v[12 * i:12 * i + 12]                   # (12, columns) block of one site
    for x in lat.sites:
        i = lat.idx[x]
        for mu in range(4):
            k = lat.idx[lat.up(x, mu)]
            Ub = np.kron(np.eye(4), lat.U[(x, mu)])
            A1 = np.kron(G5 @ (np.eye(4) - GAM[mu]), np.eye(3)) @ Ub
            A2 = np.kron(G5 @ (np.eye(4) + GAM[mu]), np.eye(3))
            for s in range(Ls):
                sr = Ls - 1 - s
                left_x, left_n = sp(Y[sr], i), Ub @ sp(Y[sr], k)
                right_n, right_x = A1 @ sp(Y[s], k), A2 @ sp(Y[s], i)
                M12 = pref * (left_x.conj().T @ right_n - left_n.conj().T @ right_x)   # (12, 12) columns (j c, j' c')
                Bj = sum(M12[3 * np.arange(4)[:, None] + col, 3 * np.arange(4)[None, :] + col] for col in range(3))
                B[(mu, 'lo' if s < split else 'hi')][i] += Bj
    trS = np.trace(q[12 * i0:12 * i0 + 12]).real                 # Re tr S(x0, x0), spin and colour
    return dict(PP=PP, J5=J5, B=B, hom=hom, i0=i0, trS=trS)


def channel(r, mu, X, axial):
    Bmu = r['B'][(mu, 'hi')] - r['B'][(mu, 'lo')] if axial else r['B'][(mu, 'hi')] + r['B'][(mu, 'lo')]
    R = X @ G5
    return np.array([np.trace(Bmu[i] @ R) for i in range(Bmu.shape[0])])


def divergence(lat, r, X, axial):
    cur = {mu: channel(r, mu, X, axial) for mu in range(4)}
    return np.array([sum(cur[mu][lat.idx[x]] - cur[mu][lat.idx[lat.dn(x, mu)]] for mu in range(4))
                     for x in lat.sites])


def run(lat, M5=1.8, m=0.05, b=1.5, Ls=4, x0=(1, 0, 1, 2), **kw):
    r = measure(lat, M5, m, b, Ls, x0, **kw)
    out = {'hom': r['hom']}
    scale = np.abs(2 * m * r['PP']).max()
    vmax = 0.0
    for X in (G5, GAM[3], np.eye(4), GAM[0] @ G5):
        vmax = max(vmax, np.abs(divergence(lat, r, X, False)).max())
    out['vector'] = vmax / scale
    dA = divergence(lat, r, G5, True)
    contact = np.zeros(lat.V)
    contact[r['i0']] = -2 * r['trS']
    off = np.arange(lat.V) != r['i0']
    out['axial'] = np.abs(dA - 2 * (m * r['PP'] + r['J5']))[off].max() / scale
    out['contact'] = abs(dA[r['i0']] - 2 * (m * r['PP'][r['i0']] + r['J5'][r['i0']]) + 2 * r['trS']) / scale
    out['slices'] = max(abs(sum((dA - 2 * (m * r['PP'] + r['J5']))[lat.idx[x]] for x in lat.sites if x[3] == t))
                        for t in range(lat.dims[3]) if t != x0[3]) / scale
    out['J5q/mPP'] = np.abs(r['J5']).max() / np.abs(m * r['PP']).max()
    return out


def main():
    lat = Lattice()
    ok = True
    tol = 1e-10
    cases = [('Mobius b5 = 1.5, Ls = 4, m = 0.05', dict()),
             ('Shamir b5 = 1 (c = 0), Ls = 4', dict(b=1.0)),
             ('Mobius b5 = 2.0, Ls = 6, m = 0.1', dict(b=2.0, Ls=6, m=0.1)),
             ('Mobius b5 = 1.5, Ls = 4, other source x0 = (0,1,0,3)', dict(x0=(0, 1, 0, 3)))]
    for name, kw in cases:
        print(f'--- {name}')
        o = run(lat, **kw)
        for k, label in (('hom', '1 homogeneous 5D equation of Q, Y'),
                         ('vector', '2 sum_mu Delta^- V_mu (rel. to 2m PP)'),
                         ('axial', '3 axial WI, every site y != x0 (rel)'),
                         ('contact', '3 at y = x0: contact term -2 Re tr S(x0,x0) (rel)'),
                         ('slices', '3 time-slice sums, t != t0 (code log, rel)')):
            good = o[k] < tol
            ok = ok and good
            print(f'  {label:52s} {o[k]:.3e}  {"ok" if good else "FAIL"}')
        print(f'    (J5qP / m PP, size of the defect term: {o["J5q/mPP"]:.2e})')
    print('--- negative controls (must FAIL the Ward identities)')
    for name, kw in (('normalisation 1/(b-c)', dict(norm='b-c')),
                     ('axial split at Ls/2 - 1', dict(split=1)),
                     ('no source terms in Q(-1), Q(Ls)', dict(source_terms=False))):
        o = run(lat, **kw)
        bad = max(o['vector'], o['axial'], o['contact'])
        good = bad > 1e-3
        ok = ok and good
        print(f'  {name:52s} max violation {bad:.3e}  {"ok (fails)" if good else "FAIL (passes)"}')
    print('ALL PASS' if ok else 'SOME FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
