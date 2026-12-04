#!/usr/bin/env python3
"""
Spec 3 check: residual-mass correlators of Mobius domain-wall fermions (dense matrices, NumPy only).

[A] RBC/UKQCD, arXiv:1411.7017: Eqs. (1)-(7) operator, physical quark fields, linear system; Eq. (35) m_res ratio;
    Eqs. (A46), (A54) 4D propagator and Ward identity with the J5q midpoint defect.
[B] Blum et al., arXiv:hep-lat/0007038: Eq. (4) quark fields, Eq. (8) J5, Eq. (9) J5q (s = 0 ... Ls-1),
    Eq. (10) axial Ward identity, Eq. (77) m_res ratio.

Code conventions (MDWFResidualMass.h), s = 0 ... Ls-1, P+ = (1 + g5)/2 = upper components (chiral basis):
    source  b = I_u eta: P+ eta on s = 0, P- eta on s = Ls-1; the code solves M psi = D- b, M = D- D5
    q   = P- psi(0) + P+ psi(Ls-1)                  C_PP(x)  = sum_a |q_a(x)|^2
    p   = P+ psi(Ls/2-1) + P- psi(Ls/2)             C_J5q(x) = sum_a |p_a(x)|^2

Checks:
  A  M^-1 D- I_u = D5^-1 I_u                          ([A] Eq. (7): the D- import cancels)
  B  code source / sink = <psi qbar>, q of [A] Eq. (6) = [B] Eq. (4)
  C  gamma5-R5 hermiticity: <q(y) qbar_mid(x)> = g5 <q_mid(x) qbar(y)>^+ g5, and S = <q qbar> is g5-hermitian
  D  Wick contractions of [B] Eqs. (8), (9) for a non-singlet pair equal -C_PP, -C_J5q of the code (point source)
  E  integrated Ward identity ([A] Eq. (A54), [B] Eq. (10)), summed over all x and over the source:
     m Tr[S S^+] + Tr[S_mw S_mw^+] = Re Tr S  (S_mw = <q_mid qbar>) -- checks the normalisation of J5q
  F  same identities at b5 = 1 (Shamir) and for several masses
"""
import sys

import numpy as np

rng = np.random.default_rng(20261203)


def setup(nsite=3, ncol=2, Ls=6, b5=1.5, m=0.04):
    nsc = 4 * ncol
    d = nsite * nsc
    g5s = np.diag([1, 1, -1, -1]).astype(complex)                 # chiral basis: P+ = upper two spins
    g5 = np.kron(np.eye(nsite), np.kron(g5s, np.eye(ncol)))
    Pp, Pm = 0.5 * (np.eye(d) + g5), 0.5 * (np.eye(d) - g5)
    # generic gamma5-hermitian kernel D_W = g5 H, H hermitian, shifted so that D5 is well conditioned
    X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = 0.3 * (X + X.conj().T) / np.sqrt(d) + 0.8 * g5
    DW = g5 @ H
    c5 = b5 - 1.0
    Dp = b5 * DW + np.eye(d)
    Dm = np.eye(d) - c5 * DW
    Dt = np.linalg.solve(Dm, Dp)
    # [A] Eq. (4), s = 0 ... Ls-1
    D5 = np.zeros((Ls * d, Ls * d), complex)
    blk = lambda s, t: (slice(s * d, (s + 1) * d), slice(t * d, (t + 1) * d))
    for s in range(Ls):
        D5[blk(s, s)] = Dt
        if s + 1 < Ls:
            D5[blk(s, s + 1)] = -Pm
        if s - 1 >= 0:
            D5[blk(s, s - 1)] = -Pp
    D5[blk(0, Ls - 1)] = m * Pp
    D5[blk(Ls - 1, 0)] = m * Pm
    Dm5 = np.kron(np.eye(Ls), Dm)
    return dict(d=d, Ls=Ls, g5=g5, Pp=Pp, Pm=Pm, DW=DW, D5=D5, Dm5=Dm5, m=m, nsc=nsc, nsite=nsite, b5=b5)


def slice_op(S, Ls, d, parts):
    """d x (Ls d) matrix picking sum_k P_k psi(s_k) (a 4D field from 5D slices)."""
    E = np.zeros((d, Ls * d), complex)
    for s, P in parts:
        E[:, s * d:(s + 1) * d] += P
    return E


def run(**kw):
    c = setup(**kw)
    d, Ls, g5, Pp, Pm, m = c['d'], c['Ls'], c['g5'], c['Pp'], c['Pm'], c['m']
    G = np.linalg.inv(c['D5'])                                    # <psi psibar> for S5 = psibar D5 psi, [A] Eq. (3)
    h = Ls // 2
    E = slice_op(None, Ls, d, [(0, Pm), (Ls - 1, Pp)])            # q    = P- psi(0) + P+ psi(Ls-1)
    Iu = slice_op(None, Ls, d, [(0, Pp), (Ls - 1, Pm)]).T         # qbar = psibar(Ls-1) P- + psibar(0) P+  -> G Iu
    Emid = slice_op(None, Ls, d, [(h - 1, Pp), (h, Pm)])          # q_mid    = P+ psi(Ls/2-1) + P- psi(Ls/2)
    Imid = slice_op(None, Ls, d, [(h - 1, Pm), (h, Pp)]).T        # qbar_mid = psibar(Ls/2-1) P- + psibar(Ls/2) P+
    out = {}

    # A: the code's solve M psi = D- b, M = D- D5
    M = c['Dm5'] @ c['D5']
    psi_code = np.linalg.solve(M, c['Dm5'] @ Iu)
    out['A |M^-1 D- I_u - D5^-1 I_u|'] = np.abs(psi_code - G @ Iu).max()

    # B: [B] Eq. (9) written as qbar_mid g5 q_mid (operator identity on the projector algebra)
    J5q_proj = Imid @ g5 @ Emid                                   # coefficient matrix psibar_s ... psi_t
    J5q_ref = np.zeros((Ls * d, Ls * d), complex)
    J5q_ref[(h - 1) * d:h * d, h * d:(h + 1) * d] = -Pm           # -psibar(Ls/2-1) P_L psi(Ls/2)
    J5q_ref[h * d:(h + 1) * d, (h - 1) * d:h * d] = Pp            # +psibar(Ls/2) P_R psi(Ls/2-1)
    out['B qbar_mid g5 q_mid = [B] Eq. (9)'] = np.abs(J5q_proj - J5q_ref).max()
    J5_proj = Iu @ g5 @ E
    J5_ref = np.zeros((Ls * d, Ls * d), complex)
    J5_ref[(Ls - 1) * d:, :d] = -Pm                               # -psibar(Ls-1) P_L psi(0)
    J5_ref[:d, (Ls - 1) * d:] = Pp                                # +psibar(0) P_R psi(Ls-1)
    out['B qbar g5 q = [B] Eq. (8)'] = np.abs(J5_proj - J5_ref).max()

    S = E @ G @ Iu                                                # <q qbar>
    Smw = Emid @ G @ Iu                                           # <q_mid qbar>
    Swm = E @ G @ Imid                                            # <q qbar_mid>
    # C: gamma5-R5 hermiticity
    out['C S = g5 S^+ g5'] = np.abs(S - g5 @ S.conj().T @ g5).max()
    out['C S_wm = g5 S_mw^+ g5'] = np.abs(Swm - g5 @ Smw.conj().T @ g5).max()

    # D: Wick contractions, point source at site y = 0, sink sites x; non-singlet: <O1(x) O2(0)> = -tr[G1 S(x,0) G2 S(0,x)]
    nsc = c['nsc']
    blk = lambda A, x, y: A[x * nsc:(x + 1) * nsc, y * nsc:(y + 1) * nsc]
    g = g5[:nsc, :nsc]
    devPP = devJ5q = 0.0
    for x in range(c['nsite']):
        wPP = -np.trace(g @ blk(S, x, 0) @ g @ blk(S, 0, x))
        wJ5q = -np.trace(g @ blk(Smw, x, 0) @ g @ blk(Swm, 0, x))
        code_PP = np.sum(np.abs(blk(S, x, 0)) ** 2)               # sum over source components a and sink spin-colour
        code_J5q = np.sum(np.abs(blk(Smw, x, 0)) ** 2)
        devPP = max(devPP, abs(wPP + code_PP) / code_PP)
        devJ5q = max(devJ5q, abs(wJ5q + code_J5q) / code_J5q)
    out['D Wick <J5 J5> = -C_PP (rel)'] = devPP
    out['D Wick <J5q J5> = -C_J5q (rel)'] = devJ5q

    # E: integrated Ward identity, whole lattice and all sources
    lhs = m * np.trace(S @ S.conj().T).real + np.trace(Smw @ Smw.conj().T).real
    rhs = np.trace(S).real
    out['E m Tr SS^+ + Tr S_mw S_mw^+ = Re Tr S (rel)'] = abs(lhs - rhs) / abs(rhs)
    out['  (size of the J5q term relative to the m term)'] = (np.trace(Smw @ Smw.conj().T).real
                                                             / (m * np.trace(S @ S.conj().T).real))
    # negative controls (must NOT satisfy E): midpoint shifted by one slice, projectors swapped
    for label, parts in (('shifted (Ls/2, Ls/2+1)', [(h, Pp), (h + 1, Pm)]),
                         ('swapped projectors', [(h - 1, Pm), (h, Pp)])):
        Sx = slice_op(None, Ls, d, parts) @ G @ Iu
        bad = m * np.trace(S @ S.conj().T).real + np.trace(Sx @ Sx.conj().T).real
        out[f'  control, {label}: rel. violation of E'] = abs(bad - rhs) / abs(rhs)
    return out


def main():
    tol = 1e-12
    ok = True
    for kw in (dict(), dict(b5=1.0), dict(b5=2.0, m=0.3), dict(Ls=8, m=0.01), dict(Ls=4, b5=2.5)):
        print(f'--- {kw or "default (Ls 6, b5 1.5, m 0.04)"}')
        for k, v in run(**kw).items():
            info = k.startswith('  ')
            good = info or v < tol
            ok = ok and good
            print(f'  {k:52s} {v:.3e}' + ('' if info else ('  ok' if good else '  FAIL')))
    print('ALL PASS' if ok else 'SOME FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
