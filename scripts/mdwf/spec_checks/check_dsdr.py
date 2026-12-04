#!/usr/bin/env python3
"""
Checks of the DSDR factor of the MDWF HMC (MDWFDSDRFermionActions.h), dense matrices, NumPy only.

[H] HotQCD, Bazavov et al., arXiv:1205.3535v1 (PRD 86, 094503): Eq. (2) D_W(-M5) -> D_W(-M5 + i eps g5),
    Eq. (3) W = det[D_W(-M5+i eps_f g5)^+ D_W(-M5+i eps_f g5)] / det[same, eps_b] = det[D^+ D + eps_f^2] / det[D^+ D + eps_b^2].
[A] RBC/UKQCD arXiv:1411.7017v2 Eq. (1): D_W(M) = M + 4 - (1/2) D_hop.

Code (header of MDWFDSDRFermionActions.h): M(mu) = D_W(-M5) + i mu g5, even/odd with d = (4 - M5) + i mu g5,
Mhat = d - H_eo d^-1 H_oe (H = -(1/2) D_hop blocks), ratio factor
    S = phi^+ Mb^+ (Mf Mf^+)^-1 Mb phi,  heatbath phi = Mb^-1 Mf eta,
    force chi = (Mf Mf^+)^-1 Mb phi, dS = 2 Re[chi^+ dMb phi] - 2 Re[chi^+ dMf (Mf^+ chi)],
ladder eps_0 < ... < eps_k: prod of factors (eps_i, eps_i+1) telescopes to W(eps_0, eps_k).

Checks:
  1  M(mu) = D_W(-M5 + i mu g5) of [H] Eq. (2) (the twist enters as a mass term)
  2  M^+ M = D^+ D + mu^2 and M M^+ = D D^+ + mu^2 ([H] Eq. (3), second line), D gamma5-hermitian
  3  det(Mf Mf^+)/det(Mb Mb^+) = W of [H] Eq. (3) (both orderings)
  4  even/odd: det M = det d_oo det Mhat; |det Mhat_f|^2/|det Mhat_b|^2 = W * |det d_oo,b|^2/|det d_oo,f|^2 (constant)
  5  heatbath phi = Mb^-1 Mf eta gives S = eta^+ eta
  6  force formula = finite-difference derivative of S along a random gamma5-hermitian hopping direction
  7  ladder telescopes; negative control: W with eps_f, eps_b swapped is 1/W (not W)
"""
import sys

import numpy as np

rng = np.random.default_rng(20261203)


def setup(nh=3, ncol=2, M5=1.8):
    """nh sites per parity, spin x colour = 4 ncol; rows/cols ordered (even, odd)."""
    nsc = 4 * ncol
    dh = nh * nsc
    g5h = np.kron(np.eye(nh), np.kron(np.diag([1, 1, -1, -1]).astype(complex), np.eye(ncol)))
    g5 = np.kron(np.eye(2), g5h)
    A = (rng.normal(size=(dh, dh)) + 1j * rng.normal(size=(dh, dh))) / np.sqrt(dh)   # D_hop odd <- even
    B = g5h @ A.conj().T @ g5h                                                       # D_hop even <- odd
    Dhop = np.block([[np.zeros((dh, dh)), B], [A, np.zeros((dh, dh))]])
    return dict(dh=dh, g5=g5, g5h=g5h, Dhop=Dhop, M5=M5)


def DW(c, M, Dhop=None):
    """[A] Eq. (1): D_W(M) = M + 4 - (1/2) D_hop; M may be a matrix (mass term + twist)."""
    Dhop = c['Dhop'] if Dhop is None else Dhop
    I = np.eye(2 * c['dh'])
    return (M if np.ndim(M) == 2 else M * I) + 4 * I - 0.5 * Dhop


def schur(c, mu, Dhop=None):
    Dhop = c['Dhop'] if Dhop is None else Dhop
    dh, g5h = c['dh'], c['g5h']
    d = (4 - c['M5']) * np.eye(dh) + 1j * mu * g5h
    Heo, Hoe = -0.5 * Dhop[:dh, dh:], -0.5 * Dhop[dh:, :dh]
    return d - Heo @ np.linalg.solve(d, Hoe), d


def main():
    c = setup()
    g5, M5 = c['g5'], c['M5']
    I = np.eye(2 * c['dh'])
    epsf, epsb = 0.02, 0.5
    D = DW(c, -M5)
    out = {}
    # 1
    for mu in (epsf, epsb):
        out[f'1 D_W(-M5) + i mu g5 = D_W(-M5 + i mu g5), mu={mu}'] = np.abs(
            (D + 1j * mu * g5) - DW(c, -M5 * I + 1j * mu * g5)).max()
    out['  D_W gamma5-hermitian'] = np.abs(D - g5 @ D.conj().T @ g5).max()
    # 2
    for mu in (epsf, epsb):
        Mm = D + 1j * mu * g5
        out[f'2 M^+M = D^+D + mu^2, mu={mu}'] = np.abs(Mm.conj().T @ Mm - D.conj().T @ D - mu ** 2 * I).max()
        out[f'2 MM^+ = DD^+ + mu^2, mu={mu}'] = np.abs(Mm @ Mm.conj().T - D @ D.conj().T - mu ** 2 * I).max()
    # 3
    Mf, Mb = D + 1j * epsf * g5, D + 1j * epsb * g5
    DD = D.conj().T @ D
    logW = np.linalg.slogdet(DD + epsf ** 2 * I)[1] - np.linalg.slogdet(DD + epsb ** 2 * I)[1]
    l1 = np.linalg.slogdet(Mf.conj().T @ Mf)[1] - np.linalg.slogdet(Mb.conj().T @ Mb)[1]
    l2 = np.linalg.slogdet(Mf @ Mf.conj().T)[1] - np.linalg.slogdet(Mb @ Mb.conj().T)[1]
    out['3 log det ratio (M^+M) - log W'] = abs(l1 - logW)
    out['3 log det ratio (MM^+) - log W'] = abs(l2 - logW)
    # 4
    Hf, df = schur(c, epsf)
    Hb, db = schur(c, epsb)
    dh = c['dh']
    for mu, Mm, Hm, dm in ((epsf, Mf, Hf, df), (epsb, Mb, Hb, db)):
        out[f'4 det M = det d_oo det Mhat, mu={mu} (log)'] = abs(
            np.log(np.linalg.det(Mm)) - np.log(np.linalg.det(dm) * np.linalg.det(Hm)))
    lhat = 2 * (np.log(abs(np.linalg.det(Hf))) - np.log(abs(np.linalg.det(Hb))))
    lconst = 2 * (np.log(abs(np.linalg.det(db))) - np.log(abs(np.linalg.det(df))))
    out['4 even/odd ratio = W x const (log)'] = abs(lhat - (logW + lconst))
    # 5
    eta = rng.normal(size=dh) + 1j * rng.normal(size=dh)
    phi = np.linalg.solve(Hb, Hf @ eta)

    def S(Hf_, Hb_, phi_):
        v = Hb_ @ phi_
        return np.real(v.conj() @ np.linalg.solve(Hf_ @ Hf_.conj().T, v))

    out['5 S(heatbath phi) = eta^+ eta (rel)'] = abs(S(Hf, Hb, phi) - np.real(eta.conj() @ eta)) / np.real(eta.conj() @ eta)
    # 6: direction X in hopping space (keeps the gamma5-hermitian structure), central difference
    cX = setup()
    X = cX['Dhop']
    t = 1e-5
    Sp = S(schur(c, epsf, c['Dhop'] + t * X)[0], schur(c, epsb, c['Dhop'] + t * X)[0], phi)
    Sm = S(schur(c, epsf, c['Dhop'] - t * X)[0], schur(c, epsb, c['Dhop'] - t * X)[0], phi)
    fd = (Sp - Sm) / (2 * t)
    dHf = (schur(c, epsf, c['Dhop'] + t * X)[0] - schur(c, epsf, c['Dhop'] - t * X)[0]) / (2 * t)
    dHb = (schur(c, epsb, c['Dhop'] + t * X)[0] - schur(c, epsb, c['Dhop'] - t * X)[0]) / (2 * t)
    chi = np.linalg.solve(Hf @ Hf.conj().T, Hb @ phi)
    an = 2 * np.real(chi.conj() @ dHb @ phi) - 2 * np.real(chi.conj() @ dHf @ (Hf.conj().T @ chi))
    out['6 force formula vs finite difference (rel)'] = abs(an - fd) / abs(fd)
    # 7
    eps = [0.02, 0.07, 0.18, 0.5]
    lw = lambda a, b: np.linalg.slogdet(DD + a ** 2 * I)[1] - np.linalg.slogdet(DD + b ** 2 * I)[1]
    out['7 ladder 0.02:0.07:0.18:0.5 telescopes (log)'] = abs(sum(lw(eps[i], eps[i + 1]) for i in range(3)) - logW)
    out['  control: swapped eps, |log W_swapped - log W|'] = abs(lw(epsb, epsf) - logW)

    ok = True
    for k, v in out.items():
        info = k.startswith('  ') and 'hermitian' not in k
        tol = 1e-6 if k.startswith('6') else 1e-10
        good = info or v < tol
        ok = ok and good
        print(f'  {k:52s} {v:.3e}' + ('' if info else ('  ok' if good else '  FAIL')))
    print('ALL PASS' if ok else 'SOME FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
