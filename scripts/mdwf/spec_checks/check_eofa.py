#!/usr/bin/env python3
"""
Exact one-flavour algorithm (EOFA) for Mobius DWF as implemented in MDWFEofaFermionAction.h, checked with dense
matrices for a generic gamma5-hermitian D_W (no SIMULATeQCD code):
  A. transcription of C. Jung, C. Kelly, R. D. Mawhinney, D. J. Murphy, arXiv:1706.05843, Eqs. (3), (4), (6)-(8),
     (10), (20), (57), (67)-(69) (index s = 0 ... Ls-1, d = 1/2, b5 = c + d, c5 = c - d);
  B. the 4D operator K of the code: boundary-mass changes are low-rank updates of M, det K = det M(m2) / det M(m1)
     (matrix determinant lemma), hermiticity, positivity, and the relation to 1706.05843 Eqs. (10), (21);
  C. the shifted-mass form of (K + s)^-1 used by the heatbath (Woodbury identity, 1706.05843 Eq. (28));
  D. the force: gamma5-R hermiticity of M and the derivative of S = phi^+ K phi against a finite difference;
  E. the 4D propagator E M(m)^-1 D_- I_u = (D_ov(m)^-1 - 1) / (1 - m), D_ov from arXiv:1411.7017 Eqs. (13), (23), (24).
"""
import sys
import numpy as np
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)   # spurious BLAS flags in slogdet
rng = np.random.default_rng(1706058)
ok = True
def report(name, err, tol):
    global ok
    good = bool(err < tol); ok &= good
    print(f"  {'PASS' if good else 'FAIL'}  {name}: {err:.3e} (tol {tol:.0e})")
def cplx(*s): return rng.normal(size=s) + 1j * rng.normal(size=s)

nsite, Ls = 3, 6
n4 = 4 * nsite; N = Ls * n4
M5, b5 = 1.8, 1.5
c5 = b5 - 1.0
cc, dd = (b5 + c5) / 2, (b5 - c5) / 2          # 1706.05843: b5 = c + d, c5 = c - d, d = 1/2
m1, m2 = 0.04, 0.7
g5 = np.kron(np.eye(nsite), np.diag([1., 1., -1., -1.])); I4 = np.eye(n4)
Pp, Pm = (I4 + g5) / 2, (I4 - g5) / 2
def g5herm(scale):                               # Z with Z^+ = g5 Z g5
    Y = cplx(n4, n4) * scale; return Y + g5 @ Y.conj().T @ g5
DW = (4.0 - M5) * I4 + g5herm(0.25)              # gamma5-hermitian D_W(-M5), generic
def kron_s(A, B): return np.kron(A, B)           # s index outer, 4D index inner
R5 = np.fliplr(np.eye(Ls)); E0 = np.zeros((Ls, Ls)); E0[0, 0] = 1
G5 = kron_s(np.eye(Ls), g5); R = kron_s(R5, I4)

# ---- the paper: Eqs. (3), (4), (7), (10), (57), (67)-(69) ----
def Lpm(m):
    Lp = np.zeros((Ls, Ls)); Lp[0, Ls - 1] = -m
    for s in range(1, Ls): Lp[s, s - 1] = 1.0
    return Lp, Lp.T
def L5(m):
    Lp, Lm = Lpm(m); return kron_s(Lp, Pp) + kron_s(Lm, Pm)
def D_DWF(m, DW=DW):                              # Eq. (3)
    return kron_s(np.eye(Ls), (cc + dd) * DW + I4) + kron_s(np.eye(Ls), (cc - dd) * DW - I4) @ L5(m)
def Dtilde(m):                                    # Eq. (7)
    return dd * (np.eye(N) - L5(m)) + cc * (np.eye(N) + L5(m))
def D_EOFA(m, DW=DW): return D_DWF(m, DW) @ np.linalg.inv(Dtilde(m))      # Eq. (6)
def H(m, DW=DW): return G5 @ R @ D_EOFA(m, DW)
den = lambda m: (cc + dd) ** Ls + m * (cc - dd) ** Ls
k = 2 * cc * (m2 - m1) * (cc + dd) ** (2 * Ls) / (den(m1) * den(m2))       # Eq. (67)
Om_p = np.array([(-1) ** (s + 1) * (cc - dd) ** (Ls - s - 1) / (cc + dd) ** (Ls - s) for s in range(Ls)])  # Eq. (68)
Om_m = np.array([(-1) ** s * (cc - dd) ** s / (cc + dd) ** (s + 1) for s in range(Ls)])                    # Eq. (69)
Wp, Wm = np.kron(Om_p[:, None], I4), np.kron(Om_m[:, None], I4)          # 4D -> 5D (column s' = 0)
Delta_p = k * kron_s(np.outer(Om_p, Om_p), I4)                            # Eq. (57)
Delta_m = k * kron_s(np.outer(Om_m, Om_m), I4)
PP, PM = kron_s(np.eye(Ls), Pp), kron_s(np.eye(Ls), Pm)
def M_EOFA(DW=DW):                                # Eq. (10)
    return (I4 - k * Pm @ Wm.conj().T @ np.linalg.solve(H(m1, DW), Wm) @ Pm
               + k * Pp @ Wp.conj().T @ np.linalg.solve(H(m2, DW) - Delta_p @ PP, Wp) @ Pp)

print("A. transcription of arXiv:1706.05843")
DW2 = (4.0 - M5) * I4 + g5herm(0.25)
report("Eq. (6)/(7): D_EOFA - 1 x D_W independent of D_W",
       np.abs((D_EOFA(m1) - kron_s(np.eye(Ls), DW)) - (D_EOFA(m1, DW2) - kron_s(np.eye(Ls), DW2))).max(), 1e-12)
report("H(m) = g5 R5 D_EOFA hermitian", np.abs(H(m1) - H(m1).conj().T).max(), 1e-12)
report("Eq. (8): det D~ = [(c+d)^Ls + m (c-d)^Ls]^(12V)",
       abs(np.linalg.slogdet(Dtilde(m1))[1] - n4 * np.log(abs(den(m1)))), 1e-10)
s_e, l_e = np.linalg.slogdet(M_EOFA())
s1, l1 = np.linalg.slogdet(D_EOFA(m1)); s2, l2 = np.linalg.slogdet(D_EOFA(m2))
report("Eq. (20): det M_EOFA = det D_EOFA(m2) / det D_EOFA(m1)", abs(l_e - (l2 - l1)) + abs(s_e - s2 / s1), 1e-9)

# ---- the code (MDWFEofaFermionAction.h, MDWFMobiusMapping.h) ----
def coupling(diag, fwd, bwd, fbd, bbd):
    C = np.zeros((N, N), complex)
    for s in range(Ls):
        blk = lambda j: (slice(s * n4, (s + 1) * n4), slice(j * n4, (j + 1) * n4))
        C[blk(s)] += diag * I4
        sf, cf = (0, fbd) if s + 1 == Ls else (s + 1, fwd)
        sb, cb = (Ls - 1, bbd) if s == 0 else (s - 1, bwd)
        C[blk(sf)] += cf * Pm; C[blk(sb)] += cb * Pp
    return C
def M_code(mp, mm, DW=DW):           # M(m_+, m_-): boundary mass m_+ on P_+ (wrap at s = 0), m_- on P_- (wrap at Ls-1)
    Din = coupling(b5, c5, c5, -mm * c5, -mp * c5); Sh = coupling(1., -1., -1., mm, mp)
    return kron_s(np.eye(Ls), DW) @ Din + Sh
Iu = np.zeros((N, n4)); Iu[:n4] = Pp; Iu[(Ls - 1) * n4:] = Pm                 # P_+ at s = 0, P_- at s = Ls-1
Ex = np.zeros((n4, N)); Ex[:, :n4] = Pm; Ex[:, (Ls - 1) * n4:] = Pp           # P_- psi(0) + P_+ psi(Ls-1)
def Dminus(DW=DW): return kron_s(np.eye(Ls), I4 - c5 * DW)
def Prop(mp, mm, DW=DW): return Ex @ np.linalg.solve(M_code(mp, mm, DW), Dminus(DW) @ Iu)
def K_code(DW=DW):
    return I4 + (m2 - m1) * Pp @ g5 @ Prop(m1, m2, DW) @ Pp + (m1 - m2) * Pm @ g5 @ Prop(m1, m1, DW) @ Pm

print("B. the code's operator")
report("M(m, m) = D_DWF(m) (the operator of spec 1 = Eq. (3))", np.abs(M_code(m1, m1) - D_DWF(m1)).max(), 1e-12)
report("M(m1, m2) - M(m1, m1) = (m2 - m1) D_- I_u P_- E",
       np.abs(M_code(m1, m2) - M_code(m1, m1) - (m2 - m1) * Dminus() @ Iu @ Pm @ Ex).max(), 1e-12)
report("M(m2, m2) - M(m1, m2) = (m2 - m1) D_- I_u P_+ E",
       np.abs(M_code(m2, m2) - M_code(m1, m2) - (m2 - m1) * Dminus() @ Iu @ Pp @ Ex).max(), 1e-12)
report("K hermitian", np.abs(K_code() - K_code().conj().T).max(), 1e-11)
emin = np.linalg.eigvalsh(K_code()).min()
report(f"K positive definite (min eigenvalue {emin:.3f})", 0.0 if emin > 0 else 1.0, 0.5)
sd1, ld1 = np.linalg.slogdet(D_DWF(m1)); sd2, ld2 = np.linalg.slogdet(D_DWF(m2))
sK, lK = np.linalg.slogdet(K_code())
report("det K = det M(m2) / det M(m1)", abs(lK - (ld2 - ld1)) + abs(sK - sd2 / sd1), 1e-9)
report("det K = det M_EOFA (Eq. (10)) x [den(m2)/den(m1)]^(12V)  (Eqs. (20), (21))",
       abs(lK - (np.linalg.slogdet(M_EOFA())[1] + n4 * np.log(den(m2) / den(m1)))), 1e-9)
print(f"  info  K and M_EOFA are different operators (same determinant up to the constant): "
      f"max |K - M_EOFA| = {np.abs(K_code() - M_EOFA()).max():.1e}")

print("C. heatbath: shifted-mass form of (K + s)^-1 (code header)")
for sh in [0.3, 4.0]:
    g = 1 / (1 + sh); mu = m1 + g * (m2 - m1)
    rhs = g * (I4 - g * (m2 - m1) * Pp @ g5 @ Prop(mu, m2) @ Pp + g * (m2 - m1) * Pm @ g5 @ Prop(m1, mu) @ Pm)
    report(f"shift {sh}: code form vs (K + s)^-1", np.abs(rhs - np.linalg.inv(K_code() + sh * I4)).max(), 1e-10)

print("D. force")
for (mp, mm) in [(m1, m2), (m1, m1)]:
    Mt = M_code(mp, mm)
    report(f"M g5 R D_-^+ = D_- g5 R M^+ for M(m_+ = {mp}, m_- = {mm})",
           np.abs(Mt @ G5 @ R @ Dminus().conj().T - Dminus() @ G5 @ R @ Mt.conj().T).max(), 1e-12)
phi = cplx(n4); dZ = g5herm(1.0)                 # direction of the change of D_W (hopping-like, g5-hermitian)
def S(eps): return np.real(phi.conj() @ K_code(DW + eps * dZ) @ phi)
h = 1e-5; fd = (S(h) - S(-h)) / (2 * h)
dDW = kron_s(np.eye(Ls), dZ)
an = 0.0
for sign, (mp, mm), cs in [(+1, (m1, m2), m2 - m1), (-1, (m1, m1), m1 - m2)]:
    P4 = Pp if sign > 0 else Pm
    Ms = M_code(mp, mm)
    y = np.linalg.solve(Ms.conj().T, R @ G5 @ Iu @ P4 @ phi)          # M_s^-+ R g5 I_u P_s phi
    x = G5 @ R @ Dminus().conj().T @ y                               # g5 R D_-^+ y
    report(f"  x = M_s^-1 I P_s phi ({'+' if sign > 0 else '-'})",
           np.abs(x - np.linalg.solve(Ms, Dminus() @ Iu @ P4 @ phi)).max() / np.abs(x).max(), 1e-10)
    Din = coupling(b5, c5, c5, -mm * c5, -mp * c5)
    an += -cs * np.real(y.conj() @ dDW @ Din @ x) + cs * np.real(y.conj() @ (-c5 * dDW) @ Iu @ P4 @ phi)
report("dS/d(eps): formula vs central difference (relative)", abs(an - fd) / abs(fd), 1e-6)

print("E. 4D propagator and the overlap operator of arXiv:1411.7017")
HM = g5 @ ((b5 + c5) * DW) @ np.linalg.inv(2 * I4 + (b5 - c5) * DW)                      # Eq. (13)
X1 = np.linalg.matrix_power(I4 + HM, Ls); X2 = np.linalg.matrix_power(I4 - HM, Ls)
epsHM = (X1 - X2) @ np.linalg.inv(X1 + X2)                                               # Eq. (24)
for m in [m1, 0.3]:
    Dov = (1 + m) / 2 * I4 + (1 - m) / 2 * g5 @ epsHM                                    # Eq. (23)
    report(f"E M({m})^-1 D_- I_u = (D_ov^-1 - 1)/(1 - m)",
           np.abs(Prop(m, m) - (np.linalg.inv(Dov) - I4) / (1 - m)).max(), 1e-12)

print("all checks passed" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
