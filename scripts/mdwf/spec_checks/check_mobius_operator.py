#!/usr/bin/env python3
"""
Check of the Mobius domain-wall operator as applied by MDWFMobiusMapping.h / MDWFMobiusEvenOdd.h.

Source: RBC/UKQCD, T. Blum et al., arXiv:1411.7017, Sec. II.A:
  Eq. (4)  D^5_GDW: L_s x L_s block matrix, D~ on the diagonal, -P_- at (s, s+1), -P_+ at (s, s-1),
           m P_+ at (1, L_s), m P_- at (L_s, 1)            (paper indexing s = 1 ... L_s)
  Eq. (5)  D_+ = b D_W + 1,  D_- = 1 - c D_W,  D~ = (D_-)^-1 D_+
  Eq. (7)  the solved system D_- D^5_GDW psi = D_- eta
Checks, for a generic (random, non-Hermitian) 4D operator D_W, i.e. without using any property of D_W:
  1. D_- D^5_GDW (built from Eqs. (4), (5)) = D_W Din + Shift, with the fifth-direction couplings of the code
     (code indexing s = 0 ... L_s - 1; "forward" term P_- psi(s+1), "backward" term P_+ psi(s-1)):
       Din   = diagonal b, forward c, backward c, boundaries -m c,
       Shift = diagonal 1, forward -1, backward -1, boundaries +m.
  2. With D_W = a + H, a scalar, H connecting even and odd sites only: the diagonal block is M_xx = P + Q K with
     P = b a + 1, Q = c a - 1, K the one-directional shift with boundary factor -m; det M = det M_oo det Mhat with
     Mhat = M_ee - M_eo M_oo^-1 M_oe; and the even/odd Schur solve gives the solution of M x = y.
"""
import sys
import numpy as np

rng = np.random.default_rng(14117017)
ok = True

def report(name, err, tol):
    global ok
    good = err < tol
    ok &= good
    print(f"  {'PASS' if good else 'FAIL'}  {name}: {err:.3e} (tol {tol:.0e})")

def cplx(*shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)

nsite, Ls = 6, 5            # 4D "sites" (spin 4 each), fifth dimension
b, m = 1.7, 0.043
c = b - 1.0                 # b - c = 1 (arXiv:1411.7017, Sec. II.A text)
n4 = 4 * nsite
g5 = np.kron(np.eye(nsite), np.diag([1, 1, -1, -1]))
Pp, Pm = (np.eye(n4) + g5) / 2, (np.eye(n4) - g5) / 2
I4 = np.eye(n4)

def paper_operator(DW):
    Dp, Dm = b * DW + I4, I4 - c * DW
    Dt = np.linalg.solve(Dm, Dp)
    D5 = np.zeros((Ls * n4, Ls * n4), complex)
    blk = lambda i, j: (slice(i * n4, (i + 1) * n4), slice(j * n4, (j + 1) * n4))
    for s in range(Ls):              # paper s = s + 1
        D5[blk(s, s)] = Dt
        if s + 1 < Ls: D5[blk(s, s + 1)] = -Pm
        if s - 1 >= 0: D5[blk(s, s - 1)] = -Pp
    D5[blk(0, Ls - 1)] = m * Pp
    D5[blk(Ls - 1, 0)] = m * Pm
    return np.kron(np.eye(Ls), Dm) @ D5

def coupling(diag, fwd, bwd, fbd, bbd):   # the code's MDWFFifthDimCoupling as a matrix
    C = np.zeros((Ls * n4, Ls * n4), complex)
    blk = lambda i, j: (slice(i * n4, (i + 1) * n4), slice(j * n4, (j + 1) * n4))
    for s in range(Ls):
        C[blk(s, s)] += diag * I4
        sf, cf = (0, fbd) if s + 1 == Ls else (s + 1, fwd)
        sb, cb = (Ls - 1, bbd) if s == 0 else (s - 1, bwd)
        C[blk(s, sf)] += cf * Pm
        C[blk(s, sb)] += cb * Pp
    return C

def code_operator(DW):
    Din = coupling(b, c, c, -m * c, -m * c)
    Shift = coupling(1.0, -1.0, -1.0, m, m)
    return np.kron(np.eye(Ls), DW) @ Din + Shift

print("1. D_- D^5_GDW (Eqs. (4), (5)) = D_W Din + Shift (code), random D_W")
for trial in range(3):
    DW = cplx(n4, n4)
    A, B = paper_operator(DW), code_operator(DW)
    report(f"trial {trial}, max |difference| / max |entry|", np.abs(A - B).max() / np.abs(A).max(), 1e-12)

print("2. even/odd structure, D_W = a + H (H: even <-> odd only), a = 4 + M = 4 - M5")
M5 = 1.8
a = 4.0 - M5
par = np.array([s % 2 for s in range(nsite) for _ in range(4)])     # site parity per component
H = cplx(n4, n4) * (par[:, None] != par[None, :])                   # hops connect opposite parities only
M = code_operator(a * I4 + H)
P, Q = b * a + 1.0, c * a - 1.0
K = coupling(0.0, 1.0, 1.0, -m, -m)                                 # P_- x(s+1) + P_+ x(s-1), boundaries -m
report("M at H = 0 equals P + Q K (site-diagonal block)",
       np.abs(code_operator(a * I4) - (P * np.eye(Ls * n4) + Q * K)).max(), 1e-12)
par5 = np.tile(par, Ls)
e, o = np.where(par5 == 0)[0], np.where(par5 == 1)[0]
Mee, Meo, Moe, Moo = M[np.ix_(e, e)], M[np.ix_(e, o)], M[np.ix_(o, e)], M[np.ix_(o, o)]
Mhat = Mee - Meo @ np.linalg.solve(Moo, Moe)
with np.errstate(all="ignore"):   # some BLAS builds raise spurious floating-point flags in slogdet
    s1, l1 = np.linalg.slogdet(M)
    s2, l2 = np.linalg.slogdet(Moo)
    s3, l3 = np.linalg.slogdet(Mhat)
report("log|det M| - log|det M_oo| - log|det Mhat|", abs(l1 - l2 - l3), 1e-10)
report("phase of det M / (det M_oo det Mhat) - 1", abs(s1 / (s2 * s3) - 1), 1e-10)
y = cplx(Ls * n4)
x = np.linalg.solve(M, y)
xe = np.linalg.solve(Mhat, y[e] - Meo @ np.linalg.solve(Moo, y[o]))
xo = np.linalg.solve(Moo, y[o] - Moe @ xe)
xs = np.empty_like(x); xs[e] = xe; xs[o] = xo
report("Schur solve vs direct solve of M x = y", np.abs(xs - x).max() / np.abs(x).max(), 1e-11)

print("all checks passed" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
