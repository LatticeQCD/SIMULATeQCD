/*
 * Residual mass m_res of Mobius domain-wall fermions: correlators of the wall and midpoint pseudoscalar densities
 * from a point source.
 *
 * Sources (equation numbers as in arXiv:1411.7017v2 and arXiv:hep-lat/0007038v1):
 *   [A] RBC/UKQCD, T. Blum et al., Phys. Rev. D 93, 074505 (2016), arXiv:1411.7017, Sec. II.A and App. A;
 *   [B] RBC, T. Blum et al., Phys. Rev. D 69, 074502 (2004), arXiv:hep-lat/0007038, Sec. II.A and VI.A;
 *   both following V. Furman and Y. Shamir, Nucl. Phys. B439, 54 (1995), hep-lat/9405004.
 *
 * With s = 0 .. Ls-1 (s = 1 .. Ls in [A]) and P_+ = (1 + g5)/2, the upper six components (MDWFFifthDim.h):
 *
 *   source  b = I_u eta:  P_+ eta on s = 0, P_- eta on s = Ls-1   (qbar of [A] Eq. (6), [B] Eq. (4))
 *   solve   M psi = D_- b,  M = D_- D5 (MDWFMobiusMapping.h), D_- = 1 - c5 D_W on every slice
 *           ([A] Eq. (7); D_- cancels, psi = D5^-1 b = <psi qbar> eta)
 *   q       = P_- psi(0) + P_+ psi(Ls-1)                          (q of [A] Eq. (6), [B] Eq. (4))
 *   p       = P_+ psi(Ls/2-1) + P_- psi(Ls/2)                     (midpoint fields of J5q, [B] Eq. (9))
 *
 * J5 = qbar g5 q ([B] Eq. (8)) and J5q = qbar_mid g5 q_mid ([B] Eq. (9)) with q_mid = p. The operator is g5-R5
 * hermitian, and R5 (s -> Ls-1-s) maps the walls and the midpoint pair onto themselves, so <q qbar_mid> =
 * g5 <q_mid qbar>^+ g5 and the non-singlet Wick contractions reduce to one solve per source component a:
 *
 *   C_PP(n)  = sum_a sum_{x, x_mu = n} |q_a(x)|^2   = -<sum J5(x) J5(x0)>
 *   C_J5q(n) = sum_a sum_{x, x_mu = n} |p_a(x)|^2   = -<sum J5q(x) J5(x0)>
 *   m_res(n) = C_J5q(n) / C_PP(n),  averaged over a plateau   ([B] Eq. (77), [A] Eq. (35))
 *
 * The normalisation of J5q is that of the axial Ward identity [B] Eq. (10), [A] Eq. (A54); summed over the lattice
 * and the source it gives m Tr[S S^+] + Tr[S_mw S_mw^+] = Re Tr S exactly (S = <q qbar>, S_mw = <q_mid qbar>), checked
 * in scripts/mdwf/spec_checks/check_mres.py.
 *
 * Each solve is contracted along all four directions mu (the solves do not depend on mu): on
 * finite-temperature lattices m_res comes from the spatial (screening) correlators, which are long,
 * while the temporal ones on N_t = 8 reach only distance 4.
 *
 * D_W includes the clover term for c_sw != 0 (the kernel of
 * MDWFMobiusCloverLinearOperator). Antiperiodic temporal boundary conditions
 * for the fermions are applied by solving on a copy of the gauge field whose
 * temporal links on the last time slice carry a factor -1.
 *
 * Per solve the measurement also records:
 *   trueResidual    |b - M x| / |b| of the full unpreconditioned 5D system M x = b (M = the Mobius clover
 *                   operator, b = the imported source), recomputed after the solve; the CG's own residue is
 *                   the recursively updated residual of the even/odd normal equation and is kept as well
 *   seconds         the solver call (it includes the solver's clover / block-inverse refresh), GPU-synchronized
 *   refreshSeconds  one even/odd clover and block-inverse refresh, timed once per measurement object
 *   importSeconds   the D_- source import
 *   warmup          true for the first solve of the process (first kernel launches and allocations)
 *
 * Single rank.
 */

#pragma once

#include "MDWFSpinor.h"

#include "MDWFFermionBoundary.h"
#include "MDWFMobiusEvenOdd.h"
#include "MDWFCoupledSolverAdapter.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

// Unprojected 5D point source: e_a at x0 on slices 0 (P_+ part) and Ls-1 (P_- part), zero elsewhere.
template<size_t HaloDepth, size_t Ls>
struct MDWFPhysicalPointSource {
    int _x, _y, _z, _t, _component;

    MDWFPhysicalPointSource(int x, int y, int z, int t, int component)
        : _x(x), _y(y), _z(z), _t(t), _component(component) {}

    __host__ __device__ Vect12<double> operator()(gSiteStack site) {
        Vect12<double> out(0.0);
        const bool atSource = static_cast<int>(site.coord.x) == _x && static_cast<int>(site.coord.y) == _y
                              && static_cast<int>(site.coord.z) == _z && static_cast<int>(site.coord.t) == _t;
        if (!atSource) {
            return out;
        }
        const bool upper = _component < 6;
        if ((site.stack == 0 && upper) || (site.stack == Ls - 1 && !upper)) {
            out.data[_component] = COMPLEX(double)(1.0, 0.0);
        }
        return out;
    }
};

// Write index grouping the sites by their coordinate along direction dir (0 = x, ..., 3 = t): slice-major,
// so that reduceStackedLocal(values, L_dir, vol4 / L_dir) returns the slice sums.
template<size_t HaloDepth>
struct MDWFWriteAtSlices {
    int _dir;

    explicit MDWFWriteAtSlices(int dir) : _dir(dir) {}

    __host__ __device__ size_t operator()(const gSite &site) {
        typedef GIndexer<All, HaloDepth> GInd;
        const sitexyzt c = site.coord;
        const size_t lx = GInd::getLatData().lx, ly = GInd::getLatData().ly, lz = GInd::getLatData().lz;
        const size_t lt = GInd::getLatData().lt, vol4 = GInd::getLatData().vol4;
        switch (_dir) {
            case 0:
                return c.x * (vol4 / lx) + c.y + ly * (c.z + lz * c.t);
            case 1:
                return c.y * (vol4 / ly) + c.x + lx * (c.z + lz * c.t);
            case 2:
                return c.z * (vol4 / lz) + c.x + lx * (c.y + ly * c.t);
            default:
                return c.t * (vol4 / lt) + c.x + lx * (c.y + ly * c.z);
        }
    }
};

// Per-site |P_- psi(0) + P_+ psi(Ls-1)|^2 (pseudoscalar) or |P_+ psi(Ls/2-1) + P_- psi(Ls/2)|^2 (J5q).
template<size_t HaloDepth, size_t Ls>
struct MDWFResidualMassDensity {
    Vect12ArrayAcc<double> _psi;
    bool _midpoint;

    MDWFResidualMassDensity(const MDWFSpinor<double, true, All, HaloDepth, Ls> &psi, bool midpoint)
        : _psi(psi.getAccessor()), _midpoint(midpoint) {}

    __host__ __device__ double operator()(gSite site) {
        typedef GIndexer<All, HaloDepth> GInd;
        const size_t sPlus = _midpoint ? Ls / 2 - 1 : Ls - 1;
        const size_t sMinus = _midpoint ? Ls / 2 : 0;
        const Vect12<double> v = mdwfProjectPlus(_psi.getElement(GInd::getSiteStack(site, sPlus)))
                                 + mdwfProjectMinus(_psi.getElement(GInd::getSiteStack(site, sMinus)));
        return real(v * v);
    }
};

// Contribution of one source spin-colour component a (one solve), along each direction mu = 0 (x), ..., 3 (t).
struct MDWFResidualMassComponent {
    std::array<std::vector<double>, 4> pp;     // pp[mu][n] = sum_{x, x_mu = n} |q_a(x)|^2, n = global coordinate
    std::array<std::vector<double>, 4> j5q;    // j5q[mu][n] = sum_{x, x_mu = n} |p_a(x)|^2
    int iterations;
    double residue;                            // CG residue (even/odd normal equation, recursive)
    double seconds;
    double trueResidual = -1.0;                // |b - M x| / |b|, full 5D system; < 0: not recorded (older files)
    double refreshSeconds = -1.0;              // < 0: not recorded
    double importSeconds = -1.0;
    bool warmup = false;
};

struct MDWFResidualMassCorrelators {
    std::array<std::vector<double>, 4> pp;     // C_PP along mu, global coordinate (not shifted by the source)
    std::array<std::vector<double>, 4> j5q;    // C_J5q along mu
    int iterations;                            // total even/odd CG iterations of the 12 solves
    double maxResidue;
};

inline std::array<size_t, 4> mdwfLatticeExtents(const LatticeData &lat) {
    return {lat.lx, lat.ly, lat.lz, lat.lt};
}

inline void mdwfResizeDirectionalCorrelators(std::array<std::vector<double>, 4> &c, const LatticeData &lat) {
    const std::array<size_t, 4> extents = mdwfLatticeExtents(lat);
    for (int mu = 0; mu < 4; mu++) {
        c[mu].assign(extents[mu], 0.0);
    }
}

/*
 * C_PP and C_J5q for a point source at (x, y, z, t) with the Mobius clover operator on fermionGauge
 * (already carrying the fermion boundary phases), via 12 even/odd preconditioned solves.
 */
template<size_t HaloDepth, size_t Ls, class SolverT = MDWFMobiusEvenOddSolver<double, HaloDepth, HaloDepth, Ls>>
class MDWFResidualMassMeasurement {
public:
    using Gauge = Gaugefield<double, true, HaloDepth, R18>;
    using Spinor = MDWFSpinor<double, true, All, HaloDepth, Ls>;
    using CloverField = Spinorfield<double, true, All, HaloDepth, 18, 1>;
    // MDWFMobiusEvenOddSolver (double) or MDWFMobiusEvenOddMixedSolver (MDWFMixedPrecisionSolver.h).
    using Solver = SolverT;

private:
    Gauge &_gauge;
    MDWFMobiusOperatorParameters<double> _params;
    double _csw;
    Solver _solver;
    Spinor _source, _imported, _solution, _wilson, _wilsonTmp;
    CloverField _fUpper, _fLower, _fInvUpper, _fInvLower;
    double _M5, _mf, _b5;
    std::string _name;
    bool _firstSolve = true;
    double _refreshSeconds = -1.0;

    static double secondsSince(const std::chrono::steady_clock::time_point &start) {
        gpuDeviceSynchronize();
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    // |b - M x| / |b| with the full unpreconditioned Mobius clover operator. The operator (four 5D work fields) is
    // built here and released at return, so it does not add to the memory held during the CG.
    double trueResidual(Spinor &x, Spinor &b) {
        using FullOp = MDWFMobiusCloverLinearOperator<double, HaloDepth, HaloDepth, Ls>;
        FullOp full(_gauge, _M5, _mf, _b5, _csw, _name + "_trueres");
        MDWFCoupledSolverAdapter<double, HaloDepth, HaloDepth, Ls, FullOp> adapter(full);
        mdwfUpdateHalo(x);
        full.apply(_wilson, x, false);
        _wilsonTmp = b;
        _wilsonTmp.template axpyThisB<64>(-1.0, _wilson);
        const double bNorm = adapter.norm2(b);
        return bNorm > 0.0 ? std::sqrt(adapter.norm2(_wilsonTmp) / bNorm) : 0.0;
    }

public:
    MDWFResidualMassMeasurement(Gauge &fermionGauge, double M5, double mf, double b5, double csw,
                                const std::string &name)
        : _gauge(fermionGauge),
          _params(M5, mf, b5),
          _csw(csw),
          _solver(fermionGauge, M5, mf, b5, csw, name + "_solver"),
          _source(fermionGauge.getComm(), name + "_src5"),
          _imported(fermionGauge.getComm(), name + "_imp5"),
          _solution(fermionGauge.getComm(), name + "_sol5"),
          _wilson(fermionGauge.getComm(), name + "_dw5"),
          _wilsonTmp(fermionGauge.getComm(), name + "_dwtmp5"),
          _fUpper(fermionGauge.getComm(), name + "_fup"),
          _fLower(fermionGauge.getComm(), name + "_flo"),
          _fInvUpper(fermionGauge.getComm(), name + "_fiup"),
          _fInvLower(fermionGauge.getComm(), name + "_filo"),
          _M5(M5), _mf(mf), _b5(b5), _name(name) {}

    // imported = (1 - c5 D_W) source, slice by slice (D_- of [A] Eq. (5)).
    void importSource(Spinor &imported, const Spinor &source) {
        applyMDWFCloverWilsonSlice<double, HaloDepth, HaloDepth, Ls>(_wilson, _gauge, _wilsonTmp, _fUpper, _fLower,
                                                                    _fInvUpper, _fInvLower, source, _params.mass,
                                                                    _csw, false);
        imported = source;
        imported.template axpyThisB<64>(-_params.c5, _wilson);
        mdwfUpdateHalo(imported);
    }

    // Unprojected 5D source (slices 0 and Ls-1 set, MDWFPhysicalPointSource) and 5D solution of the last solve.
    Spinor &source5D() {
        return _source;
    }

    const Spinor &solution5D() const {
        return _solution;
    }

    // solution = M^-1 D_- source, the linear system of [A] Eq. (7) (even/odd solve); returns seconds.
    double solveSource(int maxIter, double precision) {
        mdwfUpdateHalo(_source);
        importSource(_imported, _source);
        const auto solveStart = std::chrono::steady_clock::now();
        _solver.solve(_solution, _imported, maxIter, precision);
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - solveStart).count();
    }

    // One solve: source component a (0..11) of the point source at (x, y, z, t), contracted along all directions.
    MDWFResidualMassComponent measureComponent(int a, int x, int y, int z, int t, int maxIter, double precision) {
        typedef GIndexer<All, HaloDepth> GInd;
        const LatticeData lat = GInd::getLatData();
        MDWFResidualMassComponent result{{}, {}, 0, 0.0, 0.0};
        _source.template iterateOverBulk<BLOCKSIZE>(MDWFPhysicalPointSource<HaloDepth, Ls>(x, y, z, t, a));
        mdwfUpdateHalo(_source);
        gpuDeviceSynchronize();
        const auto importStart = std::chrono::steady_clock::now();
        importSource(_imported, _source);
        result.importSeconds = secondsSince(importStart);
        if (_refreshSeconds < 0.0) {   // the solver refreshes on every solve; this times one refresh on its own
            const auto refreshStart = std::chrono::steady_clock::now();
            _solver.evenOdd().refresh();
            _refreshSeconds = secondsSince(refreshStart);
        }
        result.refreshSeconds = _refreshSeconds;
        result.warmup = _firstSolve;
        _firstSolve = false;
        const auto solveStart = std::chrono::steady_clock::now();
        _solver.solve(_solution, _imported, maxIter, precision);
        result.seconds = secondsSince(solveStart);
        result.iterations = _solver.lastIterations();
        result.residue = _solver.lastResidue();
        result.trueResidual = trueResidual(_solution, _imported);
        rootLogger.info("MDWF m_res: source component ", a, " of 12: ", result.iterations,
                        " even/odd CG iterations, CG residue ", result.residue, ", true residual |b - M x| / |b| = ",
                        result.trueResidual, ", ", result.seconds, " s (refresh ", result.refreshSeconds,
                        " s, import ", result.importSeconds, " s", result.warmup ? ", warm-up solve)" : ")");
        LatticeContainer<true, double> reduction(_gauge.getComm());
        reduction.adjustSize(lat.vol4);
        const std::array<size_t, 4> extents = mdwfLatticeExtents(lat);
        CalcGSite<All, HaloDepth> calcGSite;
        std::vector<double> slices;
        for (int kind = 0; kind < 2; kind++) {
            for (int mu = 0; mu < 4; mu++) {
                reduction.template iterateFunctor<BLOCKSIZE>(MDWFResidualMassDensity<HaloDepth, Ls>(_solution, kind == 1),
                                                             calcGSite, MDWFWriteAtSlices<HaloDepth>(mu), lat.vol4);
                reduction.reduceStackedLocal(slices, extents[mu], lat.vol4 / extents[mu]);
                ((kind == 0) ? result.pp : result.j5q)[mu].assign(slices.begin(), slices.begin() + extents[mu]);
            }
        }
        return result;
    }

    MDWFResidualMassCorrelators measure(int x, int y, int z, int t, int maxIter, double precision) {
        typedef GIndexer<All, HaloDepth> GInd;
        MDWFResidualMassCorrelators result{{}, {}, 0, 0.0};
        mdwfResizeDirectionalCorrelators(result.pp, GInd::getLatData());
        mdwfResizeDirectionalCorrelators(result.j5q, GInd::getLatData());
        for (int a = 0; a < 12; a++) {
            const MDWFResidualMassComponent c = measureComponent(a, x, y, z, t, maxIter, precision);
            result.iterations += c.iterations;
            result.maxResidue = std::max(result.maxResidue, c.residue);
            for (int mu = 0; mu < 4; mu++) {
                for (size_t n = 0; n < c.pp[mu].size(); n++) {
                    result.pp[mu][n] += c.pp[mu][n];
                    result.j5q[mu][n] += c.j5q[mu][n];
                }
            }
        }
        return result;
    }

    Solver &solver() {
        return _solver;
    }

    const MDWFMobiusOperatorParameters<double> &params() const {
        return _params;
    }
};
