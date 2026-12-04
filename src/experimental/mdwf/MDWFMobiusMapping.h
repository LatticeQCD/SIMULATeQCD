/*
 * The Mobius domain-wall operator (constant b5, c5 = b5 - 1) and its adjoint, composed from the fifth-direction
 * coupling (MDWFFifthDim.h) and the 4D Wilson kernel (MDWFWilsonSlice.h).
 *
 * Definitions, RBC/UKQCD arXiv:1411.7017 [1], Sec. II.A (paper indexing s = 1 ... Ls; here s = 0 ... Ls - 1):
 *   Eq. (1)  D_W(M) = M + 4 - (1/2) D_hop, with M = -M5 (mass argument of the Wilson slice: 4 - M5),
 *   Eq. (4)  D5 = Ls x Ls block matrix: Dt on the diagonal, -P_- at (s, s+1), -P_+ at (s, s-1),
 *            m P_+ at (1, Ls), m P_- at (Ls, 1),
 *   Eq. (5)  D_+ = b D_W + 1,  D_- = 1 - c D_W,  Dt = (D_-)^-1 D_+,
 *   Eq. (7)  the solved system D_- D5 psi = D_- eta,
 * with b = b5, c = c5 = b5 - 1 (b - c = 1 as in [1]; the Shamir operator at b5 = 1) and m = mf.
 *
 * The operator applied here is M = D_- D5 of Eq. (7). Multiplying row s of Eq. (4) by D_- and inserting Eq. (5)
 * gives (derived; the projectors act before D_W, so no commutation of D_W with P_+- is needed)
 *
 *   (M psi)_s = D_W [ b psi_s + c P_- psi_{s+1} + c P_+ psi_{s-1} ] + [ psi_s - P_- psi_{s+1} - P_+ psi_{s-1} ],
 *
 * with the wrap-around terms -m c (first bracket) and +m (second bracket) at the two ends in s. Here:
 *
 *   M psi = D_W Din psi + Shift psi,
 *   Din   = MDWFFifthDimCoupling(diagonal b5, forward_hop c5, backward_hop c5, boundaries -mf c5),
 *   Shift = MDWFFifthDimCoupling(diagonal 1,  forward_hop -1, backward_hop -1, boundaries +mf),
 *
 * where "forward" is P_- psi(s+1) and "backward" P_+ psi(s-1) (mdwfMobiusDinCoefficients,
 * mdwfShamirFifthDimCoefficients). Shift has diagonal 1: it already contains the psi_s of D_+ psi_s, which must not
 * be added again. At b5 = 1 (c5 = 0) Din = 1 and M is the Shamir operator of MDWFPhysicalMapping.h. The identity
 * M = D_- D5 is checked for a generic D_W by scripts/mdwf/spec_checks/check_mobius_operator.py.
 *
 * The adjoint is M^dagger = Din^dagger D_W^dagger + Shift^dagger with D_W^dagger = gamma5 D_W gamma5.
 * The clover forms further below (MDWFMobiusCloverLinearOperator, csw != 0) add the clover term to D_W. That term is
 * not part of [1]; it is kept for the tests.
 *
 * References:
 *   [1] RBC/UKQCD, T. Blum et al., Phys. Rev. D 93, 074505 (2016), arXiv:1411.7017, Sec. II.A.
 *   [2] R. C. Brower, H. Neff, K. Orginos, arXiv:1206.5214 (their D_- = c D_W - 1 has the opposite sign of [1]'s).
 */

#pragma once

#include "MDWFSpinor.h"

#include "MDWFAdjointOperator.h"
#include "MDWFPhysicalMapping.h"
#include "MDWFWilsonSlice.h"

#include <string>

template<class floatT>
__host__ __device__ inline MDWFFifthDimCoefficients<floatT> mdwfMobiusDinCoefficients(
    floatT b5, floatT c5, floatT mf) {
    return MDWFFifthDimCoefficients<floatT>(
        b5,             // diagonal
        c5,             // forward_hop
        c5,             // backward_hop
        -mf * c5,       // forward_boundary
        -mf * c5);      // backward_boundary
}

template<class floatT>
struct MDWFMobiusOperatorParameters {
    floatT mass;
    floatT b5;
    floatT c5;
    MDWFFifthDimCoefficients<floatT> dinCoeff;
    MDWFFifthDimCoefficients<floatT> shiftCoeff;

    // c5 = b5 - 1 enforces the project's chosen RBC/UKQCD convention
    // (b5 - c5 = 1); it is not a mathematical requirement of the
    // construction itself.
    __host__ __device__ MDWFMobiusOperatorParameters(floatT M5, floatT mf, floatT b5_in)
        : mass(mdwfShamirKernelMass(M5)),
          b5(b5_in),
          c5(b5_in - static_cast<floatT>(1.0)),
          dinCoeff(mdwfMobiusDinCoefficients(b5_in, b5_in - static_cast<floatT>(1.0), mf)),
          shiftCoeff(mdwfShamirFifthDimCoefficients(mf)) {}

    // Different boundary masses for the two chiralities, M(m_+, m_-) of the EOFA (MDWFEofaFermionAction.h):
    // P_+ couples to s - 1 and wraps at s = 0 with mfPlus (backward boundary), P_- couples to s + 1 and wraps at
    // s = Ls - 1 with mfMinus (forward boundary).
    __host__ __device__ MDWFMobiusOperatorParameters(floatT M5, floatT mfPlus, floatT b5_in, floatT mfMinus)
        : mass(mdwfShamirKernelMass(M5)),
          b5(b5_in),
          c5(b5_in - static_cast<floatT>(1.0)),
          dinCoeff(b5_in, b5_in - static_cast<floatT>(1.0), b5_in - static_cast<floatT>(1.0),
                   -mfMinus * (b5_in - static_cast<floatT>(1.0)), -mfPlus * (b5_in - static_cast<floatT>(1.0))),
          shiftCoeff(static_cast<floatT>(1.0), static_cast<floatT>(-1.0), static_cast<floatT>(-1.0), mfMinus, mfPlus) {}
};

template<class floatT, size_t HaloDepthGauge, size_t HaloDepthSpin, size_t Ls>
void applyMDWFMobiusOperator(MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &spinor_out,
                             Gaugefield<floatT, true, HaloDepthGauge, R18> &gauge,
                             MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &din,
                             MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &dw_din,
                             MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &wilson_tmp,
                             MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &shift_part,
                             const MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &spinor_in,
                             const MDWFMobiusOperatorParameters<floatT> &params,
                             bool update = false) {
    // Din is read spatially (x,y,z,t neighbors) by the Wilson kernel below,
    // so its halo must be refreshed here even though the fifth-direction
    // coupling itself only needs same-site stack neighbors.
    applyMDWFFifthDimCoupling<floatT, true, All, HaloDepthSpin, Ls>(
        din, spinor_in, params.dinCoeff, true);

    applyMDWFWilsonSlice<floatT, HaloDepthGauge, HaloDepthSpin, Ls>(
        dw_din, gauge, wilson_tmp, din, params.mass, static_cast<floatT>(0.0));

    // shiftCoeff has diagonal = 1, so this term already contains the psi_s of
    // D_+ psi_s together with the shift; do not add spinor_in again
    // separately, or psi would be double-counted.
    applyMDWFFifthDimCoupling<floatT, true, All, HaloDepthSpin, Ls>(
        shift_part, spinor_in, params.shiftCoeff);

    spinor_out = dw_din;
    spinor_out += shift_part;

    if (update) {
        mdwfUpdateHalo(spinor_out);
    }
}

template<class floatT, size_t HaloDepthGauge, size_t HaloDepthSpin, size_t Ls>
class MDWFMobiusOperatorWorkspace {
public:
    using Spinor = MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls>;

private:
    Gaugefield<floatT, true, HaloDepthGauge, R18> &_gauge;
    Spinor _din;
    Spinor _dw_din;
    Spinor _wilson_tmp;
    Spinor _shift_part;

public:
    explicit MDWFMobiusOperatorWorkspace(Gaugefield<floatT, true, HaloDepthGauge, R18> &gauge,
                                         std::string name = "MDWF_mobius_operator_workspace")
        : _gauge(gauge),
          _din(gauge.getComm(), name + "_din"),
          _dw_din(gauge.getComm(), name + "_dw_din"),
          _wilson_tmp(gauge.getComm(), name + "_wilson_tmp"),
          _shift_part(gauge.getComm(), name + "_shift_part") {}

    void apply(Spinor &spinor_out,
               const Spinor &spinor_in,
               const MDWFMobiusOperatorParameters<floatT> &params,
               bool update = false) {
        applyMDWFMobiusOperator<floatT, HaloDepthGauge, HaloDepthSpin, Ls>(
            spinor_out, _gauge, _din, _dw_din, _wilson_tmp, _shift_part,
            spinor_in, params, update);
    }
};

template<class floatT, size_t HaloDepthGauge, size_t HaloDepthSpin, size_t Ls>
class MDWFMobiusLinearOperator {
public:
    using Spinor = MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls>;
    using Gauge = Gaugefield<floatT, true, HaloDepthGauge, R18>;

private:
    MDWFMobiusOperatorParameters<floatT> _params;
    MDWFMobiusOperatorWorkspace<floatT, HaloDepthGauge, HaloDepthSpin, Ls> _workspace;

public:
    MDWFMobiusLinearOperator(Gauge &gauge, floatT M5, floatT mf, floatT b5,
                             std::string name = "MDWF_mobius_linear_operator")
        : _params(M5, mf, b5),
          _workspace(gauge, name + "_workspace") {}

    void apply(Spinor &spinor_out, const Spinor &spinor_in, bool update = false) {
        _workspace.apply(spinor_out, spinor_in, _params, update);
    }

    const MDWFMobiusOperatorParameters<floatT> &params() const {
        return _params;
    }

    floatT mass() const {
        return _params.mass;
    }
};

/*
 * General-Mobius adjoint, by the same composition principle as the forward
 * operator: M = (D_W o Din) + Shift, so M^dagger = Din^dagger o D_W^dagger
 * + Shift^dagger. D_W^dagger = gamma5 D_W gamma5 is the standard Wilson
 * gamma5-Hermiticity already used by MDWFAdjointOperator.h; Din^dagger and
 * Shift^dagger both reuse the existing, already-validated
 * MDWFFifthDimAdjointCoupling (the formal transpose-adjoint of
 * MDWFFifthDimCoupling for any five coefficients), applied to the two
 * coefficient sets from MDWFMobiusOperatorParameters. No new adjoint
 * machinery is introduced.
 *
 * At b5 = 1 (c5 = 0), Din^dagger is the identity (same reasoning as the
 * forward operator), so this reduces exactly to the existing Shamir
 * adjoint (MDWFAdjointLinearOperator / applyMDWFAdjointCloverOperator at
 * csw = 0).
 */
template<class floatT, size_t HaloDepthGauge, size_t HaloDepthSpin, size_t Ls>
void applyMDWFMobiusAdjointOperator(MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &spinor_out,
                                    Gaugefield<floatT, true, HaloDepthGauge, R18> &gauge,
                                    MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &gamma5_in,
                                    MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &wilson_gamma5_out,
                                    MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &wilson_tmp,
                                    MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &dw_dagger,
                                    MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &din_dagger,
                                    MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &shift_dagger,
                                    const MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &spinor_in,
                                    const MDWFMobiusOperatorParameters<floatT> &params,
                                    bool update = false) {
    // D_W^dagger(x) = gamma5(D_W(gamma5(x))); gamma5_in needs its halo
    // refreshed before the spatially-neighboring Wilson kernel reads it.
    applyMDWFGamma5<floatT, true, All, HaloDepthSpin, Ls>(gamma5_in, spinor_in, true);
    applyMDWFWilsonSlice<floatT, HaloDepthGauge, HaloDepthSpin, Ls>(
        wilson_gamma5_out, gauge, wilson_tmp, gamma5_in, params.mass, static_cast<floatT>(0.0));
    applyMDWFGamma5<floatT, true, All, HaloDepthSpin, Ls>(dw_dagger, wilson_gamma5_out);

    // (D_W o Din)^dagger = Din^dagger o D_W^dagger. Din^dagger only reads
    // same-site stack neighbors, so no additional halo update is needed here.
    applyMDWFFifthDimAdjointCoupling<floatT, true, All, HaloDepthSpin, Ls>(
        din_dagger, dw_dagger, params.dinCoeff);

    applyMDWFFifthDimAdjointCoupling<floatT, true, All, HaloDepthSpin, Ls>(
        shift_dagger, spinor_in, params.shiftCoeff);

    spinor_out = din_dagger;
    spinor_out += shift_dagger;

    if (update) {
        mdwfUpdateHalo(spinor_out);
    }
}

template<class floatT, size_t HaloDepthGauge, size_t HaloDepthSpin, size_t Ls>
class MDWFMobiusAdjointOperatorWorkspace {
public:
    using Spinor = MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls>;

private:
    Gaugefield<floatT, true, HaloDepthGauge, R18> &_gauge;
    Spinor _gamma5_in;
    Spinor _wilson_gamma5_out;
    Spinor _wilson_tmp;
    Spinor _dw_dagger;
    Spinor _din_dagger;
    Spinor _shift_dagger;

public:
    explicit MDWFMobiusAdjointOperatorWorkspace(Gaugefield<floatT, true, HaloDepthGauge, R18> &gauge,
                                                std::string name = "MDWF_mobius_adjoint_operator_workspace")
        : _gauge(gauge),
          _gamma5_in(gauge.getComm(), name + "_gamma5_in"),
          _wilson_gamma5_out(gauge.getComm(), name + "_wilson_gamma5_out"),
          _wilson_tmp(gauge.getComm(), name + "_wilson_tmp"),
          _dw_dagger(gauge.getComm(), name + "_dw_dagger"),
          _din_dagger(gauge.getComm(), name + "_din_dagger"),
          _shift_dagger(gauge.getComm(), name + "_shift_dagger") {}

    void apply(Spinor &spinor_out,
               const Spinor &spinor_in,
               const MDWFMobiusOperatorParameters<floatT> &params,
               bool update = false) {
        applyMDWFMobiusAdjointOperator<floatT, HaloDepthGauge, HaloDepthSpin, Ls>(
            spinor_out, _gauge, _gamma5_in, _wilson_gamma5_out, _wilson_tmp,
            _dw_dagger, _din_dagger, _shift_dagger, spinor_in, params, update);
    }
};

template<class floatT, size_t HaloDepthGauge, size_t HaloDepthSpin, size_t Ls>
class MDWFMobiusAdjointLinearOperator {
public:
    using Spinor = MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls>;
    using Gauge = Gaugefield<floatT, true, HaloDepthGauge, R18>;

private:
    MDWFMobiusOperatorParameters<floatT> _params;
    MDWFMobiusAdjointOperatorWorkspace<floatT, HaloDepthGauge, HaloDepthSpin, Ls> _workspace;

public:
    MDWFMobiusAdjointLinearOperator(Gauge &gauge, floatT M5, floatT mf, floatT b5,
                                    std::string name = "MDWF_mobius_adjoint_linear_operator")
        : _params(M5, mf, b5),
          _workspace(gauge, name + "_workspace") {}

    void apply(Spinor &spinor_out, const Spinor &spinor_in, bool update = false) {
        _workspace.apply(spinor_out, spinor_in, _params, update);
    }

    const MDWFMobiusOperatorParameters<floatT> &params() const {
        return _params;
    }

    floatT mass() const {
        return _params.mass;
    }
};

/*
 * General-Mobius clover extension, added purely alongside the c_sw = 0
 * classes above: they are untouched, so the validated
 * mdwfMobiusFifthDimMappingTest / mdwfMobiusAdjointMappingTest behavior is
 * unaffected.
 *
 * Clover is routed only through the existing Wilson-kernel path (no
 * duplicated clover storage, no change to the MDWF fifth-direction
 * coupling): the only change from
 * applyMDWFMobiusOperator / applyMDWFMobiusAdjointOperator is that the single
 * D_W(Din) (forward) / D_W^dagger(gamma5_in) (adjoint) step now calls the
 * existing applyMDWFCloverWilsonSlice instead of applyMDWFWilsonSlice, with
 * an explicit csw. Din/Din^dagger, the fifth-direction shift term, and the
 * gamma5-Hermiticity composition are unchanged. At csw = 0,
 * applyMDWFCloverWilsonSlice already reproduces applyMDWFWilsonSlice exactly, so
 * this is expected to reduce identically to the existing Mobius classes;
 * mdwfMobiusCloverMappingTest checks that expectation explicitly rather than
 * assuming it.
 */
template<class floatT, size_t HaloDepthGauge, size_t HaloDepthSpin, size_t Ls>
void applyMDWFMobiusCloverOperator(MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &spinor_out,
                                   Gaugefield<floatT, true, HaloDepthGauge, R18> &gauge,
                                   MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &din,
                                   MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &dw_din,
                                   MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &wilson_tmp,
                                   Spinorfield<floatT, true, All, HaloDepthGauge, 18, 1> &fmunu_upper,
                                   Spinorfield<floatT, true, All, HaloDepthGauge, 18, 1> &fmunu_lower,
                                   Spinorfield<floatT, true, All, HaloDepthGauge, 18, 1> &fmunu_inv_upper,
                                   Spinorfield<floatT, true, All, HaloDepthGauge, 18, 1> &fmunu_inv_lower,
                                   MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &shift_part,
                                   const MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &spinor_in,
                                   const MDWFMobiusOperatorParameters<floatT> &params,
                                   floatT csw = 0.0,
                                   bool update = false) {
    applyMDWFFifthDimCoupling<floatT, true, All, HaloDepthSpin, Ls>(
        din, spinor_in, params.dinCoeff, true);

    applyMDWFCloverWilsonSlice<floatT, HaloDepthGauge, HaloDepthSpin, Ls>(
        dw_din, gauge, wilson_tmp, fmunu_upper, fmunu_lower, fmunu_inv_upper, fmunu_inv_lower,
        din, params.mass, csw);

    applyMDWFFifthDimCoupling<floatT, true, All, HaloDepthSpin, Ls>(
        shift_part, spinor_in, params.shiftCoeff);

    spinor_out = dw_din;
    spinor_out += shift_part;

    if (update) {
        mdwfUpdateHalo(spinor_out);
    }
}

template<class floatT, size_t HaloDepthGauge, size_t HaloDepthSpin, size_t Ls>
class MDWFMobiusCloverOperatorWorkspace {
public:
    using Spinor = MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls>;
    using CloverField = Spinorfield<floatT, true, All, HaloDepthGauge, 18, 1>;

private:
    Gaugefield<floatT, true, HaloDepthGauge, R18> &_gauge;
    Spinor _din;
    Spinor _dw_din;
    Spinor _wilson_tmp;
    Spinor _shift_part;
    CloverField _fmunu_upper;
    CloverField _fmunu_lower;
    CloverField _fmunu_inv_upper;
    CloverField _fmunu_inv_lower;

public:
    explicit MDWFMobiusCloverOperatorWorkspace(Gaugefield<floatT, true, HaloDepthGauge, R18> &gauge,
                                               std::string name = "MDWF_mobius_clover_operator_workspace")
        : _gauge(gauge),
          _din(gauge.getComm(), name + "_din"),
          _dw_din(gauge.getComm(), name + "_dw_din"),
          _wilson_tmp(gauge.getComm(), name + "_wilson_tmp"),
          _shift_part(gauge.getComm(), name + "_shift_part"),
          _fmunu_upper(gauge.getComm(), name + "_fmunu_upper"),
          _fmunu_lower(gauge.getComm(), name + "_fmunu_lower"),
          _fmunu_inv_upper(gauge.getComm(), name + "_fmunu_inv_upper"),
          _fmunu_inv_lower(gauge.getComm(), name + "_fmunu_inv_lower") {}

    void apply(Spinor &spinor_out,
               const Spinor &spinor_in,
               const MDWFMobiusOperatorParameters<floatT> &params,
               floatT csw = 0.0,
               bool update = false) {
        applyMDWFMobiusCloverOperator<floatT, HaloDepthGauge, HaloDepthSpin, Ls>(
            spinor_out, _gauge, _din, _dw_din, _wilson_tmp,
            _fmunu_upper, _fmunu_lower, _fmunu_inv_upper, _fmunu_inv_lower,
            _shift_part, spinor_in, params, csw, update);
    }
};

template<class floatT, size_t HaloDepthGauge, size_t HaloDepthSpin, size_t Ls>
class MDWFMobiusCloverLinearOperator {
public:
    using Spinor = MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls>;
    using Gauge = Gaugefield<floatT, true, HaloDepthGauge, R18>;

private:
    MDWFMobiusOperatorParameters<floatT> _params;
    floatT _csw;
    MDWFMobiusCloverOperatorWorkspace<floatT, HaloDepthGauge, HaloDepthSpin, Ls> _workspace;

public:
    MDWFMobiusCloverLinearOperator(Gauge &gauge, floatT M5, floatT mf, floatT b5, floatT csw = 0.0,
                                   std::string name = "MDWF_mobius_clover_linear_operator")
        : _params(M5, mf, b5),
          _csw(csw),
          _workspace(gauge, name + "_workspace") {}

    void apply(Spinor &spinor_out, const Spinor &spinor_in, bool update = false) {
        _workspace.apply(spinor_out, spinor_in, _params, _csw, update);
    }

    const MDWFMobiusOperatorParameters<floatT> &params() const {
        return _params;
    }

    floatT mass() const {
        return _params.mass;
    }

    floatT csw() const {
        return _csw;
    }
};

/*
 * General-Mobius clover adjoint: same composition principle as
 * applyMDWFMobiusAdjointOperator, with D_W^dagger replaced by its
 * clover-capable form (gamma5 . applyMDWFCloverWilsonSlice(csw) . gamma5),
 * matching how MDWFAdjointOperator.h's applyMDWFAdjointCloverOperator
 * extends the Shamir adjoint. Din^dagger and Shift^dagger are unchanged
 * (MDWFFifthDimAdjointCoupling has no csw dependence).
 */
template<class floatT, size_t HaloDepthGauge, size_t HaloDepthSpin, size_t Ls>
void applyMDWFMobiusAdjointCloverOperator(MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &spinor_out,
                                          Gaugefield<floatT, true, HaloDepthGauge, R18> &gauge,
                                          MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &gamma5_in,
                                          MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &wilson_gamma5_out,
                                          MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &wilson_tmp,
                                          Spinorfield<floatT, true, All, HaloDepthGauge, 18, 1> &fmunu_upper,
                                          Spinorfield<floatT, true, All, HaloDepthGauge, 18, 1> &fmunu_lower,
                                          Spinorfield<floatT, true, All, HaloDepthGauge, 18, 1> &fmunu_inv_upper,
                                          Spinorfield<floatT, true, All, HaloDepthGauge, 18, 1> &fmunu_inv_lower,
                                          MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &dw_dagger,
                                          MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &din_dagger,
                                          MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &shift_dagger,
                                          const MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls> &spinor_in,
                                          const MDWFMobiusOperatorParameters<floatT> &params,
                                          floatT csw = 0.0,
                                          bool update = false) {
    applyMDWFGamma5<floatT, true, All, HaloDepthSpin, Ls>(gamma5_in, spinor_in, true);
    applyMDWFCloverWilsonSlice<floatT, HaloDepthGauge, HaloDepthSpin, Ls>(
        wilson_gamma5_out, gauge, wilson_tmp, fmunu_upper, fmunu_lower, fmunu_inv_upper, fmunu_inv_lower,
        gamma5_in, params.mass, csw);
    applyMDWFGamma5<floatT, true, All, HaloDepthSpin, Ls>(dw_dagger, wilson_gamma5_out);

    applyMDWFFifthDimAdjointCoupling<floatT, true, All, HaloDepthSpin, Ls>(
        din_dagger, dw_dagger, params.dinCoeff);

    applyMDWFFifthDimAdjointCoupling<floatT, true, All, HaloDepthSpin, Ls>(
        shift_dagger, spinor_in, params.shiftCoeff);

    spinor_out = din_dagger;
    spinor_out += shift_dagger;

    if (update) {
        mdwfUpdateHalo(spinor_out);
    }
}

template<class floatT, size_t HaloDepthGauge, size_t HaloDepthSpin, size_t Ls>
class MDWFMobiusAdjointCloverOperatorWorkspace {
public:
    using Spinor = MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls>;
    using CloverField = Spinorfield<floatT, true, All, HaloDepthGauge, 18, 1>;

private:
    Gaugefield<floatT, true, HaloDepthGauge, R18> &_gauge;
    Spinor _gamma5_in;
    Spinor _wilson_gamma5_out;
    Spinor _wilson_tmp;
    Spinor _dw_dagger;
    Spinor _din_dagger;
    Spinor _shift_dagger;
    CloverField _fmunu_upper;
    CloverField _fmunu_lower;
    CloverField _fmunu_inv_upper;
    CloverField _fmunu_inv_lower;

public:
    explicit MDWFMobiusAdjointCloverOperatorWorkspace(
        Gaugefield<floatT, true, HaloDepthGauge, R18> &gauge,
        std::string name = "MDWF_mobius_adjoint_clover_operator_workspace")
        : _gauge(gauge),
          _gamma5_in(gauge.getComm(), name + "_gamma5_in"),
          _wilson_gamma5_out(gauge.getComm(), name + "_wilson_gamma5_out"),
          _wilson_tmp(gauge.getComm(), name + "_wilson_tmp"),
          _dw_dagger(gauge.getComm(), name + "_dw_dagger"),
          _din_dagger(gauge.getComm(), name + "_din_dagger"),
          _shift_dagger(gauge.getComm(), name + "_shift_dagger"),
          _fmunu_upper(gauge.getComm(), name + "_fmunu_upper"),
          _fmunu_lower(gauge.getComm(), name + "_fmunu_lower"),
          _fmunu_inv_upper(gauge.getComm(), name + "_fmunu_inv_upper"),
          _fmunu_inv_lower(gauge.getComm(), name + "_fmunu_inv_lower") {}

    void apply(Spinor &spinor_out,
               const Spinor &spinor_in,
               const MDWFMobiusOperatorParameters<floatT> &params,
               floatT csw = 0.0,
               bool update = false) {
        applyMDWFMobiusAdjointCloverOperator<floatT, HaloDepthGauge, HaloDepthSpin, Ls>(
            spinor_out, _gauge, _gamma5_in, _wilson_gamma5_out, _wilson_tmp,
            _fmunu_upper, _fmunu_lower, _fmunu_inv_upper, _fmunu_inv_lower,
            _dw_dagger, _din_dagger, _shift_dagger, spinor_in, params, csw, update);
    }
};

template<class floatT, size_t HaloDepthGauge, size_t HaloDepthSpin, size_t Ls>
class MDWFMobiusCloverAdjointLinearOperator {
public:
    using Spinor = MDWFSpinor<floatT, true, All, HaloDepthSpin, Ls>;
    using Gauge = Gaugefield<floatT, true, HaloDepthGauge, R18>;

private:
    MDWFMobiusOperatorParameters<floatT> _params;
    floatT _csw;
    MDWFMobiusAdjointCloverOperatorWorkspace<floatT, HaloDepthGauge, HaloDepthSpin, Ls> _workspace;

public:
    MDWFMobiusCloverAdjointLinearOperator(Gauge &gauge, floatT M5, floatT mf, floatT b5, floatT csw = 0.0,
                                          std::string name = "MDWF_mobius_clover_adjoint_linear_operator")
        : _params(M5, mf, b5),
          _csw(csw),
          _workspace(gauge, name + "_workspace") {}

    void apply(Spinor &spinor_out, const Spinor &spinor_in, bool update = false) {
        _workspace.apply(spinor_out, spinor_in, _params, _csw, update);
    }

    const MDWFMobiusOperatorParameters<floatT> &params() const {
        return _params;
    }

    floatT mass() const {
        return _params.mass;
    }

    floatT csw() const {
        return _csw;
    }
};
