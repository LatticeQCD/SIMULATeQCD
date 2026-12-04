/*
 * DSDR determinant ratio (MDWFDSDRFermionActions.h) and the plaquette + rectangle (Iwasaki) gauge action
 * (MDWFHmcRectangleGaugeForce, MDWFHmc.h).
 *
 * mode = unit (lattice from the parameter file, e.g. 8^4; nontrivial configuration from three always-accepted
 * trajectories of the DSDR-only HMC from the unit start; twists, M5, gauge c1, fermion BCs from the parameter file):
 *
 *   A. Operator M(mu) = D_W(-M5) + i mu gamma5 (mu = second twist):
 *      1. even/odd blocks against the full operator: with x_o = -M_oo^-1 M_oe x_e, M (x_e, x_o) = (Mhat x_e, 0);
 *      2. adjoints: <y, Mhat x> = <Mhat^+ y, x> and <y, M x> = <M^+ y, x>;
 *      3. gamma5-hermiticity of D_W: |M x|^2 = |D_W x|^2 + mu^2 |x|^2 (the cross term vanishes);
 *      all to 1e-12 relative.
 *   B. DSDR ladder (MDWFDSDRHmc, tau = 0.2):
 *      1. heatbath identity per factor (action = noise norm, 1e-8);
 *      2. a factor with equal twists: action = |phi|^2 and force / force of the lightest factor below 1e-6;
 *      3. finite-difference force, dS/dt along exp(i t P) U (h = 1e-4) against i sum tr(P ipdot), whole ladder and
 *         each factor, relative 1e-5;
 *      4. Delta H ratios between 3 and 6 for 8/16/32 steps (tau = 0.2).
 *   C. Gauge action:
 *      1. plaquette + rectangle at (3 beta/5, c1 = -1/12) = SIMULATeQCD's Symanzik action -(3 beta/5) symanzik() at
 *         beta (action relative 1e-12, force 1e-12 absolute per link);
 *      2. finite-difference force of the rectangle action at the parameter-file c1, relative 1e-6.
 *
 * mode = eofa: EOFA action unit tests on Gaugefile or a random configuration, see runMDWFEofaUnitTest.
 *
 * Usage (from the build's testing directory): ./mdwfDSDRTest [param file] [key=value ...]
 * Parameters: parameter/tests/mdwfDSDRTest.param. Single rank.
 */

#include "../simulateqcd.h"
#include "../experimental/mdwf/MDWFDSDRFermionActions.h"
#include "../experimental/mdwf/MDWFEofaFermionAction.h"
#include "../experimental/mdwf/MDWFEvenOddFermionActions.h"
#include "../experimental/mdwf/MDWFHmc.h"
#include "../experimental/mdwf/MDWFRhmcFermionActions.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

class MDWFDSDRTestParameters : public LatticeParameters {
public:
    Parameter<std::string> mode;
    Parameter<double> M5;
    DynamicParameter<double> dsdr_twists;
    Parameter<int> antiperiodic_t;
    Parameter<double> gauge_c1;
    Parameter<double> precision;
    Parameter<int> max_iter;
    // mode = eofa: Mobius operator
    Parameter<int> Ls;
    Parameter<double> b5;
    Parameter<int> force_halos;
    // mode = eofa (unit tests E0-E6): EOFA masses m1 < m2 and heatbath approximation
    Parameter<double> eofa_m1;
    Parameter<double> eofa_m2;
    Parameter<double> eofa_lambda_low;
    Parameter<double> eofa_lambda_high;
    Parameter<double> eofa_error;

    MDWFDSDRTestParameters() {
        addDefault(mode, "mode", std::string("unit"));
        addDefault(M5, "M5", 1.8);
        addOptional(dsdr_twists, "dsdr_twists");
        addDefault(antiperiodic_t, "antiperiodic_t", 1);
        addDefault(gauge_c1, "gauge_c1", -0.331);
        addDefault(precision, "precision", 1e-12);
        addDefault(max_iter, "max_iter", 100000);
        addDefault(Ls, "Ls", 16);
        addDefault(b5, "b5", 1.9);
        addDefault(force_halos, "force_halos", 1);
        addDefault(eofa_m1, "eofa_m1", 0.04122);
        addDefault(eofa_m2, "eofa_m2", 1.0);
        addDefault(eofa_lambda_low, "eofa_lambda_low", 1.0);
        addDefault(eofa_lambda_high, "eofa_lambda_high", 12.0);
        addDefault(eofa_error, "eofa_error", 1e-10);
    }
};

template<size_t HaloDepth>
using DSDRHostGauge = Gaugefield<double, false, HaloDepth, R18>;
template<size_t HaloDepth>
using DSDRGauge = Gaugefield<double, true, HaloDepth, R18>;

template<size_t HaloDepth>
double mdwfDSDRMaxLinkDiff(DSDRHostGauge<HaloDepth> &a, DSDRHostGauge<HaloDepth> &b) {
    typedef GIndexer<All, HaloDepth> GInd;
    const SU3Accessor<double, R18> aAcc = a.getAccessor();
    const SU3Accessor<double, R18> bAcc = b.getAccessor();
    double maxDiff = 0.0;
    for (size_t i = 0; i < GInd::getLatData().vol4; i++) {
        const gSite site = GInd::getSite(i);
        for (uint8_t mu = 0; mu < 4; mu++) {
            const gSiteMu siteMu = GInd::getSiteMu(site, mu);
            maxDiff = std::max(maxDiff, static_cast<double>(infnorm(aAcc.getLink(siteMu) - bAcc.getLink(siteMu))));
        }
    }
    return maxDiff;
}

// sqrt of the mean over links of -tr(K K) (the driver's forceRms).
template<size_t HaloDepth>
double mdwfDSDRForceRms(DSDRHostGauge<HaloDepth> &f) {
    typedef GIndexer<All, HaloDepth> GInd;
    const SU3Accessor<double, R18> acc = f.getAccessor();
    double sum = 0.0;
    for (size_t i = 0; i < GInd::getLatData().vol4; i++) {
        const gSite site = GInd::getSite(i);
        for (uint8_t mu = 0; mu < 4; mu++) {
            const SU3<double> k = acc.getLink(GInd::getSiteMu(site, mu));
            sum += -tr_d(k, k);
        }
    }
    return std::sqrt(sum / (4.0 * static_cast<double>(GInd::getLatData().vol4)));
}

// i sum tr(P K): dS/dt along exp(i t P) U predicted by the force K.
template<size_t HaloDepth>
double mdwfDSDRAlongMomenta(CommunicationBase &commBase, DSDRGauge<HaloDepth> &momenta, DSDRHostGauge<HaloDepth> &force) {
    typedef GIndexer<All, HaloDepth> GInd;
    DSDRHostGauge<HaloDepth> pHost(commBase, "MDWF_dsdr_pmom_host");
    pHost = momenta;
    const SU3Accessor<double, R18> pAcc = pHost.getAccessor();
    const SU3Accessor<double, R18> fAcc = force.getAccessor();
    COMPLEX(double) sum(0.0, 0.0);
    for (size_t i = 0; i < GInd::getLatData().vol4; i++) {
        const gSite site = GInd::getSite(i);
        for (uint8_t mu = 0; mu < 4; mu++) {
            const gSiteMu siteMu = GInd::getSiteMu(site, mu);
            sum += tr_c(pAcc.getLink(siteMu), fAcc.getLink(siteMu));
        }
    }
    return real(COMPLEX(double)(0.0, 1.0) * sum);
}

template<size_t HaloDepth>
bool runMDWFDSDRUnitTest(CommunicationBase &commBase, MDWFDSDRTestParameters &tp, const std::vector<double> &twists) {
    using Gauge = DSDRGauge<HaloDepth>;
    using HostGauge = DSDRHostGauge<HaloDepth>;
    using Hmc = MDWFDSDRHmc<HaloDepth, 8>;
    using Ladder = MDWFDSDRFermionAction<HaloDepth>;
    using Factor = MDWFDSDRRatioFermionAction<HaloDepth>;
    using EvenOdd = MDWFTwistedWilsonEvenOdd<HaloDepth>;
    using SpinorE = typename EvenOdd::SpinorE;
    using SpinorO = typename EvenOdd::SpinorO;
    using SpinorAll = typename EvenOdd::SpinorAll;

    MDWFHmcParameters param{};
    param.beta = 2.2;
    param.M5 = tp.M5();
    param.tau = 0.2;
    param.steps = 8;
    param.gauge_substeps = 4;
    param.max_iter = tp.max_iter();
    param.precision = tp.precision();
    param.antiperiodic_t = tp.antiperiodic_t() != 0;
    param.rectangle_gauge = true;
    param.gauge_c1 = tp.gauge_c1();
    param.dsdr_twists = twists;

    Gauge gauge(commBase, "MDWF_dsdr_gauge");
    gauge.one();
    gauge.updateAll();
    grnd_state<false> h_rand;
    grnd_state<true> d_rand;
    h_rand.make_rng_state(20261005);
    d_rand = h_rand;
    Hmc hmc(commBase, gauge, param, d_rand.state);
    Ladder &ladder = hmc.fermion();
    std::mt19937_64 acceptRng(1UL);
    for (int traj = 0; traj < 3; traj++) {
        const MDWFHmcTrajectoryResult r = hmc.trajectory(false, acceptRng);
        GaugeAction<double, true, HaloDepth, R18> action(gauge);
        rootLogger.info("MDWF DSDR test start trajectory ", traj + 1, ": Delta H = ", r.delta_h, ", plaquette = ",
                        action.plaquette());
    }
    rootLogger.info("MDWF DSDR test: twists ", ladder.describe(), " (", ladder.factorCount(), " factors), M5 = ",
                    param.M5, ", Iwasaki-type gauge c1 = ", param.gauge_c1, ", beta = ", param.beta,
                    ", fermion BCs in time: ", param.antiperiodic_t ? "antiperiodic" : "periodic");

    // --- A. Operator. ---
    Gauge &fgauge = hmc.fermionGauge();
    const double mu = twists.size() > 1 ? twists[1] : twists[0];
    EvenOdd eo(fgauge, param.M5, mu, "MDWF_dsdr_teo");
    EvenOdd eo0(fgauge, param.M5, 0.0, "MDWF_dsdr_teo0");
    SpinorE xe(commBase, "MDWF_dsdr_xe"), ye(commBase, "MDWF_dsdr_ye"), te(commBase, "MDWF_dsdr_te"),
        se(commBase, "MDWF_dsdr_se");
    SpinorO xo(commBase, "MDWF_dsdr_xo"), yo(commBase, "MDWF_dsdr_yo"), to(commBase, "MDWF_dsdr_to");
    SpinorAll xa(commBase, "MDWF_dsdr_xa"), ya(commBase, "MDWF_dsdr_ya"), ta(commBase, "MDWF_dsdr_ta"),
        sa(commBase, "MDWF_dsdr_sa");
    auto dot = [](auto &a, auto &b) {
        const std::vector<COMPLEX(double)> d = a.dotProductStacked(b);
        return d.at(0);
    };

    // 1. Even/odd blocks against the full operator.
    xe.gauss(d_rand.state);
    xe.updateAll();
    eo.Moe(to, xe);
    eo.MooInv(xo, to);
    xo *= COMPLEX(double)(-1.0, 0.0);
    EvenOdd::merge(xa, xe, xo);
    eo.applyFull(ya, xa, false);
    EvenOdd::split(ye, yo, ya);
    eo.schur(se, xe, false);
    te = ye;
    te -= se;
    const double a1Even = std::sqrt(real<double>(dot(te, te)) / real<double>(dot(se, se)));
    const double a1Odd = std::sqrt(real<double>(dot(yo, yo)) / real<double>(dot(se, se)));
    const bool a1Passed = a1Even <= 1e-12 && a1Odd <= 1e-12;
    rootLogger.info("MDWF DSDR test A1 (mu = ", mu, "): |even part of M(x_e, x_o) - Mhat x_e| / |Mhat x_e| = ", a1Even,
                    ", |odd part| / |Mhat x_e| = ", a1Odd, ", passed = ", a1Passed);

    // 2. Adjoints.
    ye.gauss(d_rand.state);
    ye.updateAll();
    eo.schur(se, xe, false);
    eo.schur(te, ye, true);
    const COMPLEX(double) lhsE = dot(ye, se);
    const COMPLEX(double) rhsE = dot(te, xe);
    const double a2Schur = abs(lhsE - rhsE) / abs(lhsE);
    xa.gauss(d_rand.state);
    xa.updateAll();
    ya.gauss(d_rand.state);
    ya.updateAll();
    eo.applyFull(sa, xa, false);
    eo.applyFull(ta, ya, true);
    const COMPLEX(double) lhsA = dot(ya, sa);
    const COMPLEX(double) rhsA = dot(ta, xa);
    const double a2Full = abs(lhsA - rhsA) / abs(lhsA);
    const bool a2Passed = a2Schur <= 1e-12 && a2Full <= 1e-12;
    rootLogger.info("MDWF DSDR test A2 adjoints: Schur relative difference ", a2Schur, ", full ", a2Full,
                    ", passed = ", a2Passed);

    // 3. |M x|^2 = |D_W x|^2 + mu^2 |x|^2.
    eo.applyFull(sa, xa, false);
    eo0.applyFull(ta, xa, false);
    const double mx2 = real<double>(dot(sa, sa));
    const double dx2 = real<double>(dot(ta, ta));
    const double x2 = real<double>(dot(xa, xa));
    const double a3 = std::abs(mx2 - dx2 - mu * mu * x2) / mx2;
    const bool a3Passed = a3 <= 1e-12;
    rootLogger.info("MDWF DSDR test A3 gamma5-hermiticity: |M x|^2 = ", mx2, ", |D_W x|^2 + mu^2 |x|^2 = ",
                    dx2 + mu * mu * x2, ", relative difference ", a3, ", passed = ", a3Passed);

    // --- B. DSDR ladder. ---
    hmc.refreshMomenta();
    hmc.heatbath();
    bool b1Passed = true;
    for (size_t i = 0; i < ladder.factorCount(); i++) {
        Factor &f = ladder.factor(i);
        f.action();
        const double rel = std::abs(f.lastPseudofermionAction() - f.noiseNorm2()) / std::max(1.0, f.noiseNorm2());
        b1Passed = b1Passed && rel <= 1e-8;
        rootLogger.info("MDWF DSDR test B1 factor ", i, " (", f.muNumerator(), " / ", f.muDenominator(),
                        "): action ", f.lastPseudofermionAction(), ", noise ", f.noiseNorm2(), ", relative difference ",
                        rel, ", CG iterations ", f.lastIterations());
    }

    HostGauge gaugeHost(commBase, "MDWF_dsdr_gauge_host");
    HostGauge fA(commBase, "MDWF_dsdr_fa");
    HostGauge fB(commBase, "MDWF_dsdr_fb");
    gaugeHost = hmc.fermionGauge();
    bool b2Passed = false;
    {
        Factor eq(commBase, fgauge, param, twists.back(), twists.back(), "MDWF_dsdr_eq");
        eq.heatbath(d_rand.state);
        const double s = eq.action();
        const double phi2 = real<double>(dot(eq.phi(), eq.phi()));
        eq.force(fA, gaugeHost);
        ladder.forceFactor(0, fB, gaugeHost);
        const double ratio = mdwfDSDRForceRms<HaloDepth>(fA) / mdwfDSDRForceRms<HaloDepth>(fB);
        const double rel = std::abs(s - phi2) / phi2;
        b2Passed = rel <= 1e-10 && ratio <= 1e-6;
        rootLogger.info("MDWF DSDR test B2 equal twists ", twists.back(), ": action ", s, ", |phi|^2 ", phi2,
                        " (relative difference ", rel, "), force rms / lightest factor's ", ratio, ", passed = ",
                        b2Passed);
    }

    const double h = 1e-4;
    Gauge saved(commBase, "MDWF_dsdr_saved");
    auto numerical = [&](const std::function<double()> &action) {
        saved = gauge;
        hmc.evolveQ(h);
        const double plus = action();
        gauge = saved;
        gauge.updateAll();
        hmc.evolveQ(-h);
        const double minus = action();
        gauge = saved;
        gauge.updateAll();
        return (plus - minus) / (2.0 * h);
    };
    bool b3Passed = true;
    {
        const double analytic = hmc.fermionForceAlongMomenta();
        const double num = numerical([&]() { return hmc.fermionAction(); });
        const double rel = std::abs(num - analytic) / std::max(std::abs(analytic), 1e-300);
        b3Passed = b3Passed && rel <= 1e-5;
        rootLogger.info("MDWF DSDR test B3 whole ladder: dS/dt numerical ", num, ", from the force ", analytic,
                        ", relative difference ", rel);
    }
    for (size_t i = 0; i < ladder.factorCount(); i++) {
        gaugeHost = hmc.fermionGauge();
        ladder.forceFactor(i, fA, gaugeHost);
        const double analytic = mdwfDSDRAlongMomenta<HaloDepth>(commBase, hmc.momenta(), fA);
        const double num = numerical([&]() {
            hmc.fermionGauge();   // re-derives the fermion links from the moved gauge field
            return ladder.factor(i).action();
        });
        const double rel = std::abs(num - analytic) / std::max(std::abs(analytic), 1e-300);
        b3Passed = b3Passed && rel <= 1e-5;
        rootLogger.info("MDWF DSDR test B3 factor ", i, ": dS/dt numerical ", num, ", from the force ", analytic,
                        ", relative difference ", rel, ", force rms ", mdwfDSDRForceRms<HaloDepth>(fA));
    }
    rootLogger.info("MDWF DSDR test B3 passed = ", b3Passed);

    hmc.refreshMomenta();
    hmc.heatbath();
    Gauge startGauge(commBase, "MDWF_dsdr_start_gauge");
    Gauge startMomenta(commBase, "MDWF_dsdr_start_momenta");
    startGauge = gauge;
    startMomenta = hmc.momenta();
    const std::array<int, 3> stepCounts{{8, 16, 32}};
    std::array<double, 3> deltaH{};
    for (size_t i = 0; i < stepCounts.size(); i++) {
        gauge = startGauge;
        gauge.updateAll();
        hmc.momenta() = startMomenta;
        hmc.momenta().updateAll();
        const MDWFHmcEnergy restored = hmc.energy();
        hmc.integrate(stepCounts[i], 1);
        deltaH[i] = hmc.energy().total() - restored.total();
        rootLogger.info("MDWF DSDR test B4 scaling: steps = ", stepCounts[i], ", Delta H = ", deltaH[i]);
    }
    const double r1 = std::abs(deltaH[0]) / std::max(std::abs(deltaH[1]), 1e-300);
    const double r2 = std::abs(deltaH[1]) / std::max(std::abs(deltaH[2]), 1e-300);
    const bool b4Passed = r1 >= 3.0 && r1 <= 6.0 && r2 >= 3.0 && r2 <= 6.0;
    rootLogger.info("MDWF DSDR test B4 scaling: ratios ", r1, ", ", r2, " (leapfrog expects 4), passed = ", b4Passed);

    // --- C. Gauge action. ---
    gauge = startGauge;
    gauge.updateAll();
    bool c1Passed = false;
    {
        const double betaS = 3.0;
        GaugeAction<double, true, HaloDepth, R18> action(gauge);
        const double sSym = -(3.0 * betaS / 5.0) * static_cast<double>(action.symanzik());
        const double sRect = mdwfRectangleGaugeAction<HaloDepth>(gauge, 3.0 * betaS / 5.0, -1.0 / 12.0);
        Gauge fSymDev(commBase, "MDWF_dsdr_fsym");
        Gauge fRectDev(commBase, "MDWF_dsdr_frect");
        fSymDev.iterateOverBulkAllMu(MDWFHmcSymanzikGaugeForce<HaloDepth>(gauge.getAccessor(), betaS));
        fRectDev.iterateOverBulkAllMu(MDWFHmcRectangleGaugeForce<HaloDepth>(
            gauge.getAccessor(), 3.0 * betaS / 5.0, 1.0 + 8.0 / 12.0, -1.0 / 12.0));
        fA = fSymDev;
        fB = fRectDev;
        const double forceDiff = mdwfDSDRMaxLinkDiff<HaloDepth>(fA, fB);
        const double rel = std::abs(sSym - sRect) / std::abs(sSym);
        c1Passed = rel <= 1e-12 && forceDiff <= 1e-12;
        rootLogger.info("MDWF DSDR test C1 rectangle (3 beta/5, c1 = -1/12) vs Symanzik (beta = ", betaS, "): action ",
                        sRect, " vs ", sSym, " (relative difference ", rel, "), max force difference ", forceDiff,
                        " (force rms ", mdwfDSDRForceRms<HaloDepth>(fA), "), passed = ", c1Passed);
    }
    bool c2Passed = false;
    {
        hmc.refreshMomenta();
        Gauge fDev(commBase, "MDWF_dsdr_fgauge");
        hmc.gaugeForce(fDev);
        fA = fDev;
        const double analytic = mdwfDSDRAlongMomenta<HaloDepth>(commBase, hmc.momenta(), fA);
        const double num = numerical([&]() { return hmc.gaugeAction(); });
        const double rel = std::abs(num - analytic) / std::max(std::abs(analytic), 1e-300);
        c2Passed = rel <= 1e-6;
        rootLogger.info("MDWF DSDR test C2 rectangle gauge force (c1 = ", param.gauge_c1, "): dS/dt numerical ", num,
                        ", from the force ", analytic, ", relative difference ", rel, ", passed = ", c2Passed);
    }

    const bool passed = a1Passed && a2Passed && a3Passed && b1Passed && b2Passed && b3Passed && b4Passed && c1Passed
                        && c2Passed;
    rootLogger.info("MDWF DSDR test summary: A1 ", a1Passed, ", A2 ", a2Passed, ", A3 ", a3Passed, ", B1 ", b1Passed,
                    ", B2 ", b2Passed, ", B3 ", b3Passed, ", B4 ", b4Passed, ", C1 ", c1Passed, ", C2 ", c2Passed);
    return passed;
}

// Common MDWFHmcParameters for the EOFA tests.
inline MDWFHmcParameters mdwfEofaTestParameters(MDWFDSDRTestParameters &tp) {
    MDWFHmcParameters param{};
    param.beta = tp.beta.isSet() ? tp.beta() : 1.8;
    param.M5 = tp.M5();
    param.b5 = tp.b5();
    param.csw = 0.0;
    param.mf = tp.eofa_m1();
    param.pv_mass = tp.eofa_m2();
    param.rhmc.ms = tp.eofa_m1();
    param.max_iter = tp.max_iter();
    param.precision = tp.precision();
    param.antiperiodic_t = tp.antiperiodic_t() != 0;
    param.rectangle_gauge = true;
    param.gauge_c1 = tp.gauge_c1();
    param.tau = 0.2;
    param.steps = 4;
    param.gauge_substeps = 1;
    param.eofa.lambda_low = tp.eofa_lambda_low();
    param.eofa.lambda_high = tp.eofa_lambda_high();
    param.eofa.error = tp.eofa_error();
    return param;
}

/*
 * mode = eofa: EOFA action (MDWFEofaFermionAction.h) unit tests on the configuration Gaugefile (or a random one):
 *   E1. two-mass operator M(m_+, m_-), m_+ != m_-: M_oo M_oo^-1 = 1 (and dagger), and the even/odd full solves
 *       M x = b, M^+ y = b checked with the block form of M (relative 1e-9);
 *   E2. K hermitian: <a, K b> = <K a, b> (relative 1e-9);
 *   E3. the force identity g5 R D_-^+ M^-+ R g5 I_u P phi = M^-1 D_- I_u P phi for both chiralities (1e-8);
 *   E4. heatbath: S(phi) = |eta|^2 (relative 1e-8, with the Remez error eofa_error);
 *   E5. finite-difference force: dS/dt along exp(i t P) U against i sum tr(P ipdot) (relative 1e-5).
 */
template<size_t HaloDepth, size_t Ls>
bool runMDWFEofaUnitTest(CommunicationBase &commBase, MDWFDSDRTestParameters &tp) {
    using Gauge = DSDRGauge<HaloDepth>;
    using Action = MDWFEofaRatioFermionAction<HaloDepth, Ls>;
    using Hmc = MDWFHmcDriver<HaloDepth, Ls, Action>;
    using Solver = typename Action::Solver;
    using EvenOdd = typename Solver::EvenOdd;
    using SpinorAll = typename EvenOdd::SpinorAll;
    using SpinorE = typename EvenOdd::SpinorE;
    using SpinorO = typename EvenOdd::SpinorO;
    using Spinor4 = typename Action::Spinor;

    const MDWFHmcParameters param = mdwfEofaTestParameters(tp);
    grnd_state<false> h_rand;
    grnd_state<true> d_rand;
    h_rand.make_rng_state(20261006);
    d_rand = h_rand;
    Gauge gauge(commBase, "MDWF_eofat_gauge");
    if (tp.GaugefileName.isSet()) {
        gauge.readconf_nersc(tp.GaugefileName());
    } else {
        gauge.random(d_rand.state);
    }
    gauge.updateAll();
    Hmc hmc(commBase, gauge, param, d_rand.state);
    Gauge &fgauge = hmc.fermionGauge();
    Action &action = hmc.fermion();
    rootLogger.info("MDWF EOFA test: Ls = ", Ls, ", M5 = ", param.M5, ", b5 = ", param.b5, ", m1 = ", param.rhmc.ms,
                    ", m2 = ", param.pv_mass, ", heatbath approximation order ", action.inverseSqrt().order,
                    " on [", param.eofa.lambda_low, ", ", param.eofa.lambda_high, "] (error ",
                    action.inverseSqrt().max_relative_error, ")");
    auto rel = [](double a, double b) { return std::abs(a - b) / std::max(std::abs(b), 1e-300); };
    auto norm5 = [](auto &v) {
        double n = 0.0;
        for (const auto &d : v.dotProductStacked(v)) {
            n += real<double>(d);
        }
        return std::sqrt(n);
    };

    // E0: fused Schur operator (c_sw = 0) against the block path, double and float, one and two boundary masses.
    bool e0Passed = true;
    {
        using EvenOddF = MDWFMobiusCloverEvenOdd<float, HaloDepth, HaloDepth, Ls>;
        using SpinorEF = typename EvenOddF::SpinorE;
        Gaugefield<float, true, HaloDepth, R18> gaugeF(commBase, "MDWF_eofat_gaugef");
        gaugeF.convert_precision(fgauge);
        gaugeF.updateAll();
        const bool saved = mdwfFusedSchur();
        double errD = 0.0, errF = 0.0;
        const double masses[2][2] = {{0.1, 0.1}, {0.1, 0.7}};
        for (const auto &m : masses) {
            EvenOdd eo(fgauge, param.M5, m[0], param.b5, 0.0, "MDWF_eofat_fe");
            eo.setMasses(m[0], m[1]);
            eo.refresh();
            EvenOddF eoF(gaugeF, static_cast<float>(param.M5), 0.1f, static_cast<float>(param.b5), 0.0f,
                         "MDWF_eofat_ff");
            eoF.refreshFrom(eo);
            SpinorAll all(commBase, "MDWF_eofat_fall");
            SpinorE v(commBase, "MDWF_eofat_fv"), r1(commBase, "MDWF_eofat_fr1"), r2(commBase, "MDWF_eofat_fr2");
            SpinorO junk(commBase, "MDWF_eofat_fjunk");
            SpinorEF vF(commBase, "MDWF_eofat_fvf"), r1F(commBase, "MDWF_eofat_fr1f"), r2F(commBase, "MDWF_eofat_fr2f");
            all.gauss(d_rand.state);
            EvenOdd::split(v, junk, all);
            vF.convert_precision(v);
            for (int dagger = 0; dagger < 2; dagger++) {
                mdwfFusedSchur() = false;
                eo.schur(r1, v, dagger);
                eoF.schur(r1F, vF, dagger);
                mdwfFusedSchur() = true;
                eo.schur(r2, v, dagger);
                eoF.schur(r2F, vF, dagger);
                r2.template axpyThisB<64>(-1.0, r1);
                errD = std::max(errD, norm5(r2) / norm5(r1));
                r2F.template axpyThisB<64>(-1.0f, r1F);
                errF = std::max(errF, norm5(r2F) / norm5(r1F));
            }
        }
        mdwfFusedSchur() = saved;
        e0Passed = errD <= 1e-13 && errF <= 1e-5;
        rootLogger.info("MDWF EOFA test E0 fused Schur operator vs block path (Mhat and Mhat^+, m_+ = m_- and "
                        "m_+ != m_-): max relative difference double ", errD, ", float ", errF, ", passed = ",
                        e0Passed);
    }

    // E1
    bool e1Passed = true;
    {
        const double mPlus = 0.1, mMinus = 0.7;
        Solver solver(fgauge, param.M5, mPlus, param.b5, 0.0, "MDWF_eofat_sol");
        EvenOdd &eo = solver.evenOdd();
        eo.setMasses(mPlus, mMinus);
        eo.refresh();
        SpinorAll b(commBase, "MDWF_eofat_b"), x(commBase, "MDWF_eofat_x"), mx(commBase, "MDWF_eofat_mx");
        SpinorE xe(commBase, "MDWF_eofat_xe"), ae(commBase, "MDWF_eofat_ae"), be(commBase, "MDWF_eofat_be");
        SpinorO xo(commBase, "MDWF_eofat_xo"), ao(commBase, "MDWF_eofat_ao"), bo(commBase, "MDWF_eofat_bo");
        b.gauss(d_rand.state);
        b.updateAll();
        double invErr = 0.0;
        EvenOdd::split(xe, xo, b);
        for (int dagger = 0; dagger < 2; dagger++) {
            eo.Moo(ao, xo, dagger);
            eo.MooInv(bo, ao, dagger);
            bo.template axpyThisB<64>(-1.0, xo);
            invErr = std::max(invErr, norm5(bo) / norm5(xo));
        }
        double solveErr = 0.0;
        for (int dagger = 0; dagger < 2; dagger++) {
            if (dagger) {
                solver.solveDagger(x, b, param.max_iter, 1e-12);
            } else {
                solver.solve(x, b, param.max_iter, 1e-12);
            }
            EvenOdd::split(xe, xo, x);
            if (!dagger) {
                eo.Mee(ae, xe);
                eo.Meo(be, xo);
                ae += be;
                eo.Moe(ao, xe);
                eo.Moo(bo, xo);
                ao += bo;
            } else {
                eo.Mee(ae, xe, true);
                eo.MoeDagger(be, xo);
                ae += be;
                eo.MeoDagger(ao, xe);
                eo.Moo(bo, xo, true);
                ao += bo;
            }
            EvenOdd::merge(mx, ae, ao);
            mx.template axpyThisB<64>(-1.0, b);
            solveErr = std::max(solveErr, norm5(mx) / norm5(b));
        }
        e1Passed = invErr <= 1e-12 && solveErr <= 1e-9;
        rootLogger.info("MDWF EOFA test E1 two-mass operator (m_+ = ", mPlus, ", m_- = ", mMinus,
                        "): max |M_oo^-1 M_oo v - v| / |v| = ", invErr, ", max |M x - b| / |b| (x = M^-1 b, M^-+ b) = ",
                        solveErr, ", passed = ", e1Passed);
    }

    // E6: the full-operator mixed-precision solver (EOFA heatbath / action path) with m_+ != m_-, fast and original
    // mixed CG, against the double solver.
    bool e6Passed = true;
    {
        using MixedSolver = typename Action::MixedSolver;
        const double mPlus = 0.1, mMinus = 0.7;
        Solver solver(fgauge, param.M5, mPlus, param.b5, 0.0, "MDWF_eofat_e6d");
        MixedSolver mixed(fgauge, param.M5, mPlus, param.b5, 0.0, "MDWF_eofat_e6m", 0.1);
        solver.evenOdd().setMasses(mPlus, mMinus);
        mixed.evenOdd().setMasses(mPlus, mMinus);
        SpinorAll b(commBase, "MDWF_eofat_e6b"), xd(commBase, "MDWF_eofat_e6xd"), xm(commBase, "MDWF_eofat_e6xm");
        b.gauss(d_rand.state);
        b.updateAll();
        const bool savedFast = mdwfFastMixedCG();
        double err[2] = {0.0, 0.0};
        for (int fast = 0; fast < 2; fast++) {
            mdwfFastMixedCG() = fast != 0;
            for (int dagger = 0; dagger < 2; dagger++) {
                if (dagger) {
                    solver.solveDagger(xd, b, param.max_iter, 1e-10);
                    mixed.solveDagger(xm, b, param.max_iter, 1e-10);
                } else {
                    solver.solve(xd, b, param.max_iter, 1e-10);
                    mixed.solve(xm, b, param.max_iter, 1e-10);
                }
                xm.template axpyThisB<64>(-1.0, xd);
                err[fast] = std::max(err[fast], norm5(xm) / norm5(xd));
            }
        }
        mdwfFastMixedCG() = savedFast;
        e6Passed = err[0] <= 1e-7 && err[1] <= 1e-7;
        rootLogger.info("MDWF EOFA test E6 mixed full-operator solves (m_+ = ", mPlus, ", m_- = ", mMinus,
                        "): max |x_mixed - x_double| / |x_double|, original CG ", err[0], ", fast CG ", err[1],
                        ", passed = ", e6Passed);
    }

    // E2
    bool e2Passed = false;
    {
        Spinor4 a(commBase, "MDWF_eofat_4a"), c(commBase, "MDWF_eofat_4c"), ka(commBase, "MDWF_eofat_4ka"),
            kc(commBase, "MDWF_eofat_4kc");
        a.gauss(d_rand.state);
        c.gauss(d_rand.state);
        action.applyKForTest(ka, a);
        action.applyKForTest(kc, c);
        const COMPLEX(double) left = a.dotProductStacked(kc)[0];
        const COMPLEX(double) right = ka.dotProductStacked(c)[0];
        const double diff = abs(left - right) / abs(left);
        const double aka = real<double>(a.dotProductStacked(ka)[0]) / real<double>(a.dotProductStacked(a)[0]);
        e2Passed = diff <= 1e-9;
        rootLogger.info("MDWF EOFA test E2 hermiticity: <a, K c> = ", left, ", <K a, c> = ", right,
                        ", relative difference ", diff, "; <a, K a> / <a, a> = ", aka, ", passed = ", e2Passed);
    }

    // E3, E4 (heatbath fills phi)
    hmc.refreshMomenta();
    hmc.heatbath();
    const double e4Err = action.lastHeatbathError();
    const bool e4Passed = e4Err <= 1e-8;
    rootLogger.info("MDWF EOFA test E4 heatbath: |S(phi) / |eta|^2 - 1| = ", e4Err, ", passed = ", e4Passed);
    const double e3Plus = action.forceIdentityCheck(true);
    const double e3Minus = action.forceIdentityCheck(false);
    const bool e3Passed = e3Plus <= 1e-8 && e3Minus <= 1e-8;
    rootLogger.info("MDWF EOFA test E3 force identity x = g5 R D_-^+ y: relative difference P_+ ", e3Plus, ", P_- ",
                    e3Minus, ", passed = ", e3Passed);

    // E5
    bool e5Passed = false;
    {
        const double h = 1e-4;
        Gauge saved(commBase, "MDWF_eofat_saved");
        const double analytic = hmc.fermionForceAlongMomenta();
        saved = gauge;
        hmc.evolveQ(h);
        const double plus = hmc.fermionAction();
        gauge = saved;
        gauge.updateAll();
        hmc.evolveQ(-h);
        const double minus = hmc.fermionAction();
        gauge = saved;
        gauge.updateAll();
        const double num = (plus - minus) / (2.0 * h);
        e5Passed = rel(num, analytic) <= 1e-5;
        rootLogger.info("MDWF EOFA test E5 finite-difference force: dS/dt numerical ", num, ", from the force ",
                        analytic, ", relative difference ", rel(num, analytic), ", passed = ", e5Passed);
    }
    const bool passed = e0Passed && e6Passed && e1Passed && e2Passed && e3Passed && e4Passed && e5Passed;
    rootLogger.info("MDWF EOFA test summary: E0 ", e0Passed, ", E6 ", e6Passed, ", E1 ", e1Passed, ", E2 ", e2Passed, ", E3 ", e3Passed, ", E4 ", e4Passed,
                    ", E5 ", e5Passed);
    return passed;
}

int main(int argc, char **argv) {
    try {
        stdLogger.setVerbosity(INFO);

        MDWFDSDRTestParameters param;
        CommunicationBase commBase(&argc, &argv, true);
        param.readfile(commBase, "../parameter/tests/mdwfDSDRTest.param", argc, argv);
        commBase.forceHalos(param.force_halos() != 0);
        commBase.init(param.nodeDim());

        const int HaloDepth = 2;
        initIndexer(HaloDepth, param, commBase);

        std::vector<double> twists{0.02, 0.07, 0.18, 0.5};
        if (param.dsdr_twists.isSet()) {
            twists = param.dsdr_twists.get();
        }

        if (param.mode() == "unit") {
            if (!runMDWFDSDRUnitTest<HaloDepth>(commBase, param, twists)) {
                throw std::runtime_error(stdLogger.fatal("MDWF DSDR test failed"));
            }
            rootLogger.info("MDWF DSDR test passed");
        } else if (param.mode() == "eofa") {
            bool ok = true;
            if (param.Ls() == 16) {
                ok = runMDWFEofaUnitTest<HaloDepth, 16>(commBase, param);
            } else if (param.Ls() == 8) {
                ok = runMDWFEofaUnitTest<HaloDepth, 8>(commBase, param);
            } else {
                throw std::runtime_error(stdLogger.fatal("EOFA modes support Ls = 8 or 16"));
            }
            if (!ok) {
                throw std::runtime_error(stdLogger.fatal("MDWF EOFA test failed"));
            }
            rootLogger.info("MDWF EOFA test passed");
        } else {
            throw std::runtime_error(stdLogger.fatal("mode must be unit or eofa"));
        }
        return 0;
    }
    catch (const std::runtime_error &error) {
        rootLogger.error("There has been a runtime error!");
        rootLogger.error(error.what());
        return -1;
    }
}
