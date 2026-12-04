/*
 * Test of the Wilson kernel MDWFWilsonKernel.h (T1-T4).
 *
 * Definitions: RBC/UKQCD arXiv:1411.7017, Sec. II.A, Eq. (1) D_W(M) = M + 4 - (1/2) D_hop and Eq. (2) D_hop.
 *
 *   T1  gamma matrices (host): Clifford algebra {g_mu, g_nu} = 2 delta, hermiticity, g5 = g_x g_y g_z g_t.
 *   T2  free field (U = 1, periodic): plane wave psi(x, s) = e^{i p.x} u(s) with p = 2 pi k / L,
 *       D_W(M) psi = [(M + 4 - sum cos p_mu) + i sum gamma_mu sin p_mu] psi            (analytic, rel 1e-13)
 *   T3  gamma5-hermiticity on a random gauge field: <y, D_W x> = <g5 D_W g5 y, x>      (rel 1e-13)
 *   T4  the hopping term against the existing kernels on a random gauge field, all Ls stacks:
 *       double: MDWFWilsonHop vs DiracWilsonEvenOdd2<..., g5 = false> (DWilson.h) for even <- odd,
 *               odd <- even and all <- all                                          (rel 1e-14)
 *       float:  MDWFWilsonHop vs MDWFWilsonHopEvenOdd (MDWFFloatSafeWilson.h)        (rel 1e-6)
 *
 * The old kernels are used here only as references.
 * Lattice from parameter/tests/mdwfFifthDimTest.param (6^4), single rank.
 */

#include "../simulateqcd.h"
#include "../experimental/mdwf/MDWFWilsonKernel.h"
#include "../experimental/mdwf/MDWFFloatSafeWilson.h"

#include <array>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>

namespace {

constexpr size_t kHalo = 2;
constexpr size_t kLs = 8;   // Spinorfield methods are instantiated for the Ls of MDWF_DEFS only

template<class Spinor>
double norm2(Spinor &s) {
    double sum = 0.0;
    for (const COMPLEX(double) &d : s.dotProductStacked(s)) {
        sum += real<double>(d);
    }
    return sum;
}

template<class SpinorA, class SpinorB>
COMPLEX(double) dot(SpinorA &a, const SpinorB &b) {
    COMPLEX(double) sum = 0.0;
    for (const COMPLEX(double) &d : a.dotProductStacked(b)) {
        sum += d;
    }
    return sum;
}

// |a - b| / |b|, a is overwritten.
template<class Spinor>
double relDiff(Spinor &a, Spinor &b) {
    const double nb = norm2(b);
    a.template axpyThisB<64>(-1.0, b);
    return std::sqrt(norm2(a) / nb);
}

// ---------------------------------------------------------------- T1
using HostMatrix = std::array<std::array<std::complex<double>, 4>, 4>;

template<int mu>
HostMatrix gammaMatrix() {
    HostMatrix g{};
    for (int b = 0; b < 4; b++) {
        MDWFSpinColour<double> e;
        for (int s = 0; s < 4; s++) {
            e.spin[s] = Vect3<double>(COMPLEX(double)(s == b ? 1.0 : 0.0, 0.0), COMPLEX(double)(0.0, 0.0),
                                      COMPLEX(double)(0.0, 0.0));
        }
        const MDWFSpinColour<double> col = mdwfGammaMult<mu>(e);
        for (int a = 0; a < 4; a++) {
            const COMPLEX(double) z = col.spin[a].template getElement<0>();
            g[a][b] = std::complex<double>(z.cREAL, z.cIMAG);
        }
    }
    return g;
}

HostMatrix mul(const HostMatrix &x, const HostMatrix &y) {
    HostMatrix r{};
    for (int a = 0; a < 4; a++) {
        for (int b = 0; b < 4; b++) {
            for (int c = 0; c < 4; c++) {
                r[a][b] += x[a][c] * y[c][b];
            }
        }
    }
    return r;
}

double maxAbsDiff(const HostMatrix &x, const HostMatrix &y) {
    double m = 0.0;
    for (int a = 0; a < 4; a++) {
        for (int b = 0; b < 4; b++) {
            m = std::max(m, std::abs(x[a][b] - y[a][b]));
        }
    }
    return m;
}

bool runGammaAlgebra() {
    const std::array<HostMatrix, 4> g = {gammaMatrix<0>(), gammaMatrix<1>(), gammaMatrix<2>(), gammaMatrix<3>()};
    const HostMatrix g5 = gammaMatrix<4>();
    HostMatrix one{};
    for (int a = 0; a < 4; a++) {
        one[a][a] = 1.0;
    }
    double err = 0.0;
    for (int mu = 0; mu < 4; mu++) {
        for (int nu = 0; nu < 4; nu++) {
            HostMatrix anti = mul(g[mu], g[nu]);
            const HostMatrix other = mul(g[nu], g[mu]);
            HostMatrix expect{};
            for (int a = 0; a < 4; a++) {
                for (int b = 0; b < 4; b++) {
                    anti[a][b] += other[a][b];
                    expect[a][b] = (mu == nu ? 2.0 : 0.0) * one[a][b];
                }
            }
            err = std::max(err, maxAbsDiff(anti, expect));
        }
        HostMatrix dag{};
        for (int a = 0; a < 4; a++) {
            for (int b = 0; b < 4; b++) {
                dag[a][b] = std::conj(g[mu][b][a]);
            }
        }
        err = std::max(err, maxAbsDiff(dag, g[mu]));
    }
    err = std::max(err, maxAbsDiff(mul(mul(g[0], g[1]), mul(g[2], g[3])), g5));
    const bool ok = err == 0.0;
    rootLogger.info("MDWF Wilson kernel T1 gamma algebra: max deviation ", err, ", passed = ", ok);
    return ok;
}

// ---------------------------------------------------------------- T2
// u(s): fixed spin-colour vector varying with spin, colour and stack.
__host__ __device__ inline COMPLEX(double) waveAmplitude(int component, size_t stack) {
    return COMPLEX(double)(0.1 * (component + 1) - 0.03 * static_cast<double>(stack),
                           0.05 * static_cast<double>(stack + 1) - 0.02 * component);
}

struct PlaneWave {
    double _p[4];
    PlaneWave(const double p[4]) {
        for (int mu = 0; mu < 4; mu++) {
            _p[mu] = p[mu];
        }
    }
    __host__ __device__ Vect<double, 12> operator()(gSiteStack site) {
        const sitexyzt x = GIndexer<All, kHalo>::getLatData().globalPos(site.coord);
        const double phase = _p[0] * x.x + _p[1] * x.y + _p[2] * x.z + _p[3] * x.t;
        const COMPLEX(double) e(cos(phase), sin(phase));
        Vect<double, 12> v(0.0);
        for (int i = 0; i < 12; i++) {
            v.data[i] = e * waveAmplitude(i, site.stack);
        }
        return v;
    }
};

// Analytic D_W(p) applied to the plane wave.
struct PlaneWaveExpected {
    PlaneWave _wave;
    double _diag, _s[4];
    PlaneWaveExpected(const double p[4], double M) : _wave(p) {
        _diag = M + 4.0;
        for (int mu = 0; mu < 4; mu++) {
            _diag -= std::cos(p[mu]);
            _s[mu] = std::sin(p[mu]);
        }
    }
    __host__ __device__ Vect<double, 12> operator()(gSiteStack site) {
        const MDWFSpinColour<double> v = mdwfSplit(_wave(site));
        const COMPLEX(double) i(0.0, 1.0);
        MDWFSpinColour<double> r;
        for (int s = 0; s < 4; s++) {
            r.spin[s] = _diag * v.spin[s];
        }
        const MDWFSpinColour<double> gx = mdwfGammaMult<0>(v), gy = mdwfGammaMult<1>(v), gz = mdwfGammaMult<2>(v),
                                     gt = mdwfGammaMult<3>(v);
        for (int s = 0; s < 4; s++) {
            r.spin[s] = r.spin[s] + (i * _s[0]) * gx.spin[s] + (i * _s[1]) * gy.spin[s] + (i * _s[2]) * gz.spin[s]
                        + (i * _s[3]) * gt.spin[s];
        }
        return mdwfJoin(r);
    }
};

bool runFreeField(CommunicationBase &commBase) {
    using Gauge = Gaugefield<double, true, kHalo, R18>;
    using Spinor = Spinorfield<double, true, All, kHalo, 12, kLs>;
    Gauge gauge(commBase, "MDWF_wk_free_gauge");
    gauge.one();
    gauge.updateAll();
    Spinor in(commBase, "MDWF_wk_free_in"), out(commBase, "MDWF_wk_free_out"), expect(commBase, "MDWF_wk_free_exp");
    const LatticeData lat = GIndexer<All, kHalo>::getLatData();
    const double L[4] = {static_cast<double>(lat.globLX), static_cast<double>(lat.globLY),
                         static_cast<double>(lat.globLZ), static_cast<double>(lat.globLT)};
    const int ks[3][4] = {{0, 0, 0, 0}, {1, 2, 0, 3}, {3, 1, 5, 2}};
    const double M = -1.8;
    bool ok = true;
    for (const auto &k : ks) {
        double p[4];
        for (int mu = 0; mu < 4; mu++) {
            p[mu] = 2.0 * M_PI * k[mu] / L[mu];
        }
        in.template iterateOverBulk<BLOCKSIZE>(PlaneWave(p));
        in.updateAll();
        out.template iterateOverBulk<BLOCKSIZE>(MDWFWilsonFull<double, kHalo, kHalo, kLs>(gauge, in, M));
        expect.template iterateOverBulk<BLOCKSIZE>(PlaneWaveExpected(p, M));
        const double d = relDiff(out, expect);
        const bool good = d <= 1e-13;
        ok = ok && good;
        rootLogger.info("MDWF Wilson kernel T2 free field k = (", k[0], ",", k[1], ",", k[2], ",", k[3],
                        "): |D_W psi - D_W(p) psi| / |D_W(p) psi| = ", d, ", passed = ", good);
    }
    return ok;
}

// ---------------------------------------------------------------- T3
template<size_t NStacks>
struct Gamma5Field {
    VectArrayAcc<double, 12> _in;
    explicit Gamma5Field(const Spinorfield<double, true, All, kHalo, 12, NStacks> &in) : _in(in.getAccessor()) {}
    __host__ __device__ Vect<double, 12> operator()(gSiteStack site) { return mdwfGamma5(_in.getElement(site)); }
};

bool runGamma5Hermiticity(CommunicationBase &commBase, Gaugefield<double, true, kHalo, R18> &gauge,
                          uint4 *randState) {
    using Spinor = Spinorfield<double, true, All, kHalo, 12, kLs>;
    Spinor x(commBase, "MDWF_wk_h_x"), y(commBase, "MDWF_wk_h_y"), t1(commBase, "MDWF_wk_h_t1"),
        t2(commBase, "MDWF_wk_h_t2");
    x.gauss(randState);
    y.gauss(randState);
    x.updateAll();
    y.updateAll();
    const double M = -1.8;
    t1.template iterateOverBulk<BLOCKSIZE>(MDWFWilsonFull<double, kHalo, kHalo, kLs>(gauge, x, M));
    const COMPLEX(double) lhs = dot(y, t1);                       // <y, D x>
    t1.template iterateOverBulk<BLOCKSIZE>(Gamma5Field<kLs>(y));
    t1.updateAll();
    t2.template iterateOverBulk<BLOCKSIZE>(MDWFWilsonFull<double, kHalo, kHalo, kLs>(gauge, t1, M));
    t1.template iterateOverBulk<BLOCKSIZE>(Gamma5Field<kLs>(t2));  // g5 D g5 y
    const COMPLEX(double) rhs = dot(t1, x);                       // <g5 D g5 y, x>
    const double d = abs(lhs - rhs) / abs(lhs);
    const bool ok = d <= 1e-13;
    rootLogger.info("MDWF Wilson kernel T3 gamma5-hermiticity: <y, D x> = ", lhs, ", <g5 D g5 y, x> = ", rhs,
                    ", relative difference ", d, ", passed = ", ok);
    return ok;
}

// ---------------------------------------------------------------- T4
template<Layout LOut, Layout LIn>
bool runHopDouble(CommunicationBase &commBase, Gaugefield<double, true, kHalo, R18> &gauge, uint4 *randState,
                  const std::string &label) {
    Spinorfield<double, true, LIn, kHalo, 12, kLs> in(commBase, "MDWF_wk_hd_in");
    Spinorfield<double, true, LOut, kHalo, 12, kLs> mine(commBase, "MDWF_wk_hd_new"), ref(commBase, "MDWF_wk_hd_ref");
    in.gauss(randState);
    in.updateAll();
    mine.template iterateOverBulk<BLOCKSIZE>(MDWFWilsonHop<double, LOut, LIn, kHalo, kHalo, kLs>(gauge, in));
    ref.template iterateOverBulk<BLOCKSIZE>(
        DiracWilsonEvenOdd2<double, LOut, LIn, kHalo, kHalo, kLs, false>(gauge, in, 0.0, 0.0));
    const double d = relDiff(mine, ref);
    const bool ok = d <= 1e-14;
    rootLogger.info("MDWF Wilson kernel T4 hop vs DiracWilsonEvenOdd2 (double, ", label, "): relative difference ", d,
                    ", passed = ", ok);
    return ok;
}

template<Layout LOut, Layout LIn>
bool runHopFloat(CommunicationBase &commBase, Gaugefield<double, true, kHalo, R18> &gauge, uint4 *randState,
                 const std::string &label) {
    Gaugefield<float, true, kHalo, R18> gaugeF(commBase, "MDWF_wk_hf_gauge");
    gaugeF.convert_precision(gauge);
    gaugeF.updateAll();
    Spinorfield<double, true, LIn, kHalo, 12, kLs> inD(commBase, "MDWF_wk_hf_ind");
    inD.gauss(randState);
    Spinorfield<float, true, LIn, kHalo, 12, kLs> in(commBase, "MDWF_wk_hf_in");
    in.convert_precision(inD);
    in.updateAll();
    Spinorfield<float, true, LOut, kHalo, 12, kLs> mine(commBase, "MDWF_wk_hf_new"), ref(commBase, "MDWF_wk_hf_ref");
    mine.template iterateOverBulk<BLOCKSIZE>(MDWFWilsonHop<float, LOut, LIn, kHalo, kHalo, kLs>(gaugeF, in));
    ref.template iterateOverBulk<BLOCKSIZE>(MDWFWilsonHopEvenOdd<float, LOut, LIn, kHalo, kHalo, kLs>(gaugeF, in));
    Spinorfield<double, true, LOut, kHalo, 12, kLs> mineD(commBase, "MDWF_wk_hf_newd"), refD(commBase, "MDWF_wk_hf_refd");
    mineD.convert_precision(mine);
    refD.convert_precision(ref);
    const double d = relDiff(mineD, refD);
    const bool ok = d <= 1e-6;
    rootLogger.info("MDWF Wilson kernel T4 hop vs MDWFWilsonHopEvenOdd (float, ", label, "): relative difference ", d,
                    ", passed = ", ok);
    return ok;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        stdLogger.setVerbosity(INFO);

        LatticeParameters param;
        CommunicationBase commBase(&argc, &argv, true);
        param.readfile(commBase, "../parameter/tests/mdwfFifthDimTest.param", argc, argv);
        commBase.init(param.nodeDim());
        initIndexer(kHalo, param, commBase);

        grnd_state<false> h_rand;
        grnd_state<true> d_rand;
        h_rand.make_rng_state(14117017);
        d_rand = h_rand;

        Gaugefield<double, true, kHalo, R18> gauge(commBase, "MDWF_wk_gauge");
        gauge.random(d_rand.state);
        gauge.updateAll();

        bool ok = runGammaAlgebra();
        ok = runFreeField(commBase) && ok;
        ok = runGamma5Hermiticity(commBase, gauge, d_rand.state) && ok;
        ok = runHopDouble<Even, Odd>(commBase, gauge, d_rand.state, "even <- odd") && ok;
        ok = runHopDouble<Odd, Even>(commBase, gauge, d_rand.state, "odd <- even") && ok;
        ok = runHopDouble<All, All>(commBase, gauge, d_rand.state, "all <- all") && ok;
        ok = runHopFloat<Even, Odd>(commBase, gauge, d_rand.state, "even <- odd") && ok;
        ok = runHopFloat<Odd, Even>(commBase, gauge, d_rand.state, "odd <- even") && ok;
        if (!ok) {
            throw std::runtime_error(stdLogger.fatal("MDWF Wilson kernel test failed"));
        }
        rootLogger.info("MDWF Wilson kernel test passed");
        return 0;
    }
    catch (const std::runtime_error &error) {
        rootLogger.error("There has been a runtime error!");
        rootLogger.error(error.what());
        return -1;
    }
}
