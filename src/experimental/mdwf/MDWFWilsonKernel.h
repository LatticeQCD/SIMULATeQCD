/*
 * Wilson kernel of the Mobius domain-wall operator (no clover term).
 *
 * Definitions, from RBC/UKQCD, T. Blum et al., "Domain wall QCD with physical quark masses",
 * arXiv:1411.7017, Phys. Rev. D 93, 074505 (2016), Sec. II.A (Norman Christ / RBC-UKQCD convention):
 *
 *   Eq. (1)  D_W(M) = M + 4 - (1/2) D_hop,
 *   Eq. (2)  D_hop  = (1 - gamma_mu) U_mu(x) delta_{x+mu,y} + (1 + gamma_mu) U_mu^+(y) delta_{x-mu,y},
 *
 * with M = -M5 for the domain-wall kernel D_W(-M5). Sum over mu = x, y, z, t implied.
 *
 * Conventions not fixed by the paper (numerical checks: scripts/mdwf/spec_checks):
 *   - gamma matrices: chiral basis, gamma5 = gamma_x gamma_y gamma_z gamma_t = diag(1, 1, -1, -1)
 *     (explicit matrices below, at mdwfGammaMult);
 *   - P_pm = (1 pm gamma5) / 2;
 *   - antiperiodic time boundary: the gauge field passed in already carries -U_t on the last global time slice
 *     (MDWFFermionBoundary.h); the kernel itself has no boundary phase;
 *   - Vect<floatT, 12> component = 3 * spin + colour (spin-major).
 *
 * Contents:
 *   MDWFSpinColour<floatT>             four colour vectors (one per spin), mdwfSplit / mdwfJoin to Vect<floatT, 12>
 *   mdwfGammaMult<mu>(v)               gamma_mu v, mu = 0..3 (x, y, z, t), 4 = gamma5
 *   MDWFWilsonHop<..., LOut, LIn, ...> out(x) = -(1/2) (D_hop psi)(x) on every stack (fifth-dimension slice);
 *                                      LOut != LIn gives the even/odd blocks
 *   MDWFWilsonFull<...>                out(x) = (4 + M) psi(x) - (1/2) (D_hop psi)(x), Eq. (1), layout All
 *
 * One template for float and double (all literals are cast to floatT).
 */

#pragma once

#include "../../gauge/gaugefield.h"
#include "../../spinor/spinorfield.h"

template<class floatT>
struct MDWFSpinColour {
    Vect3<floatT> spin[4];
};

template<class floatT>
__host__ __device__ inline MDWFSpinColour<floatT> mdwfSplit(const Vect<floatT, 12> &v) {
    MDWFSpinColour<floatT> r;
    r.spin[0] = Vect3<floatT>(v.template getElement<0>(), v.template getElement<1>(), v.template getElement<2>());
    r.spin[1] = Vect3<floatT>(v.template getElement<3>(), v.template getElement<4>(), v.template getElement<5>());
    r.spin[2] = Vect3<floatT>(v.template getElement<6>(), v.template getElement<7>(), v.template getElement<8>());
    r.spin[3] = Vect3<floatT>(v.template getElement<9>(), v.template getElement<10>(), v.template getElement<11>());
    return r;
}

template<class floatT>
__host__ __device__ inline Vect<floatT, 12> mdwfJoin(const MDWFSpinColour<floatT> &r) {
    return Vect<floatT, 12>(r.spin[0].template getElement<0>(), r.spin[0].template getElement<1>(),
                            r.spin[0].template getElement<2>(), r.spin[1].template getElement<0>(),
                            r.spin[1].template getElement<1>(), r.spin[1].template getElement<2>(),
                            r.spin[2].template getElement<0>(), r.spin[2].template getElement<1>(),
                            r.spin[2].template getElement<2>(), r.spin[3].template getElement<0>(),
                            r.spin[3].template getElement<1>(), r.spin[3].template getElement<2>());
}

template<class floatT>
__host__ __device__ inline MDWFSpinColour<floatT> operator+(const MDWFSpinColour<floatT> &a,
                                                           const MDWFSpinColour<floatT> &b) {
    MDWFSpinColour<floatT> r;
    for (int s = 0; s < 4; s++) {
        r.spin[s] = a.spin[s] + b.spin[s];
    }
    return r;
}

template<class floatT>
__host__ __device__ inline MDWFSpinColour<floatT> operator-(const MDWFSpinColour<floatT> &a,
                                                           const MDWFSpinColour<floatT> &b) {
    MDWFSpinColour<floatT> r;
    for (int s = 0; s < 4; s++) {
        r.spin[s] = a.spin[s] - b.spin[s];
    }
    return r;
}

/*
 * gamma_mu v in the chiral basis (row a of the matrix applied to the spin components v_0..v_3):
 *
 *   gamma_x = [[0,0,0,i],[0,0,i,0],[0,-i,0,0],[-i,0,0,0]]    gamma_y = [[0,0,0,-1],[0,0,1,0],[0,1,0,0],[-1,0,0,0]]
 *   gamma_z = [[0,0,i,0],[0,0,0,-i],[-i,0,0,0],[0,i,0,0]]    gamma_t = [[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]]
 *   gamma5  = diag(1, 1, -1, -1) = gamma_x gamma_y gamma_z gamma_t
 *
 * Checked (Clifford algebra, hermiticity, gamma5 product) by scripts/mdwf/spec_checks/check_gamma_basis.py and,
 * on the device, by mdwfWilsonKernelTest.
 */
template<int mu, class floatT>
__host__ __device__ inline MDWFSpinColour<floatT> mdwfGammaMult(const MDWFSpinColour<floatT> &v) {
    static_assert(mu >= 0 && mu <= 4, "mdwfGammaMult: mu = 0..3 (x, y, z, t) or 4 (gamma5)");
    const COMPLEX(floatT) i(static_cast<floatT>(0.0), static_cast<floatT>(1.0));
    const COMPLEX(floatT) mi(static_cast<floatT>(0.0), static_cast<floatT>(-1.0));
    const floatT m1 = static_cast<floatT>(-1.0);
    MDWFSpinColour<floatT> r;
    if constexpr (mu == 0) {
        r.spin[0] = i * v.spin[3];
        r.spin[1] = i * v.spin[2];
        r.spin[2] = mi * v.spin[1];
        r.spin[3] = mi * v.spin[0];
    } else if constexpr (mu == 1) {
        r.spin[0] = m1 * v.spin[3];
        r.spin[1] = v.spin[2];
        r.spin[2] = v.spin[1];
        r.spin[3] = m1 * v.spin[0];
    } else if constexpr (mu == 2) {
        r.spin[0] = i * v.spin[2];
        r.spin[1] = mi * v.spin[3];
        r.spin[2] = mi * v.spin[0];
        r.spin[3] = i * v.spin[1];
    } else if constexpr (mu == 3) {
        r.spin[0] = v.spin[2];
        r.spin[1] = v.spin[3];
        r.spin[2] = v.spin[0];
        r.spin[3] = v.spin[1];
    } else {
        r.spin[0] = v.spin[0];
        r.spin[1] = v.spin[1];
        r.spin[2] = m1 * v.spin[2];
        r.spin[3] = m1 * v.spin[3];
    }
    return r;
}

template<class floatT>
__host__ __device__ inline Vect<floatT, 12> mdwfGamma5(const Vect<floatT, 12> &v) {
    return mdwfJoin(mdwfGammaMult<4>(mdwfSplit(v)));
}

/*
 * -(1/2) D_hop psi at site x (Eq. 2): with f = U_mu(x) psi(x + mu) and b = U_mu^+(x - mu) psi(x - mu),
 *   (1 - gamma_mu) f + (1 + gamma_mu) b = (f + b) - gamma_mu (f - b),
 * so  -(1/2) D_hop psi = (1/2) sum_mu [ -(f + b) + gamma_mu (f - b) ].
 * LOut: layout of the output (and of x); LIn: layout of psi (the opposite parity for the even/odd blocks, or All).
 * The link of the backward hop is U_mu(x - mu) at the site x - mu (= y in Eq. 2).
 */
template<class floatT, Layout LOut, Layout LIn, size_t HaloDepthGauge, size_t HaloDepthSpin, size_t NStacks>
struct MDWFWilsonHop {
    SU3Accessor<floatT> _gauge;
    VectArrayAcc<floatT, 12> _psi;

    typedef GIndexer<LOut, HaloDepthSpin> GInd;

    MDWFWilsonHop(Gaugefield<floatT, true, HaloDepthGauge, R18> &gauge,
                  const Spinorfield<floatT, true, LIn, HaloDepthSpin, 12, NStacks> &psi)
        : _gauge(gauge.getAccessor()), _psi(psi.getAccessor()) {}

    template<int mu>
    __host__ __device__ inline MDWFSpinColour<floatT> direction(const gSiteStack &site) const {
        const gSiteStack up = GInd::site_up(site, mu);
        const gSiteStack dn = GInd::site_dn(site, mu);
        const SU3<floatT> uFwd = _gauge.getLink(GInd::template convertSite<All, HaloDepthGauge>(GInd::getSiteMu(site, mu)));
        const SU3<floatT> uBwd = _gauge.getLinkDagger(GInd::template convertSite<All, HaloDepthGauge>(GInd::getSiteMu(dn, mu)));
        const MDWFSpinColour<floatT> psiUp = mdwfSplit(_psi.getElement(up));
        const MDWFSpinColour<floatT> psiDn = mdwfSplit(_psi.getElement(dn));
        MDWFSpinColour<floatT> f, b;
        for (int s = 0; s < 4; s++) {
            f.spin[s] = uFwd * psiUp.spin[s];
            b.spin[s] = uBwd * psiDn.spin[s];
        }
        return mdwfGammaMult<mu>(f - b) - (f + b);
    }

    __host__ __device__ Vect<floatT, 12> operator()(gSiteStack site) const {
        const MDWFSpinColour<floatT> sum =
            direction<0>(site) + direction<1>(site) + direction<2>(site) + direction<3>(site);
        return static_cast<floatT>(0.5) * mdwfJoin(sum);
    }
};

// D_W(M) psi = (4 + M) psi - (1/2) D_hop psi (Eq. 1), whole lattice (layout All), on every stack.
template<class floatT, size_t HaloDepthGauge, size_t HaloDepthSpin, size_t NStacks>
struct MDWFWilsonFull {
    MDWFWilsonHop<floatT, All, All, HaloDepthGauge, HaloDepthSpin, NStacks> _hop;
    VectArrayAcc<floatT, 12> _psi;
    floatT _diagonal;

    MDWFWilsonFull(Gaugefield<floatT, true, HaloDepthGauge, R18> &gauge,
                   const Spinorfield<floatT, true, All, HaloDepthSpin, 12, NStacks> &psi, floatT M)
        : _hop(gauge, psi), _psi(psi.getAccessor()), _diagonal(static_cast<floatT>(4.0) + M) {}

    __host__ __device__ Vect<floatT, 12> operator()(gSiteStack site) const {
        return _diagonal * _psi.getElement(site) + _hop(site);
    }
};
