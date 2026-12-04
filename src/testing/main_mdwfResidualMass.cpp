/*
 * Residual-mass measurement for Mobius (clover) domain-wall fermions
 * (MDWFResidualMass.h: [A] arXiv:1411.7017, [B] arXiv:hep-lat/0007038).
 *
 * For one gauge configuration and one point source: 12 even/odd
 * preconditioned solves, each contracted along all four directions. The
 * analysis direction (`direction` = x | y | z | t | spatial; spatial = sum
 * over x, y, z, which needs equal spatial extents) gives C_PP(d), C_J5q(d)
 * and m_res(d) = C_J5q / C_PP as functions of the distance d from the source
 * along that direction, folded (d and L - d averaged), written to
 * <measurements_dir>/<output_name>, plus the plateau value over d in
 * [plateau_min, plateau_max] as ratio of summed folded correlators and as
 * mean of the folded ratios. On finite-temperature lattices use the spatial
 * (screening) correlators; the temporal ones on N_t = 8 reach only d = 4.
 *
 * Each solve's contribution (all four directions) is written to
 * <output_name>.cNN (NN = source component 00..11) as soon as it is done. A
 * rerun with the same physics parameters reads the finished components
 * instead of solving again, so an interrupted job loses at most the solve in
 * progress, and jobs with disjoint `components` ranges can run in parallel
 * on one configuration. The final output is written by whichever run finds
 * all 12 present; a run with nothing left to solve only assembles, so another
 * `direction` or plateau costs no solves.
 *
 * Kernel smearing (MDWFKernelSmearing.h): smearing = none | fat7_u3 | fat7_su3,
 * smear_steps = n: the kernel uses HISQ level-1 fat7 links projected to U(3)
 * (and to SU(3) for fat7_su3), applied n times to the thin links, before the
 * fermion boundary phases. The gauge field itself is not changed. Valence only.
 *
 * Solver: mixed_precision = 1 uses single-precision CG iterations with
 * double-precision reliable updates (MDWFMixedPrecisionSolver.h; update when
 * the residual has dropped by reliable_delta). Both solvers stop on the same
 * criterion: the double-precision residual of the even/odd normal equation
 * Mhat^+ Mhat x_e = Mhat^+ bhat_e, |r| <= precision * max(|Mhat^+ bhat_e|, 1)
 * (recursive in the double solver, recomputed at reliable updates in the mixed
 * one). That residue is not the residual of the full system; each solve also
 * records the true residual |b - M x| / |b| of the unpreconditioned 5D system.
 *
 * Component files: key line (physics parameters; neither solver nor precision,
 * so files of earlier runs stay readable), "a iterations residue seconds",
 * the correlators, and a trailing line
 *   meta true_residual R refresh_seconds S import_seconds S warmup 0|1 precision P solver double|mixed
 * (files of an older format have no meta line). On resume a component
 * whose meta line names another precision or solver is fatal, so results of
 * different tolerances or solvers are never mixed silently; one without a meta
 * line is accepted with a note in the log.
 *
 * Regression against a stored reference: with reference_file set, the raw
 * per-slice correlators (all four directions) are compared with a reference
 * file (lines "mu n C_PP C_J5q"), and the run fails if any slice of C_PP,
 * C_J5q or m_res differs by more than reference_tolerance (relative). The
 * self-reference tests parameter/tests/mdwfResidualMassSelfReference*.param
 * (random 6^3 x 8 field with a fixed seed, thin and fat7_u3 kernel links;
 * references test_conf/mdwf_mres_selfref_6x6x6x8*.txt, made with this program)
 * run in scripts/runTestsMDWF.bash. Remove the component files of an earlier
 * run first, or the stored components are reused instead of solved.
 *
 * Usage (from the build's testing directory):
 *   ./mdwfResidualMass <param file> [key=value ...]
 * Parameters: parameter/tests/mdwfResidualMass.param. Gaugefile = NERSC
 * configuration; without it the field is random (start = random) or unit
 * (start = unit), for tests. ls = 8 or 16. Single rank.
 */

#include "../simulateqcd.h"
#include "../experimental/mdwf/MDWFKernelSmearing.h"
#include "../experimental/mdwf/MDWFMixedPrecisionSolver.h"
#include "../experimental/mdwf/MDWFResidualMass.h"
#include "../gauge/gaugeAction.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

class MDWFResidualMassParameters : public LatticeParameters {
public:
    Parameter<double> M5;
    Parameter<double> mf;
    Parameter<double> b5;
    Parameter<double> csw;
    Parameter<int> ls;
    Parameter<int> antiperiodic_t;
    Parameter<int, 4> source;
    Parameter<int, 2> components;
    Parameter<std::string> direction;
    Parameter<int> plateau_min;
    Parameter<int> plateau_max;
    Parameter<int> max_iter;
    Parameter<double> precision;
    Parameter<int> seed;
    Parameter<std::string> start;
    Parameter<std::string> output_name;
    Parameter<std::string> reference_file;
    Parameter<std::string> smearing;
    Parameter<int> smear_steps;
    Parameter<int> mixed_precision;
    Parameter<double> reliable_delta;
    Parameter<double> reference_tolerance;

    MDWFResidualMassParameters() {
        addDefault(M5, "M5", 1.8);
        addDefault(mf, "mf", 0.1);
        addDefault(b5, "b5", 1.5);
        addDefault(csw, "c_sw", 0.0);
        addDefault(ls, "ls", 8);
        addDefault(antiperiodic_t, "antiperiodic_t", 1);
        static const int defaultSource[4] = {0, 0, 0, 0};
        addDefault(source, "source", defaultSource);
        static const int defaultComponents[2] = {0, 11};
        addDefault(components, "components", defaultComponents);
        addDefault(direction, "direction", std::string("spatial"));
        addDefault(plateau_min, "plateau_min", 2);
        addDefault(plateau_max, "plateau_max", 4);
        addDefault(max_iter, "max_iter", 40000);
        addDefault(precision, "precision", 1e-10);
        addDefault(seed, "seed", 20261007);
        addDefault(start, "start", std::string("random"));
        addDefault(output_name, "output_name", std::string("mdwfResidualMass.dat"));
        addDefault(reference_file, "reference_file", std::string(""));
        addDefault(smearing, "smearing", std::string("none"));
        addDefault(smear_steps, "smear_steps", 1);
        addDefault(mixed_precision, "mixed_precision", 0);
        addDefault(reliable_delta, "reliable_delta", 0.1);
        addDefault(reference_tolerance, "reference_tolerance", 1e-4);
    }
};

std::string mdwfResidualMassComponentPath(const std::string &base, int a) {
    std::ostringstream path;
    path << base << ".c" << std::setw(2) << std::setfill('0') << a;
    return path.str();
}

// Reads a finished component; false if the file does not exist. A file written with other parameters, or (meta
// line) with another solver precision or solver, is fatal.
bool mdwfReadResidualMassComponent(const std::string &path, const std::string &key, int a,
                                   const std::array<size_t, 4> &extents, MDWFResidualMassComponent &c,
                                   double precision, const std::string &solverName) {
    std::ifstream in(path);
    if (!in) {
        return false;
    }
    std::string line;
    std::getline(in, line);
    if (line != key) {
        throw std::runtime_error(stdLogger.fatal("MDWF m_res: ", path, " was written with different parameters:\n  ",
                                                 line, "\nexpected\n  ", key));
    }
    int fileA = -1;
    in >> fileA >> c.iterations >> c.residue >> c.seconds;
    for (int mu = 0; mu < 4; mu++) {
        int fileMu = -1;
        size_t fileL = 0;
        in >> fileMu >> fileL;
        if (fileMu != mu || fileL != extents[mu]) {
            in.setstate(std::ios::failbit);
            break;
        }
        c.pp[mu].assign(extents[mu], 0.0);
        c.j5q[mu].assign(extents[mu], 0.0);
        for (size_t n = 0; n < extents[mu]; n++) {
            size_t fileN = 0;
            in >> fileN >> c.pp[mu].at(n) >> c.j5q[mu].at(n);
            if (fileN != n) {
                in.setstate(std::ios::failbit);
            }
        }
    }
    if (!in || fileA != a) {
        throw std::runtime_error(stdLogger.fatal("MDWF m_res: ", path, " is incomplete or corrupt"));
    }
    c.trueResidual = c.refreshSeconds = c.importSeconds = -1.0;
    c.warmup = false;
    std::string word;
    if (!(in >> word) || word != "meta") {
        rootLogger.info("MDWF m_res: ", path, " has no meta line (older format): solver precision and "
                        "true residual unknown");
        return true;
    }
    double filePrecision = -1.0;
    std::string fileSolver;
    std::string name;
    while (in >> name) {
        if (name == "true_residual") {
            in >> c.trueResidual;
        } else if (name == "refresh_seconds") {
            in >> c.refreshSeconds;
        } else if (name == "import_seconds") {
            in >> c.importSeconds;
        } else if (name == "warmup") {
            int w = 0;
            in >> w;
            c.warmup = w != 0;
        } else if (name == "precision") {
            in >> filePrecision;
        } else if (name == "solver") {
            in >> fileSolver;
        } else {
            std::string ignored;
            in >> ignored;
        }
    }
    if (std::abs(filePrecision - precision) > 1e-12 * precision || fileSolver != solverName) {
        throw std::runtime_error(stdLogger.fatal("MDWF m_res: ", path, " was solved with precision ", filePrecision,
                                                 " and the ", fileSolver, " solver, this run uses ", precision,
                                                 " and ", solverName, "; use another output directory"));
    }
    return true;
}

// Written to a temporary file and renamed, so a killed job never leaves a partial component behind.
// Format: key line; "a iterations residue seconds"; per direction mu: "mu L", then L lines "n C_PP C_J5q"; then
// "meta true_residual R refresh_seconds S import_seconds S warmup 0|1 precision P solver NAME".
void mdwfWriteResidualMassComponent(const std::string &path, const std::string &key, int a,
                                    const MDWFResidualMassComponent &c, double precision,
                                    const std::string &solverName) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::out | std::ios::trunc);
        out << key << "\n" << std::setprecision(17);
        out << a << " " << c.iterations << " " << c.residue << " " << c.seconds << "\n";
        for (int mu = 0; mu < 4; mu++) {
            out << mu << " " << c.pp[mu].size() << "\n";
            for (size_t n = 0; n < c.pp[mu].size(); n++) {
                out << n << " " << c.pp[mu][n] << " " << c.j5q[mu][n] << "\n";
            }
        }
        out << "meta true_residual " << c.trueResidual << " refresh_seconds " << c.refreshSeconds
            << " import_seconds " << c.importSeconds << " warmup " << (c.warmup ? 1 : 0) << " precision "
            << precision << " solver " << solverName << "\n";
        out.flush();
        if (!out) {
            throw std::runtime_error(stdLogger.fatal("MDWF m_res cannot write ", tmp));
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        throw std::runtime_error(stdLogger.fatal("MDWF m_res cannot rename ", tmp, " to ", path));
    }
}

// Compares the raw per-slice correlators with a reference file (lines "mu n C_PP C_J5q", '#' comments).
// True if every slice of every direction is present and C_PP, C_J5q and m_res agree to the relative tolerance.
bool mdwfCompareResidualMassReference(const std::string &path, const MDWFResidualMassCorrelators &c,
                                      double tolerance) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error(stdLogger.fatal("MDWF m_res cannot open reference file ", path));
    }
    std::array<double, 4> maxPP{}, maxJ5q{}, maxRatio{}, sumPPRef{}, sumJ5qRef{};
    std::array<size_t, 4> count{};
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream row(line);
        int mu = -1;
        size_t n = 0;
        double pp = 0.0, j5q = 0.0;
        if (!(row >> mu >> n >> pp >> j5q) || mu < 0 || mu > 3 || n >= c.pp[mu].size()) {
            throw std::runtime_error(stdLogger.fatal("MDWF m_res reference ", path, ": bad line '", line, "'"));
        }
        maxPP[mu] = std::max(maxPP[mu], std::abs(c.pp[mu][n] - pp) / std::abs(pp));
        maxJ5q[mu] = std::max(maxJ5q[mu], std::abs(c.j5q[mu][n] - j5q) / std::abs(j5q));
        maxRatio[mu] = std::max(maxRatio[mu], std::abs((c.j5q[mu][n] / c.pp[mu][n]) / (j5q / pp) - 1.0));
        sumPPRef[mu] += pp;
        sumJ5qRef[mu] += j5q;
        count[mu]++;
    }
    bool passed = true;
    for (int mu = 0; mu < 4; mu++) {
        double sumPP = 0.0, sumJ5q = 0.0;
        for (size_t n = 0; n < c.pp[mu].size(); n++) {
            sumPP += c.pp[mu][n];
            sumJ5q += c.j5q[mu][n];
        }
        const bool complete = count[mu] == c.pp[mu].size();
        const bool directionPassed = complete && maxPP[mu] <= tolerance && maxJ5q[mu] <= tolerance
                                     && maxRatio[mu] <= tolerance;
        rootLogger.info("MDWF m_res reference ", "xyzt"[mu], ": ", count[mu], " of ", c.pp[mu].size(),
                        " slices, max relative difference C_PP ", maxPP[mu], ", C_J5q ", maxJ5q[mu], ", m_res ",
                        maxRatio[mu], "; volume sums C_PP ", sumPP / sumPPRef[mu] - 1.0, ", C_J5q ",
                        sumJ5q / sumJ5qRef[mu] - 1.0, " (relative); passed = ", directionPassed);
        passed = passed && directionPassed;
    }
    return passed;
}

template<size_t Ls, bool Mixed>
void runMDWFResidualMass(CommunicationBase &commBase, MDWFResidualMassParameters &param) {
    const size_t HaloDepth = 2;
    using Solver = std::conditional_t<Mixed, MDWFMobiusEvenOddMixedSolver<HaloDepth, HaloDepth, Ls>,
                                      MDWFMobiusEvenOddSolver<double, HaloDepth, HaloDepth, Ls>>;
    typedef GIndexer<All, HaloDepth> GInd;
    using Gauge = Gaugefield<double, true, HaloDepth, R18>;

    const LatticeData lat = GInd::getLatData();
    const std::array<size_t, 4> extents = mdwfLatticeExtents(lat);
    const std::string directionNames = "xyzt";

    // Directions summed for the analysis.
    std::vector<int> directions;
    if (param.direction() == "spatial") {
        if (lat.lx != lat.ly || lat.lx != lat.lz) {
            throw std::runtime_error(stdLogger.fatal("MDWF m_res: direction = spatial needs equal spatial extents"));
        }
        directions = {0, 1, 2};
    } else if (param.direction().size() == 1 && directionNames.find(param.direction()) != std::string::npos) {
        directions = {static_cast<int>(directionNames.find(param.direction()))};
    } else {
        throw std::runtime_error(stdLogger.fatal("MDWF m_res: direction must be x, y, z, t or spatial, got ",
                                                 param.direction()));
    }
    const int length = static_cast<int>(extents[directions.front()]);
    if (param.plateau_min() < 0 || param.plateau_max() > length / 2 || param.plateau_min() > param.plateau_max()) {
        throw std::runtime_error(stdLogger.fatal("MDWF m_res: plateau must lie in [0, ", length / 2, "] along ",
                                                 param.direction()));
    }

    Gauge gauge(commBase, "MDWF_mres_gauge");
    Gauge fermionGauge(commBase, "MDWF_mres_fgauge");
    if (param.GaugefileName.isSet()) {
        rootLogger.info("MDWF m_res: reading NERSC configuration ", param.GaugefileName());
        gauge.readconf_nersc(param.GaugefileName());
    } else if (param.start() == "unit") {
        rootLogger.info("MDWF m_res: unit gauge field (test)");
        gauge.one();
    } else {
        rootLogger.info("MDWF m_res: random gauge field (test), seed ", param.seed());
        grnd_state<false> h_rand;
        grnd_state<true> d_rand;
        h_rand.make_rng_state(param.seed());
        d_rand = h_rand;
        gauge.random(d_rand.state);
    }
    gauge.updateAll();
    GaugeAction<double, true, HaloDepth, R18> action(gauge);
    const double plaquette = static_cast<double>(action.plaquette());

    // Kernel links: thin or smeared, then the fermion boundary phases.
    const MDWFKernelSmearingType smearingType = mdwfKernelSmearingFromString(param.smearing());
    const bool smeared = smearingType != MDWFKernelSmearingType::None;
    Gauge kernelGauge(commBase, "MDWF_mres_kgauge");
    mdwfSmearKernelLinks<HaloDepth>(kernelGauge, gauge, smearingType, param.smear_steps(), "MDWF_mres_ksmear");
    if (smeared) {
        const MDWFKernelLinkReport report = mdwfKernelLinkReport<HaloDepth>(kernelGauge, "MDWF_mres_krep");
        rootLogger.info("MDWF m_res: kernel smearing ", param.smearing(), " x ", param.smear_steps(),
                        ": plaquette thin ", plaquette, ", smeared ", report.plaquette,
                        "; smeared links max |W^+ W - 1| = ", report.maxUnitarityViolation, ", max |det W - 1| = ",
                        report.maxDetDeviation);
    }
    mdwfFermionGaugeField<HaloDepth>(fermionGauge, kernelGauge, param.antiperiodic_t() != 0);

    const std::array<int, 4> src = {param.source[0], param.source[1], param.source[2], param.source[3]};
    rootLogger.info("MDWF m_res: ", lat.globLX, "x", lat.globLY, "x", lat.globLZ, "x", lat.globLT, ", Ls = ", Ls,
                    ", M5 = ", param.M5(), ", b5 = ", param.b5(), ", c5 = ", param.b5() - 1.0, ", mf = ", param.mf(),
                    ", c_sw = ", param.csw(), ", ", param.antiperiodic_t() ? "antiperiodic" : "periodic",
                    " fermion BCs in time, source (", src[0], ",", src[1], ",", src[2], ",", src[3],
                    "), plaquette = ", plaquette, ", kernel links ",
                    smeared ? param.smearing() + " x " + std::to_string(param.smear_steps()) : std::string("thin"),
                    ", solver precision = ", param.precision(),
                    ", analysis direction ", param.direction());

    const int first = param.components[0], last = param.components[1];
    if (first < 0 || last > 11 || first > last) {
        throw std::runtime_error(stdLogger.fatal("MDWF m_res: components must satisfy 0 <= first <= last <= 11, got ",
                                                 first, " ", last));
    }
    const std::string outputPath = param.measurements_dir() + "/" + param.output_name();
    std::ostringstream keyStream;
    keyStream << std::setprecision(17) << "# mdwfResidualMass component v2: lattice " << lat.globLX << "x"
              << lat.globLY << "x" << lat.globLZ << "x" << lat.globLT << " Ls " << Ls << " M5 " << param.M5()
              << " mf " << param.mf() << " b5 " << param.b5() << " c_sw " << param.csw() << " bc_t "
              << (param.antiperiodic_t() ? "antiperiodic" : "periodic") << " source " << src[0] << " " << src[1]
              << " " << src[2] << " " << src[3] << " gauge ";
    if (param.GaugefileName.isSet()) {
        keyStream << param.GaugefileName();
    } else {
        keyStream << param.start() << " seed " << param.seed();
    }
    if (smeared) {   // thin-link keys stay as before, so earlier component files remain valid
        keyStream << " smearing " << param.smearing() << " x" << param.smear_steps();
    }
    const std::string key = keyStream.str();
    const std::string solverName = Mixed ? "mixed" : "double";
    const double precision = param.precision();

    std::vector<MDWFResidualMassComponent> components(12);
    std::vector<bool> present(12, false);
    for (int a = 0; a < 12; a++) {
        present[a] = mdwfReadResidualMassComponent(mdwfResidualMassComponentPath(outputPath, a), key, a, extents,
                                                   components[a], precision, solverName);
    }
    MDWFResidualMassMeasurement<HaloDepth, Ls, Solver> measurement(fermionGauge, param.M5(), param.mf(), param.b5(),
                                                                   param.csw(), "MDWF_mres_meas");
    if constexpr (Mixed) {
        measurement.solver().setDelta(param.reliable_delta());
        rootLogger.info("MDWF m_res: mixed-precision solver, reliable_delta = ", param.reliable_delta());
    }
    for (int a = first; a <= last; a++) {
        const std::string path = mdwfResidualMassComponentPath(outputPath, a);
        if (present[a]) {
            rootLogger.info("MDWF m_res: source component ", a, " already done (", path, "), skipped");
            continue;
        }
        // Another job on a disjoint range may have finished it meanwhile.
        if (mdwfReadResidualMassComponent(path, key, a, extents, components[a], precision, solverName)) {
            present[a] = true;
            continue;
        }
        components[a] = measurement.measureComponent(a, src[0], src[1], src[2], src[3], param.max_iter(),
                                                     param.precision());
        if (commBase.IamRoot()) {
            mdwfWriteResidualMassComponent(path, key, a, components[a], precision, solverName);
        }
        present[a] = true;
    }
    std::ostringstream missing;
    int nMissing = 0;
    for (int a = 0; a < 12; a++) {
        if (!present[a]) {
            present[a] = mdwfReadResidualMassComponent(mdwfResidualMassComponentPath(outputPath, a), key, a, extents,
                                                       components[a], precision, solverName);
        }
        if (!present[a]) {
            missing << " " << a;
            nMissing++;
        }
    }
    if (nMissing > 0) {
        rootLogger.info("MDWF m_res: ", 12 - nMissing, " of 12 source components done, missing:", missing.str(),
                        "; rerun (or run the missing components) to assemble ", outputPath);
        return;
    }

    MDWFResidualMassCorrelators c{{}, {}, 0, 0.0};
    mdwfResizeDirectionalCorrelators(c.pp, lat);
    mdwfResizeDirectionalCorrelators(c.j5q, lat);
    double seconds = 0.0, maxTrueResidual = -1.0;
    int nTrueResidual = 0;
    for (const MDWFResidualMassComponent &component : components) {
        c.iterations += component.iterations;
        c.maxResidue = std::max(c.maxResidue, component.residue);
        seconds += component.seconds;
        if (component.trueResidual >= 0.0) {
            maxTrueResidual = std::max(maxTrueResidual, component.trueResidual);
            nTrueResidual++;
        }
        for (int mu = 0; mu < 4; mu++) {
            for (size_t n = 0; n < extents[mu]; n++) {
                c.pp[mu].at(n) += component.pp[mu].at(n);
                c.j5q[mu].at(n) += component.j5q[mu].at(n);
            }
        }
    }

    // Distance from the source along the analysis direction(s), folded, summed over the directions.
    std::vector<double> pp(length / 2 + 1, 0.0), j5q(length / 2 + 1, 0.0);
    for (const int mu : directions) {
        auto at = [&](const std::vector<double> &v, int d) {
            return v.at(static_cast<size_t>(((src[mu] + d) % length + length) % length));
        };
        for (int d = 0; d <= length / 2; d++) {
            pp.at(d) += 0.5 * (at(c.pp[mu], d) + at(c.pp[mu], length - d));
            j5q.at(d) += 0.5 * (at(c.j5q[mu], d) + at(c.j5q[mu], length - d));
        }
    }

    std::ofstream out;
    if (commBase.IamRoot()) {
        out.open(outputPath, std::ios::out | std::ios::trunc);
        if (!out) {
            throw std::runtime_error(stdLogger.fatal("MDWF m_res cannot open ", outputPath));
        }
        out << "# direction " << param.direction() << " (";
        for (const int mu : directions) {
            out << directionNames[mu];
        }
        out << "), length " << length << ", plaquette " << std::setprecision(12) << plaquette << ", kernel links "
            << (smeared ? param.smearing() + " x " + std::to_string(param.smear_steps()) : std::string("thin"))
            << std::endl;
        out << "# d  C_PP(d)  C_J5q(d)  m_res(d) = C_J5q / C_PP   (folded, distance from source)" << std::endl;
    }
    double sumPP = 0.0, sumJ5q = 0.0, sumRatio = 0.0;
    int nPlateau = 0;
    for (int d = 0; d <= length / 2; d++) {
        const double ratio = j5q.at(d) / pp.at(d);
        rootLogger.info("MDWF m_res: ", param.direction(), " d = ", d, ", C_PP = ", pp.at(d), ", C_J5q = ", j5q.at(d),
                        ", m_res(d) = ", ratio);
        if (commBase.IamRoot()) {
            out << d << " " << pp.at(d) << " " << j5q.at(d) << " " << ratio << std::endl;
        }
        if (d >= param.plateau_min() && d <= param.plateau_max()) {
            sumPP += pp.at(d);
            sumJ5q += j5q.at(d);
            sumRatio += ratio;
            nPlateau++;
        }
    }
    rootLogger.info("MDWF m_res: ", param.direction(), " plateau d in [", param.plateau_min(), ", ",
                    param.plateau_max(), "]: m_res = ", sumJ5q / sumPP, " (ratio of sums), ", sumRatio / nPlateau,
                    " (mean of ratios); 12 solves, ", c.iterations, " CG iterations, max CG residue ", c.maxResidue,
                    ", max true residual |b - M x| / |b| = ", maxTrueResidual, " (recorded for ", nTrueResidual,
                    " of 12 components), ", seconds, " s of solves");

    if (!param.reference_file().empty()) {
        rootLogger.info("MDWF m_res: comparing with reference ", param.reference_file(), ", relative tolerance ",
                        param.reference_tolerance());
        if (!mdwfCompareResidualMassReference(param.reference_file(), c, param.reference_tolerance())) {
            throw std::runtime_error(stdLogger.fatal("MDWF m_res reference comparison failed"));
        }
        rootLogger.info("MDWF m_res reference comparison passed");
    }
}

int main(int argc, char **argv) {
    try {
        stdLogger.setVerbosity(INFO);

        MDWFResidualMassParameters param;
        CommunicationBase commBase(&argc, &argv, true);
        param.readfile(commBase, "../parameter/tests/mdwfResidualMass.param", argc, argv);
        commBase.init(param.nodeDim());

        const int HaloDepth = 2;
        initIndexer(HaloDepth, param, commBase);

        const bool mixed = param.mixed_precision() != 0;
        if (param.ls() == 8) {
            mixed ? runMDWFResidualMass<8, true>(commBase, param) : runMDWFResidualMass<8, false>(commBase, param);
        } else if (param.ls() == 16) {
            mixed ? runMDWFResidualMass<16, true>(commBase, param) : runMDWFResidualMass<16, false>(commBase, param);
        } else {
            throw std::runtime_error(stdLogger.fatal("MDWF m_res supports ls = 8 or 16, got ", param.ls()));
        }
        return 0;
    }
    catch (const std::runtime_error &error) {
        rootLogger.error("There has been a runtime error!");
        rootLogger.error(error.what());
        return -1;
    }
}
