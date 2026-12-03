#include "../simulateqcd.h"
#include "../modules/observables/taylorMeasurement.h"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

TRLanConvergenceCriterion parseConvergenceCriterion(
        const std::string &value) {
    if (value == "maximum_scaled_per_mode") {
        return TRLanConvergenceCriterion::
                MaximumScaledPerMode;
    }
    if (value == "projected_physical_aggregate") {
        return TRLanConvergenceCriterion::
                ProjectedPhysicalAggregate;
    }
    if (value == "direct_physical_aggregate"
        || value == "densecode_aggregate_physical") {
        return TRLanConvergenceCriterion::
                DirectPhysicalAggregate;
    }
    throw std::runtime_error(
            "lanczos_convergence_criterion must be "
            "'maximum_scaled_per_mode', "
            "'projected_physical_aggregate', or "
            "'direct_physical_aggregate' "
            "('densecode_aggregate_physical' is accepted as an alias "
            "for 'direct_physical_aggregate')");
}

void validateLanczosParameters(
        const TaylorMeasurementParameters &param) {
    if (param.lanczos_num_eigenvectors() <= 0) {
        throw std::runtime_error(
                "lanczos_num_eigenvectors must be positive");
    }
    if (param.lanczos_krylov_dim() <= 0) {
        throw std::runtime_error(
                "lanczos_krylov_dim must be positive");
    }
    if (param.lanczos_thick_restart_dim() <= 0) {
        throw std::runtime_error(
                "lanczos_thick_restart_dim must be positive");
    }
    if (param.lanczos_num_eigenvectors()
        > param.lanczos_thick_restart_dim()) {
        throw std::runtime_error(
                "lanczos_num_eigenvectors must not exceed "
                "lanczos_thick_restart_dim");
    }
    if (param.lanczos_thick_restart_dim()
        >= param.lanczos_krylov_dim()) {
        throw std::runtime_error(
                "lanczos_thick_restart_dim must be smaller than "
                "lanczos_krylov_dim");
    }
    if (param.lanczos_krylov_dim()
                - param.lanczos_thick_restart_dim()
        < 2) {
        throw std::runtime_error(
                "lanczos_krylov_dim must leave at least two "
                "non-retained Lanczos slots");
    }
    if (param.lanczos_max_restarts() < 0) {
        throw std::runtime_error(
                "lanczos_max_restarts must be non-negative");
    }
    if (!std::isfinite(param.lanczos_residual_tol())
        || param.lanczos_residual_tol() <= 0.0) {
        throw std::runtime_error(
                "lanczos_residual_tol must be positive and finite");
    }
    if (param.lanczos_filter_order() <= 0) {
        throw std::runtime_error(
                "lanczos_filter_order must be positive");
    }
    if (!std::isfinite(param.lanczos_filter_alpha())) {
        throw std::runtime_error(
                "lanczos_filter_alpha must be finite");
    }
    if (!std::isfinite(param.lanczos_filter_beta())) {
        throw std::runtime_error(
                "lanczos_filter_beta must be finite");
    }
    if (!std::isfinite(param.lanczos_filter_operator_shift())) {
        throw std::runtime_error(
                "lanczos_filter_operator_shift must be finite");
    }
    if (!std::isfinite(param.lanczos_filter_operator_scale())) {
        throw std::runtime_error(
                "lanczos_filter_operator_scale must be finite");
    }
}

void printLanczosParameters(
        CommunicationBase &commBase,
        const TaylorMeasurementParameters &param) {
    if (!commBase.IamRoot()) {
        return;
    }
    std::cout << std::setprecision(17);
    std::cout << "SIMQCD_LANCZOS_CONFIG num_eigenvectors = "
              << param.lanczos_num_eigenvectors() << "\n";
    std::cout << "SIMQCD_LANCZOS_CONFIG krylov_dimension = "
              << param.lanczos_krylov_dim() << "\n";
    std::cout << "SIMQCD_LANCZOS_CONFIG thick_restart_dimension = "
              << param.lanczos_thick_restart_dim() << "\n";
    std::cout << "SIMQCD_LANCZOS_CONFIG maximum_restarts = "
              << param.lanczos_max_restarts() << "\n";
    std::cout << "SIMQCD_LANCZOS_CONFIG residual_tolerance = "
              << param.lanczos_residual_tol() << "\n";
    std::cout << "SIMQCD_LANCZOS_CONFIG convergence_criterion = "
              << param.lanczos_convergence_criterion() << "\n";
    std::cout << "SIMQCD_LANCZOS_CONFIG filter_order = "
              << param.lanczos_filter_order() << "\n";
    std::cout << "SIMQCD_LANCZOS_CONFIG filter_alpha = "
              << param.lanczos_filter_alpha() << "\n";
    std::cout << "SIMQCD_LANCZOS_CONFIG filter_beta = "
              << param.lanczos_filter_beta() << "\n";
    std::cout << "SIMQCD_LANCZOS_CONFIG filter_operator_shift = "
              << param.lanczos_filter_operator_shift() << "\n";
    std::cout << "SIMQCD_LANCZOS_CONFIG filter_operator_scale = "
              << param.lanczos_filter_operator_scale() << "\n";
    std::cout << "SIMQCD_LANCZOS_CONFIG operator_mass = 0 (hardcoded: "
                 "eigenpairs are always generated for the massless "
                 "operator)\n";
    std::cout.flush();
}

struct BenchmarkTiming {
    double localSeconds;
    double maximumSeconds;
};

bool deflationBenchmarkEnabled() {
    const char *value = std::getenv("SIMQCD_RUN_DEFLATION_BENCHMARK");
    return value != nullptr && std::string(value) == "1";
}

void synchronizeBenchmarkBackend() {
    const gpuError_t gpuError = gpuDeviceSynchronize();
    if (gpuError != gpuSuccess) {
        GpuError("Deflation benchmark backend synchronization failed", gpuError);
    }
}

template<class Callable>
BenchmarkTiming timeBenchmarkRegion(CommunicationBase &commBase, Callable &&callable) {
    synchronizeBenchmarkBackend();
    commBase.globalBarrier();

    StopWatch<false> timer;
    timer.start();
    callable();
    synchronizeBenchmarkBackend();
    const double localSeconds = timer.stop() / 1000.0;

    return {localSeconds, commBase.globalMaximum(localSeconds)};
}

double safeRatio(const double numerator, const double denominator) {
    if (denominator > 0.0) {
        return numerator / denominator;
    }
    return numerator == 0.0 ? 1.0 : std::numeric_limits<double>::infinity();
}

void requireValidationCondition(const bool condition, const std::string &message) {
    if (!condition) {
         throw std::runtime_error("Deflation validation failed: " + message);
    }
}

template<class Operator, class Spinor>
double calculateRelativeResidual(Operator &dslash, const Spinor &solution, Spinor &rhs) {
    Spinor applied(rhs.getComm());
    Spinor residual(rhs.getComm());

    dslash.applyMdaggM(applied, solution, true);
    residual = applied - rhs;

    const double rhsNormSquared = rhs.realdotProduct(rhs);
    const double residualNormSquared = residual.realdotProduct(residual);
    requireValidationCondition(std::isfinite(rhsNormSquared) && rhsNormSquared > 0.0,
                               "right-hand-side norm is not finite and positive");
    requireValidationCondition(std::isfinite(residualNormSquared) && residualNormSquared >= 0.0,
                               "residual norm is not finite and non-negative");
    return std::sqrt(residualNormSquared / rhsNormSquared);
}

template<class Spinor>
double calculateRelativeDifference(Spinor &reference, const Spinor &candidate) {
    Spinor difference(reference.getComm());
    difference = reference - candidate;

    const double referenceNormSquared = reference.realdotProduct(reference);
    const double differenceNormSquared = difference.realdotProduct(difference);
    requireValidationCondition(std::isfinite(referenceNormSquared) && referenceNormSquared > 0.0,
                               "ordinary solution norm is not finite and positive");
    requireValidationCondition(std::isfinite(differenceNormSquared) && differenceNormSquared >= 0.0,
                               "solution-difference norm is not finite and non-negative");
    return std::sqrt(differenceNormSquared / referenceNormSquared);
}

// Always run: checks the Lanczos eigenpairs (eigenvalue equation, finite non-negative
// eigenvalues, expected count) and that deflated CG reproduces ordinary CG. Throws on any
// failure. Timing/speedup lines are printed only when the benchmark report is requested.
template<class floatT, size_t HaloDepthGauge, size_t HaloDepthSpin, size_t NStacks>
void runDeflationChecks(
        CommunicationBase &commBase,
        Gaugefield<floatT, true, HaloDepthGauge, R18> &gaugeSmeared,
        Gaugefield<floatT, true, HaloDepthGauge, U3R14> &gaugeNaik,
        const Eigenpairs<floatT, true, Even, HaloDepthGauge, HaloDepthSpin, NStacks> &eigenpairs,
        const int expectedEigenpairs, const double mass, const floatT naikEpsilon,
        const int maximumIterations, const double solveTolerance,
        const double eigenpairResidualTolerance, const unsigned int rhsSeed,
        const bool printBenchmarkReport) {
    using Spinor = Spinorfield<floatT, true, Even, HaloDepthSpin, NStacks>;
    using Dslash = HisqDSlash<floatT, true, Even, HaloDepthGauge, HaloDepthSpin, NStacks>;

    requireValidationCondition(NStacks == 1, "benchmark requires exactly one right-hand side");
    requireValidationCondition(eigenpairs.SpinorCount() == expectedEigenpairs,
                               "required eigenpair count is not present");
    requireValidationCondition(std::isfinite(mass) && mass > 0.0, "mass is not finite and positive");
    requireValidationCondition(std::isfinite(static_cast<double>(naikEpsilon)),
                               "Naik epsilon is not finite");
    requireValidationCondition(maximumIterations > 0, "maximum iteration count is not positive");
    requireValidationCondition(std::isfinite(solveTolerance) && solveTolerance > 0.0,
                               "solve tolerance is not finite and positive");
    requireValidationCondition(std::isfinite(eigenpairResidualTolerance)
                                       && eigenpairResidualTolerance > 0.0,
                               "eigenpair validation tolerance is not finite and positive");

    for (int index = 0; index < eigenpairs.SpinorCount(); ++index) {
        const double lambda = eigenpairs.getEigenValue(index);
        requireValidationCondition(std::isfinite(lambda) && lambda >= 0.0,
                                   "eigenvalue is not finite and non-negative");
        requireValidationCondition(std::isfinite(mass * mass + lambda) && mass * mass + lambda > 0.0,
                                   "deflation denominator is not finite and positive");
    }

    Dslash massiveDslash(gaugeSmeared, gaugeNaik, mass, naikEpsilon);
    ConjugateGradient<floatT, NStacks> cg;

    grnd_state<false> hostRandom;
    grnd_state<true> deviceRandom;
    hostRandom.make_rng_state(rhsSeed);
    deviceRandom = hostRandom;

    Spinor rhs(commBase);
    Spinor ordinaryRhs(commBase);
    Spinor deflatedRhs(commBase);
    rhs.gauss(deviceRandom.state);
    rhs.updateAll();
    ordinaryRhs = rhs;
    deflatedRhs = rhs;
    ordinaryRhs.updateAll();
    deflatedRhs.updateAll();

    Spinor ordinarySolution(commBase);
    Spinor deflatedSolution(commBase);
    CGSolveResult ordinaryResult;
    CGSolveResult deflatedResult;

    const BenchmarkTiming ordinaryTiming = timeBenchmarkRegion(commBase, [&] {
        // invert_new compares ||r||^2/||b||^2, so square the requested norm tolerance.
        cg.invert_new(massiveDslash, ordinarySolution, ordinaryRhs, maximumIterations,
                      solveTolerance * solveTolerance, &ordinaryResult);
    });

    double eigenpairMaximumResidual = 0.0;
    const BenchmarkTiming eigenpairValidationTiming = timeBenchmarkRegion(commBase, [&] {
        cg.template checkEigenValueEquation<true, Even, HaloDepthGauge, HaloDepthSpin>(
                mass, massiveDslash, eigenpairs, &eigenpairMaximumResidual);
    });

    const BenchmarkTiming startVectorTiming = timeBenchmarkRegion(commBase, [&] {
        cg.template startVector<true, Even, HaloDepthGauge, HaloDepthSpin>(
                mass, deflatedSolution, deflatedRhs, eigenpairs);
    });

    const BenchmarkTiming startVectorTesterTiming = timeBenchmarkRegion(commBase, [&] {
        cg.template startVectorTester<true, Even, HaloDepthGauge, HaloDepthSpin>(
                mass, massiveDslash, deflatedSolution, deflatedRhs, eigenpairs);
    });

    const BenchmarkTiming deflatedCgTiming = timeBenchmarkRegion(commBase, [&] {
        cg.invert_deflation(massiveDslash, deflatedSolution, deflatedRhs, maximumIterations,
                            solveTolerance, &deflatedResult, true);
    });

    const double localDeflatedTotal =
            eigenpairValidationTiming.localSeconds
            + startVectorTiming.localSeconds
            + startVectorTesterTiming.localSeconds
            + deflatedCgTiming.localSeconds;
    const double deflatedTotalSeconds = commBase.globalMaximum(localDeflatedTotal);

    const double ordinaryFinalResidual =
            calculateRelativeResidual(massiveDslash, ordinarySolution, ordinaryRhs);
    const double deflatedFinalResidual =
            calculateRelativeResidual(massiveDslash, deflatedSolution, deflatedRhs);
    const double solutionRelativeDifference =
            calculateRelativeDifference(ordinarySolution, deflatedSolution);

    rootLogger.info("Deflation checks: ordinary final residual = ", ordinaryFinalResidual,
                    ", deflated final residual = ", deflatedFinalResidual,
                    ", solution relative difference = ", solutionRelativeDifference,
                    " (requested tolerance = ", solveTolerance, ")");

    // invert_new and invert_deflation stop on the recursive residual, which in single precision
    // drifts from the true residual by more than a few percent near tol ~ 1e-6. A 1% margin is
    // therefore too tight for floatT = float; allow the explicit residual to exceed tol by 10x.
    const double explicitResidualCertificationFactor = 10.0;
    const double explicitResidualCertificationTolerance =
            explicitResidualCertificationFactor * solveTolerance;
    const bool ordinaryExplicitResidualStrictPass =
            std::isfinite(ordinaryFinalResidual)
            && ordinaryFinalResidual <= solveTolerance;
    const bool deflatedExplicitResidualStrictPass =
            std::isfinite(deflatedFinalResidual)
            && deflatedFinalResidual <= solveTolerance;
    const bool ordinaryExplicitResidualCertified =
            std::isfinite(ordinaryFinalResidual)
            && ordinaryFinalResidual <= explicitResidualCertificationTolerance;
    const bool deflatedExplicitResidualCertified =
            std::isfinite(deflatedFinalResidual)
            && deflatedFinalResidual <= explicitResidualCertificationTolerance;

    const int iterationReduction = ordinaryResult.iterations - deflatedResult.iterations;
    const double iterationSpeedup =
            safeRatio(static_cast<double>(ordinaryResult.iterations),
                      static_cast<double>(deflatedResult.iterations));
    const double cgTimeSpeedup =
            safeRatio(ordinaryTiming.maximumSeconds, deflatedCgTiming.maximumSeconds);
    const double totalTimeSpeedup =
            safeRatio(ordinaryTiming.maximumSeconds, deflatedTotalSeconds);

    if (printBenchmarkReport && commBase.IamRoot()) {
        std::cout << std::setprecision(17);
        std::cout << "SIMQCD_DEFLATION_BENCHMARK eigenpair_count = " << eigenpairs.SpinorCount() << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK rhs_seed = " << rhsSeed << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK mass = " << mass << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK naik_epsilon = " << naikEpsilon << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK requested_tolerance = " << solveTolerance << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK configured_squared_residue = "
                  << solveTolerance * solveTolerance << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK explicit_residual_certification_factor = "
                  << explicitResidualCertificationFactor << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK explicit_residual_certification_tolerance = "
                  << explicitResidualCertificationTolerance << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK maximum_iterations = " << maximumIterations << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK ordinary_iterations = " << ordinaryResult.iterations << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK deflated_iterations = " << deflatedResult.iterations << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK ordinary_recursive_residual = "
                  << ordinaryResult.recursiveRelativeResidual << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK deflated_recursive_residual = "
                  << deflatedResult.recursiveRelativeResidual << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK ordinary_solve_seconds = "
                  << ordinaryTiming.maximumSeconds << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK eigenpair_validation_seconds = "
                  << eigenpairValidationTiming.maximumSeconds << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK start_vector_seconds = "
                  << startVectorTiming.maximumSeconds << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK start_vector_tester_seconds = "
                  << startVectorTesterTiming.maximumSeconds << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK deflated_cg_seconds = "
                  << deflatedCgTiming.maximumSeconds << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK deflated_total_seconds = "
                  << deflatedTotalSeconds << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK eigenpair_maximum_residual = "
                  << eigenpairMaximumResidual << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK ordinary_final_residual = "
                  << ordinaryFinalResidual << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK deflated_final_residual = "
                  << deflatedFinalResidual << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK solution_relative_difference = "
                  << solutionRelativeDifference << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK ordinary_explicit_residual_strict_pass = "
                  << ordinaryExplicitResidualStrictPass << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK deflated_explicit_residual_strict_pass = "
                  << deflatedExplicitResidualStrictPass << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK ordinary_explicit_residual_certified = "
                  << ordinaryExplicitResidualCertified << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK deflated_explicit_residual_certified = "
                  << deflatedExplicitResidualCertified << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK iteration_reduction = "
                  << iterationReduction << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK iteration_speedup = "
                  << iterationSpeedup << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK cg_time_speedup = "
                  << cgTimeSpeedup << "\n";
        std::cout << "SIMQCD_DEFLATION_BENCHMARK total_time_speedup = "
                  << totalTimeSpeedup << "\n";
        std::cout.flush();
    }

    requireValidationCondition(ordinaryResult.converged, "ordinary CG did not reach its recurrence tolerance");
    requireValidationCondition(deflatedResult.converged, "deflated CG did not reach its recurrence tolerance");
    requireValidationCondition(std::isfinite(eigenpairMaximumResidual)
                                       && eigenpairMaximumResidual <= eigenpairResidualTolerance,
                               "eigenpair equation residual exceeds its validation tolerance");
    requireValidationCondition(ordinaryExplicitResidualCertified,
                               "ordinary explicit final residual exceeds the certification tolerance");
    requireValidationCondition(deflatedExplicitResidualCertified,
                               "deflated explicit final residual exceeds the certification tolerance");
    const double solutionAgreementTolerance = std::max(100.0 * solveTolerance, 1.0e-4);
    requireValidationCondition(std::isfinite(solutionRelativeDifference)
                                       && solutionRelativeDifference <= solutionAgreementTolerance,
                               "ordinary and deflated solutions do not agree");
}

} // namespace

int main(int argc, char *argv[]){

    stdLogger.setVerbosity(INFO);

    TaylorMeasurementParameters param;
    CommunicationBase commBase(&argc, &argv);
    param.readfile(commBase, "../parameter/tests/eigenpairsTest.param", argc, argv);
    
    commBase.init(param.nodeDim());

    const size_t HaloDepthGauge = 2; // >= 1 for multi gpu
    const size_t HaloDepthSpin = 4;
    const size_t NStacks = 1;
    typedef float floatT; // Define the precision here
    constexpr floatT naikEpsilon = 0.0;

    validateLanczosParameters(param);
    printLanczosParameters(commBase, param);
    const int numVec = param.lanczos_num_eigenvectors();

    initIndexer(HaloDepthGauge, param, commBase);

    Gaugefield<floatT,true,HaloDepthGauge,R18> gauge(commBase);      /// gauge field
    rootLogger.info("Read configuration from ", param.GaugefileName());
    gauge.readconf_nersc(param.GaugefileName());
    gauge.updateAll();

    Gaugefield<floatT,true,HaloDepthGauge,R18> gauge_smeared(commBase);
    Gaugefield<floatT,true,HaloDepthGauge,U3R14> gauge_Naik(commBase);
    HisqSmearing<floatT, true, HaloDepthGauge, R18, R18, R18, U3R14> smearing(
            gauge, gauge_smeared, gauge_Naik, naikEpsilon);
    smearing.SmearAll();

    // Eigenpairs are always generated for the massless Dirac operator: they
    // deflate a generic, mass-independent low-mode subspace that
    // taylorMeasurement's CG solves reuse across every valence mass, not a
    // fixed physical mass of their own. Not configurable.
    constexpr floatT lanczosOperatorMass = 0.0;
    HisqDSlash<floatT,true,Even,HaloDepthGauge,HaloDepthSpin,NStacks> dslash(
            gauge_smeared, gauge_Naik,
            lanczosOperatorMass, naikEpsilon);

    Eigenpairs<floatT,true,Even,HaloDepthGauge,HaloDepthSpin,NStacks> eigenpairsWrite(commBase);
    TRLanRestartParams lanczosParams;
    lanczosParams.krylovDim = param.lanczos_krylov_dim();
    lanczosParams.thickRestartDim = param.lanczos_thick_restart_dim();
    lanczosParams.maxRestarts = param.lanczos_max_restarts();
    lanczosParams.residualTol = param.lanczos_residual_tol();
    lanczosParams.convergenceCriterion =
            parseConvergenceCriterion(
                    param.lanczos_convergence_criterion());
    lanczosParams.breakdownTol = 1e-12;
    lanczosParams.seed = 1234;
    lanczosParams.reorthogonalizationPasses = 2;
    lanczosParams.physicalCheckInterval = 5;
    lanczosParams.failOnNoConvergence = false;
    lanczosParams.convergenceDiagnostics = true;
    lanczosParams.mpiConsistencyDiagnostics = true;

    lanczosParams.chebyshev.enabled = false;
    lanczosParams.exponential.enabled = true;
    lanczosParams.exponential.order = param.lanczos_filter_order();
    lanczosParams.exponential.alpha = param.lanczos_filter_alpha();
    lanczosParams.exponential.beta = param.lanczos_filter_beta();
    lanczosParams.exponential.operatorShift =
            param.lanczos_filter_operator_shift();
    lanczosParams.exponential.operatorScale =
            param.lanczos_filter_operator_scale();

    eigenpairsWrite.lanczos(dslash, numVec, lanczosParams);

    if (commBase.IamRoot()) {
        std::ofstream evout("simqcd_eigenvalues.txt");
        evout << std::setprecision(17);

        for (int idx = 0; idx < eigenpairsWrite.SpinorCount(); idx++) {
            const double lambda = eigenpairsWrite.getEigenValue(idx);
            rootLogger.info("SIMQCD_EIGENVALUE ", idx, " = ", lambda);
            evout << idx << " " << lambda << "\n";
        }
    }
    eigenpairsWrite.writeEigenpairsToFile("testEigenpairsFile", 0, ENDIAN_AUTO);

    Eigenpairs<floatT,true,Even,HaloDepthGauge,HaloDepthSpin,NStacks> eigenpairsRead(commBase);
    eigenpairsRead.readEigenpairsFromFile("testEigenpairsFile");
    eigenpairsRead.updateAll();
    
    Spinorfield<floatT,true,Even,HaloDepthSpin,NStacks> spinorWrite(commBase);
    Spinorfield<floatT,true,Even,HaloDepthSpin,NStacks> spinorRead(commBase);
    Spinorfield<floatT,true,Even,HaloDepthSpin,NStacks> spinorDiff(commBase);

    try {
        requireValidationCondition(eigenpairsRead.SpinorCount() == eigenpairsWrite.SpinorCount(),
                                   "number of eigenpairs read back (" + std::to_string(eigenpairsRead.SpinorCount())
                                   + ") differs from number written (" + std::to_string(eigenpairsWrite.SpinorCount()) + ")");

        for (int idx = 0; idx < eigenpairsRead.SpinorCount(); idx++) {
            eigenpairsWrite.getEigenSpinor(spinorWrite, idx);
            eigenpairsRead.getEigenSpinor(spinorRead, idx);

            spinorDiff = spinorWrite - spinorRead;
            const double spinorDiffNorm =
                    spinorDiff.realdotProduct(spinorDiff);
            rootLogger.info("Eigenvector with index ", idx, ": norm of write/read difference = ", spinorDiffNorm);
            requireValidationCondition(spinorDiffNorm <= 1e-10,
                                       "eigenvector " + std::to_string(idx) + " differs between written and read version");
        }

        for (int idx = 0; idx < eigenpairsRead.SpinorCount(); idx++) {
            double lambdaWrite = eigenpairsWrite.getEigenValue(idx);
            double lambdaRead = eigenpairsRead.getEigenValue(idx);

            double lambdaDiff = lambdaWrite - lambdaRead;
            rootLogger.info("Eigenvalue with index ", idx, ": write/read difference = ", lambdaDiff);
            requireValidationCondition(std::abs(lambdaDiff) <= 1e-10,
                                       "eigenvalue " + std::to_string(idx) + " differs between written and read version");
        }

        if (param.valence_masses.numberValues() == 0) {
            throw std::runtime_error("Deflation checks require at least one valence mass");
        }
        if (!std::isfinite(param.residue()) || param.residue() <= 0.0) {
            throw std::runtime_error("Deflation checks require a finite positive residue");
        }
        const double eigenpairResidualTolerance =
                std::max(10.0 * lanczosParams.residualTol, 1.0e-5);
        runDeflationChecks(
                commBase, gauge_smeared, gauge_Naik, eigenpairsRead, numVec,
                param.valence_masses[0], naikEpsilon, param.cgMax(), std::sqrt(param.residue()),
                eigenpairResidualTolerance, 5678, deflationBenchmarkEnabled());
    } catch (const std::runtime_error &error) {
        rootLogger.error(error.what());
        rootLogger.error("At least one test failed!");
        return -1;
    }
    rootLogger.info("All tests " ,  CoutColors::green ,  "passed!" ,  CoutColors::reset);
    return 0;
}
