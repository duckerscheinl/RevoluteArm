// Tests for the damped least-squares solver (kinematics/numeric/dls.hpp) on a 6R arm:
//
//   bool     dls_step(Vector<T,n>& dphi, const Vector<T,12>& dx, const NumericForwardResult<T,n>& fw_res,
//                     const DiagonalView<T,12>& W, const DiagonalView<T,n>& L_sq)
//            solves (J^T W^2 J + L_sq) dphi = J^T W dx, with J the Jacobian at fw_res and dx the
//            already weighted error; false if the system cannot be solved
//
//   IKStatus dls_inplace(Vector<T,n>& phi, const Rigid<T>& target, const PoseWeights<T>& weights,
//                        arm, tool, DLSOptions<T> options)
//            phi: seed on entry, result on exit
//
// dls_step
//   step_normal_equations  random weights and per-joint damping: the result satisfies the damped
//                          normal equations, checked with a reference system built from J^T and
//                          products instead of gram_rows (W and L via the DiagonalView operators)
//   step_zero_weight_rows  rows with weight 0 have no influence at all
//   step_singular          (one case) no weights and no damping: A = 0 exactly, returns false;
//                          with damping: true and dphi = 0
//
// dls_inplace, round trip: target = forward_numeric(phi*) on a random arm, solve, then
// forward_numeric(result) must reach the target
//   solve_perturbed_seed   seed = phi* + perturbation: never Failed; Converged -> pose reached.
//                          Known limitations, counted against an allowed rate:
//                            "not converged"   slow convergence with a fixed lambda near singular
//                                              configurations (small but nonzero error)
//                            "far from target" a local minimum or a bad region of the error function
//                            "error increased" without step control (fixed lambda, no line search)
//                                              a step can overshoot
//   solve_random_seed      random seed: never Failed; Converged -> pose reached; the non-converged
//                          rate is reported (no global convergence guarantee)
//   solve_position_only    axis weights 0: never Failed; Converged -> position reached
//   solve_exact_seed       (one case) seed = phi*: Converged, phi unchanged
//   solve_nan_target       (one case) NaN in the target: StalledOrNaN, phi unchanged
// All checks of the reached pose use forward_numeric and the Rigid members directly,
// independently of pose_error and jacobian_t.

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <string>
#include "linalg/matrix.hpp"
#include "linalg/norms.hpp"
#include "linalg/diagonal.hpp"
#include "linalg/special_products.hpp"
#include "kinematics/arm_geometry.hpp"
#include "kinematics/general.hpp"
#include "kinematics/numeric/dls.hpp"
#include "test_support/check.hpp"
#include "test_support/numeric.hpp"
#include "test_support/random.hpp"

using namespace kinematics;
using linalg::Matrix;
using linalg::Vector;

constexpr std::uint64_t seed = 5;

// ---------------------------------------------------------------------------------------
// The 6R arm and a random test case

constexpr std::size_t n = 6;
template<std::floating_point T>
using Arm = RevoluteArm<T, Twist::Plus90, Twist::Minus90, Twist::Zero, Twist::Plus90, Twist::Minus90, Twist::Plus90>;
template<std::floating_point T>
using Tool = ToolLink<T, Twist::Plus90>;

const char* name(IKStatus s)
{
    switch (s) {
        case IKStatus::Converged:     return "Converged";
        case IKStatus::StalledOrNaN:  return "StalledOrNaN";
        case IKStatus::MaxIterations: return "MaxIterations";
        case IKStatus::Failed:        return "Failed";
    }
    return "?";
}

const char* type_name(float)  { return "float"; }
const char* type_name(double) { return "double"; }

// Tool pose of a configuration via forward_numeric (forward() itself takes std::array angles)
template<std::floating_point T>
Rigid<T> pose_of(const Vector<T, n>& phi, const Arm<T>& arm, const Tool<T>& tool)
{
    return forward_numeric(phi, arm, tool).tool_pose;
}

// Random arm and tool, a random configuration phi* and its tool pose as the target.
// scale ~ the size of the arm, used for relative tolerances and to weight the axis rows.
template<std::floating_point T>
struct Case {
    Arm<T> arm;
    Tool<T> tool;
    T scale;
    Vector<T, n> phi_true;
    Rigid<T> target;
};

template<std::floating_point T>
Case<T> random_case(test::Rng& rng)
{
    const T pi = std::numbers::pi_v<T>;
    std::array<T, n> transl_cn, transl_ra;
    T scale = T(1);
    for (std::size_t i = 0; i < n; ++i) {
        transl_cn[i] = rng.uniform<T>(T(0), T(1));
        transl_ra[i] = rng.uniform<T>(T(-0.5), T(0.5));
        scale += transl_cn[i] + std::abs(transl_ra[i]);
    }
    const Arm<T> arm(transl_cn, transl_ra);
    const Tool<T> tool(rng.uniform<T>(T(-0.3), T(0.3)), rng.uniform<T>(T(-0.3), T(0.3)), rng.uniform<T>(T(0.05), T(0.3)));
    const auto phi_true = rng.vector<T, n>(-pi, pi);
    return Case<T>{arm, tool, scale, phi_true, pose_of(phi_true, arm, tool)};
}

// full pose; axis weights = arm size, so all rows are in length units
template<std::floating_point T>
PoseWeights<T> full_weights(const Case<T>& tc) { return PoseWeights<T>{T(1), {tc.scale, tc.scale, tc.scale}}; }

template<std::floating_point T>
DLSOptions<T> options(T pos_tol)
{
    DLSOptions<T> opt;
    opt.tol = pos_tol;
    opt.max_iter = 200;
    return opt;
}

// Pose differences computed from the Rigid members directly
template<std::floating_point T>
double position_error(const Rigid<T>& a, const Rigid<T>& b) { return double(linalg::norm2(a.pos - b.pos)); }

template<std::floating_point T>
double max_axis_error(const Rigid<T>& a, const Rigid<T>& b)
{
    double e = 0;
    for (std::size_t k = 0; k < 3; ++k)
        e = std::max(e, double(linalg::norm2(linalg::get_col(a.ori, k) - linalg::get_col(b.ori, k))));
    return e;
}

// Weighted error norm, from the members directly
template<std::floating_point T>
double weighted_error(const Rigid<T>& target, const Rigid<T>& pose, const PoseWeights<T>& w)
{
    double s = std::pow(double(w.pos) * position_error(target, pose), 2);
    for (std::size_t k = 0; k < 3; ++k)
        s += std::pow(double(w.axis[k]) * double(linalg::norm2(linalg::get_col(target.ori, k) - linalg::get_col(pose.ori, k))), 2);
    return std::sqrt(s);
}

// Pose check after a Converged run: position within 10 tol, axes within 10 tol / scale
template<std::floating_point T>
void check_reached(test::Checker& c, const Case<T>& tc, const Vector<T, n>& phi, T pos_tol, const std::string& id)
{
    const Rigid<T> reached = pose_of(phi, tc.arm, tc.tool);
    const double e_pos = position_error(reached, tc.target), e_ax = max_axis_error(reached, tc.target);
    c.track("max position error (converged)", e_pos);
    c.track("max axis error (converged)", e_ax);
    c.check(e_pos <= 10 * double(pos_tol) && e_ax <= 10 * double(pos_tol / tc.scale),
            [&] { return id + test::format(": Converged, but position error %.3g, axis error %.3g", e_pos, e_ax); });
}

// ---------------------------------------------------------------------------------------
// dls_step

template<std::floating_point T>
int test_step_normal_equations(int n_samples, T tol)
{
    test::Checker c(test::format("step_normal_equations %s", type_name(T{})));
    for (int s = 0; s < n_samples; ++s) {
        test::Rng rng(seed, std::uint64_t(s));
        c.sample();
        const Case<T> tc = random_case<T>(rng);
        const auto fw = forward_numeric(tc.phi_true, tc.arm, tc.tool);
        const Matrix<T, 12, n> J = linalg::transpose(jacobian_t(fw));   // reference only

        const auto w = rng.vector<T, 12>(T(0.1), T(2));
        const linalg::DiagonalView<T, 12> W{w};
        const auto l = rng.vector<T, n>(T(1e-4), T(1));
        const linalg::DiagonalView<T, n> L{l};
        const auto dx = rng.vector<T, 12>();
        Vector<T, n> dphi;
        const bool ok = dls_step(dphi, dx, fw, W, L);

        // reference: (J^T W^2 J + L) dphi = J^T W dx
        const Matrix<T, 12, n> WJ = W * J;
        Matrix<T, n, n> A = linalg::transpose(WJ) * WJ;
        A += L;
        const Vector<T, n> rhs = linalg::transpose(WJ) * dx;
        const T sc = linalg::norm_1(A) * linalg::norm_1(dphi) + linalg::norm_1(rhs);
        const double e_ne = double(linalg::norm_1(A * dphi - rhs) / sc);
        c.track("max residual of the damped normal equations", e_ne);
        c.check(ok && e_ne <= double(tol),
                [&] { return test::format("sample %d: ok=%d, residual %.3g", s, ok, e_ne); });
    }
    return c.summary();
}

template<std::floating_point T>
int test_step_zero_weight_rows(int n_samples)
{
    test::Checker c(test::format("step_zero_weight_rows %s", type_name(T{})));
    for (int s = 0; s < n_samples; ++s) {
        test::Rng rng(seed, std::uint64_t(s));
        c.sample();
        const Case<T> tc = random_case<T>(rng);
        const auto fw = forward_numeric(tc.phi_true, tc.arm, tc.tool);

        Vector<T, 12> w = rng.vector<T, 12>(T(0.1), T(2));
        for (std::size_t r = 0; r < 9; ++r) w[r] = T(0);          // only the position rows count
        const linalg::DiagonalView<T, 12> W{w};
        const auto l = rng.vector<T, n>(T(1e-4), T(1));
        const linalg::DiagonalView<T, n> L{l};

        // two errors that differ only in the rows with weight 0
        const auto dx_a = rng.vector<T, 12>();
        Vector<T, 12> dx_b = dx_a;
        for (std::size_t r = 0; r < 9; ++r) dx_b[r] = rng.uniform<T>(T(-10), T(10));

        Vector<T, n> step_a, step_b;
        const bool ok_a = dls_step(step_a, dx_a, fw, W, L);
        const bool ok_b = dls_step(step_b, dx_b, fw, W, L);
        c.check(ok_a && ok_b && linalg::norm_inf(step_a - step_b) == T(0),
                [&] { return test::format("sample %d: rows with weight 0 change the step", s); });
    }
    return c.summary();
}

template<std::floating_point T>
int test_step_singular()
{
    test::Checker c(test::format("step_singular %s", type_name(T{})));
    test::Rng rng(seed, 0);
    const Case<T> tc = random_case<T>(rng);
    const auto fw = forward_numeric(tc.phi_true, tc.arm, tc.tool);
    const auto dx = rng.vector<T, 12>();

    const Vector<T, 12> no_w{};
    const Vector<T, n> no_l{};
    const linalg::DiagonalView<T, 12> W0{no_w};
    const linalg::DiagonalView<T, n> L0{no_l};
    Vector<T, n> dphi;
    c.check(!dls_step(dphi, dx, fw, W0, L0), "no weights, no damping (A = 0) must return false");

    const Vector<T, n> l = linalg::ones<T, n>();
    const linalg::DiagonalView<T, n> L{l};
    const bool ok = dls_step(dphi, dx, fw, W0, L);
    c.check(ok && linalg::norm_inf(dphi) == T(0),
            [&] { return test::format("no weights with damping: ok=%d, step %.3g", ok, double(linalg::norm_inf(dphi))); });
    return c.summary();
}

// ---------------------------------------------------------------------------------------
// dls_inplace, round trip

template<std::floating_point T>
int test_solve_perturbed_seed(int n_samples, T pos_tol)
{
    test::Checker c(test::format("solve_perturbed_seed %s", type_name(T{})));
    for (int s = 0; s < n_samples; ++s) {
        test::Rng rng(seed + 1, std::uint64_t(s));
        c.sample();
        const Case<T> tc = random_case<T>(rng);
        const PoseWeights<T> weights = full_weights(tc);
        const std::string id = test::format("sample %d", s);

        Vector<T, n> phi = tc.phi_true;
        for (std::size_t i = 0; i < n; ++i) phi[i] += rng.uniform<T>(T(-0.3), T(0.3));
        const double e_seed = weighted_error(tc.target, pose_of(phi, tc.arm, tc.tool), weights);

        const IKStatus st = dls_inplace(phi, tc.target, weights, tc.arm, tc.tool, options(pos_tol));
        const Rigid<T> reached = pose_of(phi, tc.arm, tc.tool);
        const double e_pos = position_error(reached, tc.target);
        c.check(st != IKStatus::Failed, [&] { return id + ": Failed"; });
        if (st == IKStatus::Converged) check_reached(c, tc, phi, pos_tol, id);
        c.tolerate("not converged", st == IKStatus::Converged);
        c.tolerate("far from target (position error > 1e-3 of the arm size)", e_pos <= 1e-3 * double(tc.scale));
        c.tolerate("error increased", weighted_error(tc.target, reached, weights) <= e_seed);
        if (st != IKStatus::Converged)
            c.log("not_converged", "sample,status,position_error,axis_error", s, name(st), e_pos,
                  max_axis_error(reached, tc.target));
    }
    c.allow("not converged", 0.06);
    c.allow("far from target (position error > 1e-3 of the arm size)", 0.01);
    c.allow("error increased", 0.01);
    return c.summary();
}

template<std::floating_point T>
int test_solve_random_seed(int n_samples, T pos_tol)
{
    test::Checker c(test::format("solve_random_seed %s", type_name(T{})));
    const T pi = std::numbers::pi_v<T>;
    for (int s = 0; s < n_samples; ++s) {
        test::Rng rng(seed + 2, std::uint64_t(s));
        c.sample();
        const Case<T> tc = random_case<T>(rng);
        const std::string id = test::format("sample %d", s);

        Vector<T, n> phi = rng.vector<T, n>(-pi, pi);
        const IKStatus st = dls_inplace(phi, tc.target, full_weights(tc), tc.arm, tc.tool, options(pos_tol));
        c.check(st != IKStatus::Failed, [&] { return id + ": Failed"; });
        if (st == IKStatus::Converged) check_reached(c, tc, phi, pos_tol, id);
        c.tolerate("not converged", st == IKStatus::Converged);
    }
    c.allow("not converged", 0.6);   // DLS has no global guarantee; the bound only guards against regressions
    return c.summary();
}

template<std::floating_point T>
int test_solve_position_only(int n_samples, T pos_tol)
{
    test::Checker c(test::format("solve_position_only %s", type_name(T{})));
    for (int s = 0; s < n_samples; ++s) {
        test::Rng rng(seed + 3, std::uint64_t(s));
        c.sample();
        const Case<T> tc = random_case<T>(rng);
        const std::string id = test::format("sample %d", s);
        const PoseWeights<T> pos_only{T(1), {T(0), T(0), T(0)}};

        Vector<T, n> phi = tc.phi_true;
        for (std::size_t i = 0; i < n; ++i) phi[i] += rng.uniform<T>(T(-0.3), T(0.3));
        const IKStatus st = dls_inplace(phi, tc.target, pos_only, tc.arm, tc.tool, options(pos_tol));
        const double e_pos = position_error(pose_of(phi, tc.arm, tc.tool), tc.target);
        c.check(st != IKStatus::Failed, [&] { return id + ": Failed"; });
        if (st == IKStatus::Converged) {
            c.track("max position error (converged)", e_pos);
            c.check(e_pos <= 10 * double(pos_tol),
                    [&] { return id + test::format(": Converged, but position error %.3g", e_pos); });
        }
        c.tolerate("not converged", st == IKStatus::Converged);
    }
    c.allow("not converged", 0.01);
    return c.summary();
}

template<std::floating_point T>
int test_solve_exact_seed(T pos_tol)
{
    test::Checker c(test::format("solve_exact_seed %s", type_name(T{})));
    test::Rng rng(seed + 4, 0);
    const Case<T> tc = random_case<T>(rng);

    Vector<T, n> phi = tc.phi_true;
    const IKStatus st = dls_inplace(phi, tc.target, full_weights(tc), tc.arm, tc.tool, options(pos_tol));
    const double moved = double(linalg::norm_inf(phi - tc.phi_true));
    c.check(st == IKStatus::Converged && moved == 0.0,
            [&] { return test::format("seed = solution -> %s, phi changed by %.3g", name(st), moved); });
    return c.summary();
}

template<std::floating_point T>
int test_solve_nan_target(T pos_tol)
{
    test::Checker c(test::format("solve_nan_target %s", type_name(T{})));
    test::Rng rng(seed + 5, 0);
    const Case<T> tc = random_case<T>(rng);

    // the first step is NaN, so the solver stops with StalledOrNaN before applying it
    Rigid<T> bad = tc.target;
    bad.pos[0] = std::numeric_limits<T>::quiet_NaN();
    Vector<T, n> phi = tc.phi_true;
    const IKStatus st = dls_inplace(phi, bad, full_weights(tc), tc.arm, tc.tool, options(pos_tol));
    const double moved = double(linalg::norm_inf(phi - tc.phi_true));
    c.check(st == IKStatus::StalledOrNaN && moved == 0.0,
            [&] { return test::format("NaN in the target -> %s, phi changed by %.3g", name(st), moved); });
    return c.summary();
}

// ---------------------------------------------------------------------------------------

template<std::floating_point T>
int run_all(T step_tol, T pos_tol)
{
    int failed = 0;
    failed += test_step_normal_equations<T>(1000, step_tol);
    failed += test_step_zero_weight_rows<T>(1000);
    failed += test_step_singular<T>();
    failed += test_solve_perturbed_seed<T>(1000, pos_tol);
    failed += test_solve_random_seed<T>(1000, pos_tol);
    failed += test_solve_position_only<T>(1000, pos_tol);
    failed += test_solve_exact_seed<T>(pos_tol);
    failed += test_solve_nan_target<T>(pos_tol);
    return failed;
}

int main()
{
    int failed = 0;
    //failed += run_all<double>(1e-12, 1e-10);
    failed += run_all<float>(1e-5f, 1e-4f);
    return failed == 0 ? 0 : 1;
}
