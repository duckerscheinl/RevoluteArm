// Randomized consistency tests:
//   1. general forward kinematics vs. planar forward kinematics
//   2. forward_numeric vs. forward, and the joint axes z_i, p_i it returns
//
// Part 1:
// Special case of the general arm that reproduces the planar 2-link arm:
//   - RevoluteArm<T, Plus90, Zero>({0, R1}, {0, 0}): the +90 deg twist turns the first joint
//     axis horizontal, the upper arm R1 runs along the second link's common normal
//   - ToolLink<T, Plus90>(0, 0, R2): the forearm R2 along the tool's approach direction
//
// Mapping between the two models:
//   planar (x2, y2) with angles (phi1, phi2), measured from the vertical
//   general: angles (phi1 + pi/2, phi2 + pi/2), since the DH zero of the first joint is the
//   horizontal, and the tool's twist turns its approach direction a quarter turn away from
//   the second link; the result is (x, y, z) = (x2, 0, y2)
//
// Part 2, for random arms with several twist patterns and a random world transform:
//   - forward_numeric(...).tool must equal forward(...)   (two loops in opposite directions)
//   - every z_i must be a unit vector
//   - z_i and p_i are checked independently of their own computation, by finite differences
//     of forward(): turning joint i by d(phi_i) moves the tool point by z_i x (p - p_i) d(phi_i)
//     and turns every tool axis a by z_i x a d(phi_i). Central differences of forward() must
//     match these columns of the Jacobian.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <type_traits>
#include "kinematics/arm_geometry.hpp"
#include "kinematics/analytic/planar.hpp"
#include "kinematics/general.hpp"
#include "geometry/rigid.hpp"
#include "test_support/check.hpp"
#include "test_support/kinematics.hpp"
#include "test_support/random.hpp"
#include "test_support/numeric.hpp"
#include "linalg/special_products.hpp"

using kinematics::RevoluteArm;
using kinematics::ToolLink;
using kinematics::Twist;

constexpr std::uint64_t seed = 7;

template<std::floating_point T>
int test_planar(int n, T rel_tol)
{
    test::Checker c(test::format("general vs. planar %s", sizeof(T) == 4 ? "float" : "double"));
    const T half_pi = std::numbers::pi_v<T> / 2;
    for (int i = 0; i < n; ++i) {
        test::Rng rng(seed, std::uint64_t(i));
        c.sample();
        const T R1 = rng.uniform<T>(T(0.1), T(10)), R2 = rng.uniform<T>(T(0.1), T(10));
        const T phi1 = rng.angle<T>(), phi2 = rng.angle<T>();
        const RevoluteArm<T, Twist::Plus90, Twist::Zero> arm({0, R1}, {0, 0});
        const ToolLink<T, Twist::Plus90> tool(0, 0, R2);

        const auto p = kinematics::planar::forward(R1, phi1, R2, phi2);                  // (1, x2, y2)
        const auto g = kinematics::forward(std::array<T, 2>{phi1 + half_pi, phi2 + half_pi}, arm, tool);

        const double err = std::max({std::abs(double(g.pos[0] - p[1])), std::abs(double(g.pos[1])),
                                     std::abs(double(g.pos[2] - p[2]))}) / double(R1 + R2);
        c.track("max relative error", err);
        c.check(err <= double(rel_tol), [&] {
            return test::format("sample %d: R1=%g R2=%g phi=(%g, %g), relative error %.3g", i, double(R1),
                                double(R2), double(phi1), double(phi2), err);
        });
    }
    return c.summary();
}

// Random tool for either kind of ToolLink
template<std::floating_point T, Twist tool_twist>
ToolLink<T, tool_twist> random_tool(test::Rng& rng)
{
    if constexpr (tool_twist == Twist::Zero)
        return ToolLink<T, tool_twist>(rng.uniform<T>(T(-1), T(1)), rng.uniform<T>(T(0), T(1)));   // (axial, radial)
    else
        return ToolLink<T, tool_twist>(rng.uniform<T>(T(-1), T(1)), rng.uniform<T>(T(-1), T(1)),
                                       rng.uniform<T>(T(-1), T(1)));
}

template<std::floating_point T, Twist tool_twist, Twist... twists>
int test_numeric(int n, double tol_tool, double tol_fd, const char* label)
{
    constexpr std::size_t N = sizeof...(twists);
    test::Checker c(label);

    for (int s = 0; s < n; ++s) {
        test::Rng rng(seed + 1, std::uint64_t(s));
        c.sample();
        std::array<T, N> transl_cn, transl_ra;
        for (std::size_t i = 0; i < N; ++i) {
            transl_cn[i] = rng.uniform<T>(T(0), T(1));
            transl_ra[i] = rng.uniform<T>(T(-1), T(1));
        }
        const auto phi = rng.angles<T, N>();
        const RevoluteArm<T, twists...> arm(transl_cn, transl_ra, test::random_rigid<T>(rng));
        const auto tool = random_tool<T, tool_twist>(rng);
        const T scale = T(1) + std::accumulate(transl_cn.begin(), transl_cn.end(), T(0))
                             + std::accumulate(transl_ra.begin(), transl_ra.end(), T(0),
                                               [](T a, T b) { return a + std::abs(b); });

        const auto f = kinematics::forward_numeric(test::to_vector(phi), arm, tool);
        const auto g = kinematics::forward(phi, arm, tool);

        // 1. The two loop directions give the same tool pose: positions relative to the arm size,
        //    orientations absolute (largest row sum of the difference)
        const double e_tool = std::max(double(linalg::norm_inf(f.tool_pose.pos - g.pos)) / double(scale),
                                       double(linalg::norm_inf(f.tool_pose.ori - g.ori)));
        c.track("max tool pose difference", e_tool);
        c.check(e_tool <= tol_tool, [&] { return test::format("sample %d: tool poses differ by %.3g", s, e_tool); });

        // 2. Joint axes are unit vectors
        for (std::size_t i = 0; i < N; ++i) {
            const double e_unit = std::abs(double(linalg::norm2(f.z[i])) - 1.0);
            c.track("max | |z_i| - 1 |", e_unit);
            c.check(e_unit <= tol_tool, [&] { return test::format("sample %d: |z_%zu| - 1 = %.3g", s, i, e_unit); });
        }

        // 3. Finite differences of forward() against z_i x (p - p_i) and z_i x a
        if constexpr (std::is_same_v<T, double>) {
            const double h = 1e-5;
            for (std::size_t i = 0; i < N; ++i) {
                auto plus = phi, minus = phi;
                plus[i] += h;
                minus[i] -= h;
                const auto Tp = kinematics::forward(plus, arm, tool);
                const auto Tm = kinematics::forward(minus, arm, tool);

                // position, relative to the arm size
                const auto fd_pos = (T(1) / (2 * h)) * (Tp.pos - Tm.pos);
                const double e_pos = double(linalg::norm_inf(fd_pos - linalg::cross(f.z[i], f.tool_pose.pos - f.p[i])))
                                     / double(scale);
                // tool axes, unit vectors
                double e_axes = 0.0;
                for (std::size_t k = 0; k < 3; ++k) {
                    const auto fd = (T(1) / (2 * h)) * (linalg::get_col(Tp.ori, k) - linalg::get_col(Tm.ori, k));
                    const auto expected = linalg::cross(f.z[i], linalg::get_col(f.tool_pose.ori, k));
                    e_axes = std::max(e_axes, double(linalg::norm_inf(fd - expected)));
                }
                const double e_fd = std::max(e_pos, e_axes);
                c.track("max finite-difference error", e_fd);
                c.check(e_fd <= tol_fd, [&] {
                    return test::format("sample %d, joint %zu: finite differences differ by %.3g (position %.3g, axes %.3g)",
                                        s, i, e_fd, e_pos, e_axes);
                });
            }
        }
    }
    return c.summary();
}

int main()
{
    int failed = 0;
    failed += test_planar<double>(10000, 1e-12);
    failed += test_planar<float>(10000, 1e-5f);

    using enum Twist;
    // base + 3 planar + roll, tool without twist
    failed += test_numeric<double, Zero,   Zero, Plus90, Zero, Zero, Plus90>(2000, 1e-12, 1e-7, "forward_numeric 5R double");
    failed += test_numeric<float,  Zero,   Zero, Plus90, Zero, Zero, Plus90>(2000, 1e-5, 0.0, "forward_numeric 5R float");
    // mixed twists, twisted tool
    failed += test_numeric<double, Plus90, Plus90, Minus90, Zero, Plus90, Minus90, Plus90>(2000, 1e-12, 1e-7, "forward_numeric 6R double");
    // single joint
    failed += test_numeric<double, Minus90, Zero>(2000, 1e-12, 1e-7, "forward_numeric 1R double");
    return failed == 0 ? 0 : 1;
}