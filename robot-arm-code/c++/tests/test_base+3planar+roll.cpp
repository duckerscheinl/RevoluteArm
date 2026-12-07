// Randomized test for the 5R solver (base + planar 3R + wrist roll), arm5R_bnpr::inverse.
//
// Targets come from random joint angles via forward kinematics, so they are reachable by
// construction. From the resulting tool pose the test takes
//   - the tool position          -> target
//   - the tool x-axis            -> x_target
//   - the approach angle theta   (tool z-axis: 0 = pointing straight down, tilted within the
//                                 arm's plane towards the target for theta > 0)
// For every returned solution it runs the forward kinematics again and checks
//   1. the tool position equals the target,
//   2. the tool z-axis has the requested approach angle within that solution's arm plane,
//   3. the tool x-axis is x_target (or -x_target for flipped solutions) projected onto the plane
//      perpendicular to the tool z-axis.
// In addition, one of the solutions must reproduce the original pose exactly: position,
// tool x-axis and tool z-axis.
// Joint positions for the elbow check are the points p_i of forward_numeric, which takes
// linalg::Vector angles; the analytic side (inverse, angles(), forward) uses std::array.
// Targets close to the base axis are skipped (see below).
// All geometric checks are done in double, also for float solutions.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <string>
#include "kinematics/analytic/base+3planar+roll.hpp"
#include "kinematics/general.hpp"
#include "test_support/check.hpp"
#include "test_support/kinematics.hpp"
#include "test_support/numeric.hpp"
#include "test_support/random.hpp"
#include "linalg/norms.hpp"
#include "linalg/special_products.hpp"

using namespace kinematics;
using arm5R_bnpr::Arm;
using arm5R_bnpr::Flags;
using arm5R_bnpr::Tool;
using Vec = linalg::Vector<double, 3>;

constexpr std::uint64_t seed = 11;

template<std::floating_point T>
int test_random(int n, double tol, double conv_tol)
{
    test::Checker c(test::format("5R random %s", sizeof(T) == 4 ? "float" : "double"));
    const double pi = std::numbers::pi;

    for (int i = 0; i < n; ++i) {
        test::Rng rng(seed, std::uint64_t(i));

        // random geometry: link lengths, small lateral offsets, sometimes a base height,
        // roll link with offsets, tool with axial length and sometimes a radial offset
        const T h = rng.sometimes_zero(T(0.5));
        const T R1 = rng.uniform<T>(T(0.5), T(2.5)), R2 = rng.uniform<T>(T(0.5), T(2.5));
        const T roll_cn = rng.sometimes_zero(T(0.1));
        const T roll_ra = rng.uniform<T>(T(0.05), T(0.35));
        const std::array<T, 3> off{rng.sometimes_zero(T(0.1)), rng.sometimes_zero(T(0.1)), T(0)};
        const Arm<T> arm({T(0), T(0), R1, R2, roll_cn}, {h, off[0], off[1], off[2], roll_ra});
        const Tool<T> tool(rng.uniform<T>(T(0.05), T(0.25)), rng.sometimes_zero(T(0.05)));
        const double scale = double(h + R1 + R2 + roll_cn + roll_ra + off[0] + off[1]
                                    + tool.translation()[0] + tool.translation()[2]);

        // random configuration; in a quarter of the samples the approach is vertical (closed form)
        auto phi = rng.angles<T, 5>();
        const bool want_vertical = rng.chance(0.25);
        if (want_vertical) phi[3] = T(-double(phi[1]) - double(phi[2]));

        // the solver keeps only configurations with the elbow not below the shoulder
        const auto f = forward_numeric(test::to_vector(phi), arm, tool);
        if (f.p[2][2] < f.p[1][2]) { c.skip(); continue; }

        const Vec target = test::to_double(f.tool_pose.pos);
        const Vec x0 = test::to_double(linalg::get_col(f.tool_pose.ori, 0));
        const Vec z0 = test::to_double(linalg::get_col(f.tool_pose.ori, 2));
        // Close to the base axis "tilted towards the target" becomes ambiguous (the roll-axis point
        // and the tool point can lie on different sides of the base axis), and the fixed-point
        // iteration converges slowly. Keep targets well away from it.
        const double near_axis = 2.0 * double(off[0] + off[1] + roll_cn + roll_ra
                                              + tool.translation()[0] + tool.translation()[2]);
        if (std::hypot(target[0], target[1]) <= near_axis) { c.skip(); continue; }

        double theta = test::approach_angle(z0, double(phi[0]), target);
        if (want_vertical && std::abs(theta) < 1e-9) theta = 0.0;
        c.sample();

        const auto sols = arm5R_bnpr::inverse(f.tool_pose.pos, T(theta), linalg::get_col(f.tool_pose.ori, 0),
                                              arm, tool, T(1), T(conv_tol), 50);

        // Near full stretch or fold the problem is ill-conditioned; allow a larger error there.
        // Close to full stretch the iterated roll-axis point can also land just outside the
        // reachable range, so the original pose may be missing there.
        const double p2 = std::remainder(double(phi[2]), 2 * pi);
        const bool near_singular = std::abs(p2) < 0.06 || std::abs(std::abs(p2) - pi) < 0.06;
        const double pos_tol = tol * (near_singular ? 100.0 : 1.0);
        auto id = [&] {
            return test::format("sample %d (phi = %g, %g, %g, %g, %g, theta = %g)", i, double(phi[0]), double(phi[1]),
                                double(phi[2]), double(phi[3]), double(phi[4]), theta);
        };

        bool found = false;
        for (std::size_t si = 0; si < sols.size(); ++si) {
            const auto& slot = sols[si];
            if (!slot) continue;
            const auto& ang = slot->angles();
            const auto m = forward(ang, arm, tool);
            const Vec p = test::to_double(m.pos);
            const Vec x = test::to_double(linalg::get_col(m.ori, 0));
            const Vec z = test::to_double(linalg::get_col(m.ori, 2));

            // 1. position
            const double e_pos = linalg::norm2(p - target) / scale;
            // 2. approach angle within this solution's arm plane
            const double e_z = std::abs(test::angle_diff(test::approach_angle(z, double(ang[0]), target), theta));
            // 3. tool x-axis = projection of (+-) x_target onto the plane perpendicular to z
            const double sgn = slot->flags()[Flags::tool_flip_i] ? -1.0 : 1.0;
            const Vec k = sgn * x0;
            const Vec proj = k - linalg::dot(k, z) * z;
            const double e_x = linalg::norm2(x - (1.0 / linalg::norm2(proj)) * proj);

            c.track("max position error", e_pos);
            c.track("max approach angle error", e_z);
            c.track("max x-axis error", e_x);
            if (!c.check(e_pos <= pos_tol, [&] { return id() + test::format(", slot %zu: misses the target by %.3g", si, e_pos); }))
                c.log("position", "sample,slot,phi0,phi1,phi2,phi3,phi4,theta,error", i, si, phi[0], phi[1], phi[2],
                      phi[3], phi[4], theta, e_pos);
            c.check(e_z <= tol * 100, [&] { return id() + test::format(", slot %zu: approach angle off by %.3g", si, e_z); });
            c.check(e_x <= tol * 100, [&] { return id() + test::format(", slot %zu: tool x-axis off by %.3g", si, e_x); });

            // the original pose: same position, x-axis and z-axis
            if (!slot->flags()[Flags::tool_flip_i]
                && linalg::norm2(p - target) / scale < 1e-3 && linalg::norm2(x - x0) < 1e-3 && linalg::norm2(z - z0) < 1e-3)
                found = true;
        }
        if (!near_singular)
            c.check(found, [&] { return id() + ": original pose not among the solutions"; });
    }
    return c.summary();
}

int main()
{
    int failed = 0;
    failed += test_random<double>(20000, 1e-11, 1e-13);
    failed += test_random<float>(20000, 1e-5, 1e-6);
    return failed == 0 ? 0 : 1;
}