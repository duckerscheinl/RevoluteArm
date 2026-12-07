// Tests for the analytic inverse kinematics of the 4R arm (base rotation + planar 3R),
// kinematics::inverse(pos, theta, arm, tool), checked against the general forward kinematics
// kinematics::forward(phi, arm, tool), which returns the full pose of the tool frame.
//
// Geometry (DH-style, see arm_geometry.hpp):
//   Arm<T>({0, a_sh, R1, R2}, {h, o_sh, o_el, o_wr})
//     link 0: base column, height h along the base axis
//     link 1: base -> shoulder, twist +90 deg, radial shoulder offset a_sh (0 here), lateral offset o_sh
//     link 2: upper arm R1, lateral offset o_el
//     link 3: forearm R2, lateral offset o_wr
//   Tool<T>(q_x, q_y, q_z): tool point in the tool's own frame (twist applied first):
//     q_z along the approach direction (tool z), q_x along the tool's common normal,
//     q_y along the tool's y-axis, which is the wrist axis for the +90 deg tool twist
//
// Conventions assumed:
//  - forward() returns the tool pose as Rigid<T>: pos = tool position,
//    column 2 of ori = tool z (approach direction)
//  - the analytic side (inverse, Branch::angles(), forward) uses std::array<T, 4> angles,
//    forward_numeric takes linalg::Vector<T, 4>; test::to_vector converts between them
//  - theta: approach angle, 0 = tool pointing straight down; within the arm's plane the tool
//    points along (sin theta, -cos theta), with the plane's horizontal axis oriented towards
//    the target
//  - the solver keeps only configurations with the elbow at or above shoulder height
//
// For every filled solution slot the test checks:
//  1. the tool position equals the target
//  2. the tool's z-axis is the requested approach direction
//  3. the elbow is not below the shoulder
//  4. the branch flags agree with the geometry:
//     reach_front - the arm's plane points towards the target
//     elbow_up    - the elbow lies above the line from shoulder to wrist (within the arm's plane)
// Random targets are generated from random joint angles via forward kinematics, so they are
// reachable by construction, and the original configuration must appear among the solutions.
// Joint positions (shoulder, elbow, wrist) are the points p_1, p_2, p_3 of forward_numeric.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <string>
#include "kinematics/analytic/base+3planar.hpp"
#include "kinematics/general.hpp"
#include "test_support/check.hpp"
#include "test_support/kinematics.hpp"
#include "test_support/numeric.hpp"
#include "test_support/random.hpp"
#include "linalg/norms.hpp"

using namespace kinematics;
using arm4R_bnp::Arm;
using arm4R_bnp::Flags;
template<typename T>
using Tool = ToolLink<T, Twist::Plus90>;

constexpr std::uint64_t seed = 3;

template<std::floating_point T>
struct Geometry {
    T h;                           // base height
    T R1, R2;                      // upper arm, forearm
    T tool_len, tool_cn, tool_lat; // tool along the approach, its common normal, and the wrist axis
    std::array<T, 3> offsets;      // lateral offsets along shoulder, elbow, wrist axes
};

template<std::floating_point T>
Geometry<T> random_geometry(test::Rng& rng)
{
    return Geometry<T>{rng.sometimes_zero(T(0.5)),
                       rng.uniform<T>(T(0.5), T(2.5)), rng.uniform<T>(T(0.5), T(2.5)),
                       rng.uniform<T>(T(0.1), T(0.7)), rng.sometimes_zero(T(0.1)), rng.sometimes_zero(T(0.1)),
                       {rng.sometimes_zero(T(0.1)), rng.sometimes_zero(T(0.1)), T(0)}};
}

template<std::floating_point T>
Arm<T> make_arm(const Geometry<T>& g)
{
    return Arm<T>({T(0), T(0), g.R1, g.R2}, {g.h, g.offsets[0], g.offsets[1], g.offsets[2]});
}

template<std::floating_point T>
Tool<T> make_tool(const Geometry<T>& g) { return Tool<T>(g.tool_cn, g.tool_lat, g.tool_len); }

template<std::floating_point T>
T total_offset(const Geometry<T>& g) { return g.offsets[0] + g.offsets[1] + g.offsets[2] + g.tool_lat; }

template<std::floating_point T>
double scale_of(const Geometry<T>& g) { return double(g.h + g.R1 + g.R2 + g.tool_len + g.tool_cn + total_offset(g)); }

// ------------------------------------------------------------ checks of one solution

struct Errors { double pos = 0, dir = 0; bool below_shoulder = false, wrong_front = false, wrong_elbow = false; };

template<std::floating_point T>
Errors evaluate(const Geometry<T>& g, const Arm<T>& arm, const Tool<T>& tool, const linalg::Vector<T, 3>& pos,
                T theta, const arm4R_bnp::Branch<T>& sol, double side_tol)
{
    Errors e;
    const auto& phi = sol.angles();
    const double scale = scale_of(g);
    const auto f = forward_numeric(test::to_vector(phi), arm, tool);
    const auto target = test::to_double(pos);

    // 1. position
    e.pos = double(linalg::norm2(test::to_double(f.tool_pose.pos) - target)) / scale;

    // 2. approach direction = tool z-axis
    const auto plane = test::arm_plane(double(phi[0]), target);
    const double s = std::sin(double(theta)), c = std::cos(double(theta));
    linalg::Vector<double, 3> dir{{s * plane.ex, s * plane.ey, -c}};
    e.dir = double(linalg::norm2(test::to_double(linalg::get_col(f.tool_pose.ori, 2)) - dir));

    // 3. elbow not below the shoulder (shoulder = p_1, elbow = p_2, wrist = p_3)
    const auto shoulder = test::to_double(f.p[1]), elbow = test::to_double(f.p[2]), wrist = test::to_double(f.p[3]);
    e.below_shoulder = elbow[2] < shoulder[2] - side_tol * scale;

    // 4. flags; in-plane coordinates relative to the shoulder (x towards the target, z up)
    const double tx = target[0] * std::cos(double(phi[0])) + target[1] * std::sin(double(phi[0]));
    if (std::abs(tx) > side_tol * scale)
        e.wrong_front = sol.flags()[Flags::reach_front_i] != plane.front;

    auto in_plane = [&](const linalg::Vector<double, 3>& p) {
        return std::array<double, 2>{(p[0] - shoulder[0]) * plane.ex + (p[1] - shoulder[1]) * plane.ey, p[2] - shoulder[2]};
    };
    const auto el = in_plane(elbow), wr = in_plane(wrist);
    const double cross = wr[0] * el[1] - wr[1] * el[0];       // > 0: elbow counterclockwise of shoulder->wrist
    const double side_of_up = wr[0] >= 0 ? 1.0 : -1.0;          // "above the line" within the plane
    if (std::abs(cross) > side_tol * scale * scale && std::abs(wr[0]) > side_tol * scale)
        e.wrong_elbow = sol.flags()[Flags::elbow_up_i] != (cross * side_of_up > 0);
    return e;
}

// All checks of one solution; id describes the case for failure messages
template<std::floating_point T>
void check_solution(test::Checker& c, const Geometry<T>& g, const Arm<T>& arm, const Tool<T>& tool,
                    const linalg::Vector<T, 3>& pos, T theta, const arm4R_bnp::Branch<T>& sol,
                    double pos_tol, double dir_tol, double side_tol, const std::string& id)
{
    const Errors e = evaluate(g, arm, tool, pos, theta, sol, side_tol);
    bool finite = true;
    for (T x : sol.angles()) finite = finite && std::isfinite(x);
    c.track("max position error", e.pos);
    c.track("max direction error", e.dir);
    c.check(finite, [&] { return id + ": non-finite joint angle"; });
    c.check(e.pos <= pos_tol, [&] { return id + test::format(": misses the target by %.3g (tol %.3g)", e.pos, pos_tol); });
    c.check(e.dir <= dir_tol, [&] { return id + test::format(": tool z-axis off by %.3g (tol %.3g)", e.dir, dir_tol); });
    c.check(!e.below_shoulder, [&] { return id + ": elbow below the shoulder"; });
    c.check(!e.wrong_front, [&] { return id + ": reach_front flag disagrees with the geometry"; });
    c.check(!e.wrong_elbow, [&] { return id + ": elbow_up flag disagrees with the geometry"; });
}

// ------------------------------------------------------------ fixed cases

template<std::floating_point T>
int test_edge_cases(T tol)
{
    test::Checker c(test::format("4R edge cases %s", sizeof(T) == 4 ? "float" : "double"));
    const T pi = std::numbers::pi_v<T>;
    const Geometry<T> g{T(0), T(2), T(1), T(0.5), T(0), T(0), {T(0), T(0), T(0)}};
    const auto arm = make_arm(g);
    const auto tool = make_tool(g);

    auto count = [](const arm4R_bnp::Solutions<T>& s) {
        return std::count_if(s.begin(), s.end(), [](const auto& o) { return o.has_value(); });
    };
    // at least one solution, and every solution passes all checks
    auto expect_solutions = [&](const Geometry<T>& gg, const Arm<T>& a, const Tool<T>& t,
                                const linalg::Vector<T, 3>& pos, T theta, const char* name) {
        const auto s = inverse<T>(pos, theta, a, t);
        c.check(count(s) >= 1, test::format("%s: has a solution", name));
        for (std::size_t si = 0; si < s.size(); ++si)
            if (s[si]) check_solution(c, gg, a, t, pos, theta, *s[si], double(tol), double(tol) * 10, 1e-6,
                                      test::format("%s, slot %zu", name, si));
    };

    c.check(count(inverse<T>({{T(10), T(0), T(0)}}, T(0), arm, tool)) == 0, "target out of reach gives no solution");
    expect_solutions(g, arm, tool, {{T(1.5), T(0.5), T(0)}}, T(0), "drawing target on the table");
    expect_solutions(g, arm, tool, {{T(0), T(0), T(2)}}, T(0), "target above the base axis");
    expect_solutions(g, arm, tool, {{T(3.5), T(0), T(0)}}, pi / 2, "full stretch, horizontal approach");

    const Geometry<T> go{T(0), T(2), T(1), T(0.5), T(0), T(0), {T(0.1), T(0.05), T(0.05)}};
    const auto armo = make_arm(go);
    c.check(count(inverse<T>({{T(0.1), T(0), T(1)}}, T(0), armo, tool)) == 0,
            "target inside the offset circle gives no solution");
    expect_solutions(go, armo, tool, {{T(1.2), T(-0.7), T(0)}}, T(0), "target with lateral offsets");

    const Geometry<T> gh{T(0.4), T(2), T(1), T(0.5), T(0), T(0), {T(0), T(0), T(0)}};
    expect_solutions(gh, make_arm(gh), tool, {{T(1.0), T(1.0), T(0.2)}}, T(0), "base height");

    const Geometry<T> gt{T(0), T(2), T(1), T(0.5), T(0.1), T(0), {T(0), T(0), T(0)}};
    expect_solutions(gt, arm, make_tool(gt), {{T(1.5), T(0.3), T(0.2)}}, T(0.4), "tool with common-normal offset");

    expect_solutions(g, arm, tool, {{T(0.2), T(0), T(1.5)}}, T(1.2), "wrist behind the base axis");
    return c.summary();
}

// ------------------------------------------------------------ randomized test

template<std::floating_point T>
int test_random(int n, T tol, double side_tol)
{
    test::Checker c(test::format("4R random %s", sizeof(T) == 4 ? "float" : "double"));
    const double pi = std::numbers::pi;

    for (int i = 0; i < n; ++i) {
        test::Rng rng(seed, std::uint64_t(i));
        const auto g = random_geometry<T>(rng);
        const auto arm = make_arm(g);
        const auto tool = make_tool(g);

        // random configuration; sometimes close to full stretch or full fold
        double p2;
        const double u = rng.uniform<double>();
        if (u < 0.15)      p2 = std::pow(10.0, -1 - 5 * rng.uniform<double>()) * (rng.chance(0.5) ? 1 : -1);
        else if (u < 0.3)  p2 = (pi - std::pow(10.0, -1 - 3 * rng.uniform<double>())) * (rng.chance(0.5) ? 1 : -1);
        else               p2 = rng.angle<double>();
        const std::array<T, 4> phi_true{rng.angle<T>(), rng.angle<T>(), T(p2), rng.angle<T>()};

        // keep configurations the solver accepts: elbow not below the shoulder
        const auto f = forward_numeric(test::to_vector(phi_true), arm, tool);
        if (f.p[2][2] < f.p[1][2]) { c.skip(); continue; }

        const linalg::Vector<T, 3> pos = f.tool_pose.pos;
        if (std::hypot(double(pos[0]), double(pos[1])) <= double(total_offset(g)) * (1 + 1e-6)) { c.skip(); continue; }
        const T theta = T(test::approach_angle(f.tool_pose, double(phi_true[0])));
        c.sample();

        const auto sol = inverse<T>(pos, theta, arm, tool);

        // Near the singularities the problem itself is ill-conditioned; allow a larger error there
        const bool near_singular = std::abs(p2) < 1e-2 || std::abs(std::abs(p2) - pi) < 1e-2;
        const double pos_tol = double(tol) * (near_singular ? 100.0 : 1.0);
        const std::string id = test::format("sample %d (phi = %g, %g, %g, %g)", i, double(phi_true[0]),
                                            double(phi_true[1]), double(phi_true[2]), double(phi_true[3]));

        bool found = false;
        for (std::size_t si = 0; si < sol.size(); ++si) {
            const auto& slot = sol[si];
            if (!slot) continue;
            check_solution(c, g, arm, tool, pos, theta, *slot, pos_tol, double(tol) * 100, side_tol,
                           id + test::format(", slot %zu", si));
            bool same = true;
            for (std::size_t k = 0; k < 4; ++k)
                same = same && std::abs(test::angle_diff(double(slot->angles()[k]), double(phi_true[k]))) < 1e-3;
            found = found || same;
        }
        if (!near_singular)
            c.check(found, [&] { return id + ": original configuration not among the solutions"; });
    }
    return c.summary();
}

int main()
{
    int failed = 0;
    failed += test_edge_cases<double>(1e-12);
    failed += test_edge_cases<float>(1e-5f);
    failed += test_random<double>(50000, 1e-12, 1e-9);
    failed += test_random<float>(50000, 1e-5f, 1e-4);
    return failed == 0 ? 0 : 1;
}