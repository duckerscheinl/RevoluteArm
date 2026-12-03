// Tests for kinematics/analytic/planar.hpp (planar arm with two links).
//
// Conventions assumed:
//  - forward() returns a homogeneous 3-vector (1, x, y); y is the height above the shoulder
//  - phi1 = 0 means link 1 points along +y; angles are counterclockwise
//  - phi2 is measured relative to link 1
//  - inverse() returns two optional slots:
//      slot 1 ("up"):   the elbow lies above the line from the shoulder to the target,
//                       i.e. on its counterclockwise side for targets with x >= 0 and on
//                       its clockwise side for x < 0
//      slot 0 ("down"): the mirror image below the line
//    A slot is empty if the target is unreachable, or if that branch would put the
//    elbow below the table (the shoulder sits at table height, so the elbow height
//    is R1 cos(phi1) and must not be negative).

#include <cmath>
#include <cstdint>
#include <numbers>
#include "kinematics/analytic/planar.hpp"
#include "test_support/check.hpp"
#include "test_support/numeric.hpp"
#include "test_support/random.hpp"

using namespace kinematics;

constexpr std::uint64_t seed = 42;

template<typename T>
static bool near(T a, T b, T tol) { return std::abs(a - b) <= tol; }

// ---------------------------------------------------------------- fixed cases

template<typename T>
int test_known_configurations(T tol)
{
    test::Checker c(test::format("planar fixed cases %s", sizeof(T) == 4 ? "float" : "double"));
    const T pi = std::numbers::pi_v<T>;
    const T R1 = 2, R2 = 1;

    // Forward kinematics, computed by hand
    auto v = planar::forward(R1, T(0), R2, T(0));
    c.check(near(v[1], T(0), tol) && near(v[2], T(3), tol), "forward: straight up");
    v = planar::forward(R1, T(0), R2, -pi / 2);
    c.check(near(v[1], T(1), tol) && near(v[2], T(2), tol), "forward: elbow -90 deg");
    v = planar::forward(R1, pi / 2, R2, T(0));
    c.check(near(v[1], T(-3), tol) && near(v[2], T(0), tol), "forward: shoulder +90 deg");
    v = planar::forward(R1, T(0.3), R2, T(-1.1));
    c.check(near(v[0], T(1), tol), "forward: homogeneous coordinate");

    // Target (1, 2): the "up" slot is link 1 straight up with the elbow at -90 deg,
    // the "down" slot is the mirror image, with the elbow still above the table.
    auto s = planar::inverse(T(1), T(2), R1, R2);
    c.check(s[1].has_value() && near((*s[1])[0], T(0), tol) && near((*s[1])[1], -pi / 2, tol),
            "inverse (1,2): up slot is (0, -90 deg)");
    c.check(s[0].has_value() && near((*s[0])[1], pi / 2, tol), "inverse (1,2): down slot exists with elbow +90 deg");

    // Target on the table, far right: the down branch would put the elbow below the table
    s = planar::inverse(T(2.5), T(0), R1, R2);
    c.check(s[1].has_value(), "inverse (2.5,0): up slot exists");
    c.check(!s[0].has_value(), "inverse (2.5,0): down slot empty (elbow below table)");

    // Unreachable targets: both slots empty
    const auto far_away = planar::inverse(T(0), T(3.5), R1, R2);    // beyond R1 + R2
    const auto too_near = planar::inverse(T(0), T(0.5), R1, R2);    // inside R1 - R2
    c.check(!far_away[0] && !far_away[1], "inverse: too far, both slots empty");
    c.check(!too_near[0] && !too_near[1], "inverse: too close, both slots empty");

    // Exactly at the singularities both slots exist and coincide (pointing straight up)
    const T S1 = 3, S2 = 2;
    const auto stretched = planar::inverse(T(0), S1 + S2, S1, S2);
    c.check(stretched[0] && stretched[1], "inverse: both slots at full stretch");
    if (stretched[0] && stretched[1])
        c.check(near((*stretched[0])[0], (*stretched[1])[0], tol) && near((*stretched[0])[1], (*stretched[1])[1], tol),
                "inverse: slots coincide at full stretch");
    const auto folded = planar::inverse(T(0), S1 - S2, S1, S2);
    c.check(folded[0] && folded[1], "inverse: both slots at full fold");
    if (folded[0] && folded[1])
        c.check(std::isfinite((*folded[0])[0]) && std::isfinite((*folded[1])[1]), "inverse: finite at full fold");
    return c.summary();
}

// ------------------------------------------------------------ randomized test

// Targets are generated from random joint angles with the elbow above the table, so they are
// reachable by construction, and the original configuration must be among the solutions.
// Everything is checked with planar::forward itself, no separate geometry:
//  - every filled slot reaches the target,
//  - every filled slot has its elbow above the table (elbow = forward with R2 = 0),
//  - the original angles are found,
//  - slot 1 holds the elbow-up branch: if both slots are filled, its elbow is the higher one;
//    if only one is, its elbow lies above (slot 1) or below (slot 0) the line to the target.
// Near full stretch or fold both branches coincide, so the branch checks are skipped there.
template<typename T>
int test_random(int n, T tol)
{
    test::Checker c(test::format("planar random %s", sizeof(T) == 4 ? "float" : "double"));
    const double pi = std::numbers::pi;

    for (int i = 0; i < n; ++i) {
        test::Rng rng(seed, std::uint64_t(i));
        c.sample();
        const T R1 = rng.uniform<T>(T(0.5), T(10)), R2 = rng.uniform<T>(T(0.5), T(10));
        const T phi1 = rng.uniform<T>(T(-pi / 2), T(pi / 2));          // elbow above the table
        const T phi2 = rng.angle<T>();
        const auto t = planar::forward(R1, phi1, R2, phi2);
        const T x = t[1], y = t[2];
        const double scale = double(R1 + R2);
        auto id = [&] { return test::format("sample %d: R1=%g R2=%g phi=(%g, %g)", i, double(R1), double(R2),
                                            double(phi1), double(phi2)); };

        // branches coincide near full stretch or fold, "above the line" is undefined at x = 0
        const bool distinct = std::abs(std::sin(double(phi2))) > 1e-3 && std::abs(double(x)) > 1e-3 * scale;

        const auto s = planar::inverse(x, y, R1, R2);
        bool found = false;
        std::array<T, 2> elbow_y{};
        for (std::size_t slot = 0; slot < 2; ++slot) {
            if (!s[slot]) continue;
            const auto [p1, p2] = *s[slot];
            const auto tip = planar::forward(R1, p1, R2, p2);
            const auto elbow = planar::forward(R1, p1, T(0), p2);

            const double err = std::hypot(double(tip[1] - x), double(tip[2] - y)) / scale;
            c.track("max relative tip error", err);
            if (!c.check(err <= double(tol), [&] { return id() + test::format(", slot %zu misses the target by %g", slot, err); }))
                c.log("tip", "sample,R1,R2,phi1,phi2,slot,error", i, R1, R2, phi1, phi2, slot, err);
            c.check(double(elbow[2]) >= -double(tol) * scale,
                    [&] { return id() + test::format(", slot %zu puts the elbow below the table", slot); });

            // above (> 0) or below (< 0) the line from the shoulder to the target, oriented by x
            const double side = (double(x) * double(elbow[2]) - double(y) * double(elbow[1])) * (x >= 0 ? 1.0 : -1.0);
            if (distinct && s[0].has_value() != s[1].has_value())
                c.check((side > 0) == (slot == 1), [&] { return id() + ", single branch in the wrong slot"; });

            elbow_y[slot] = elbow[2];
            found = found || (std::abs(test::angle_diff(double(p1), double(phi1))) < 1e-3
                              && std::abs(test::angle_diff(double(p2), double(phi2))) < 1e-3);
        }
        if (distinct && s[0] && s[1])
            c.check(elbow_y[1] > elbow_y[0], [&] { return id() + ", slot 1 is not the higher elbow"; });
        if (distinct)
            c.check(found, [&] { return id() + ", original configuration not found"; });
    }
    return c.summary();
}

int main()
{
    int failed = 0;
    failed += test_known_configurations<double>(1e-12);
    failed += test_known_configurations<float>(1e-5f);
    failed += test_random<double>(100000, 1e-12);
    failed += test_random<float>(100000, 5e-5f);
    return failed == 0 ? 0 : 1;
}