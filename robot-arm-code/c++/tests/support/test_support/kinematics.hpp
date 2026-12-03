#pragma once
// Kinematics helpers shared by the arm tests.

#include <cmath>
#include <concepts>
#include "linalg/matrix.hpp"
#include "geometry/rigid.hpp"
#include "test_support/numeric.hpp"
#include "test_support/random.hpp"

namespace test {

// Random rigid transform: a rotation about z, then one about x, and a translation in [-1, 1)^3
template<std::floating_point T>
Rigid<T> random_rigid(Rng& rng)
{
    const T a = rng.angle<T>(), b = rng.angle<T>();
    const T ca = std::cos(a), sa = std::sin(a), cb = std::cos(b), sb = std::sin(b);
    const linalg::Matrix<T, 3, 3> Rz{{{{ca, -sa, T(0)}, {sa, ca, T(0)}, {T(0), T(0), T(1)}}}};
    const linalg::Matrix<T, 3, 3> Rx{{{{T(1), T(0), T(0)}, {T(0), cb, -sb}, {T(0), sb, cb}}}};
    return Rigid<T>{rng.vector<T, 3>(), Rz * Rx};
}

// The arm's vertical plane after the base rotation phi0: its horizontal unit direction (ex, ey),
// oriented towards the target. front: the base direction itself points towards the target.
struct ArmPlane {
    double ex, ey;
    bool front;
};

template<std::floating_point T>
ArmPlane arm_plane(double phi0, const linalg::Vector<T, 3>& target)
{
    const double cx = std::cos(phi0), cy = std::sin(phi0);
    const bool front = double(target[0]) * cx + double(target[1]) * cy >= 0;
    const double s = front ? 1.0 : -1.0;
    return {s * cx, s * cy, front};
}

// Approach angle of a tool z-axis within the arm plane: 0 = pointing straight down,
// positive = tilted towards the target. z = (sin theta * plane direction, -cos theta).
template<std::floating_point T>
double approach_angle(const linalg::Vector<T, 3>& z_axis, double phi0, const linalg::Vector<T, 3>& target)
{
    const ArmPlane plane = arm_plane(phi0, target);
    const double horizontal = double(z_axis[0]) * plane.ex + double(z_axis[1]) * plane.ey;
    return std::atan2(horizontal, -double(z_axis[2]));
}

// Approach angle of a tool pose, measured towards its own position
template<std::floating_point T>
double approach_angle(const Rigid<T>& pose, double phi0)
{
    return approach_angle(linalg::get_col(pose.ori, 2), phi0, pose.pos);
}

}  // namespace test