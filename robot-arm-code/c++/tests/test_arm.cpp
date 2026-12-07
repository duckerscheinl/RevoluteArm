#include <array>
#include <iostream>
#include "linalg/matrix.hpp"
#include "linalg/norms.hpp"
#include "geometry/rigid.hpp"
#include "kinematics/arm_geometry.hpp"
#include "kinematics/arm_geometry_io.hpp"
using namespace kinematics;

constexpr Rigid<float> world_trafo{linalg::Vector<float,3>{{2,6,10}},
                                   linalg::Matrix<float,3,3>{{{{3,4,5},{7,8,9},{11,12,13}}}}};
constexpr std::array<float, 3> offsets_ra{0,1,2};
constexpr std::array<float, 3> offsets_cn{0,3,0};
constexpr RevoluteArm<float, Twist::Plus90, Twist::Zero, Twist::Zero> arm{offsets_cn, offsets_ra, world_trafo};
static_assert(linalg::norm_el(arm.world_trafo().pos - world_trafo.pos)
            + linalg::norm_el(arm.world_trafo().ori - world_trafo.ori) < float(1e-16));
// links: offsets in the right order (cn and ra differ, so swapped arguments are caught) and twists
static_assert(arm.links()[0].transl_cn() == 0.0f && arm.links()[0].transl_ra() == 0.0f);
static_assert(arm.links()[1].transl_cn() == 3.0f && arm.links()[1].transl_ra() == 1.0f);
static_assert(arm.links()[2].transl_cn() == 0.0f && arm.links()[2].transl_ra() == 2.0f);
static_assert(arm.links()[0].twist_angle() == Twist::Plus90);
static_assert(arm.links()[1].twist_angle() == Twist::Zero);
static_assert(arm.links()[2].twist_angle() == Twist::Zero);

int main()
{
    std::cout << arm;
    return 0;
}