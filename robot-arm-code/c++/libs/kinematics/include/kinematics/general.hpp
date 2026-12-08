#pragma once
#include <concepts>
#include <array>
#include <cstddef>
#include <type_traits>
#include "kinematics/arm_geometry.hpp"
#include "linalg/matrix.hpp"
#include "geometry/rigid.hpp"

namespace kinematics {

template<std::floating_point T, Twist tool_twist, Twist... twists>
Rigid<T> forward(std::type_identity_t<const std::array<T, sizeof...(twists)>&> phi, const RevoluteArm<T, twists...>& arm, const ToolLink<T,tool_twist>& tool)
{
    constexpr std::size_t n = sizeof...(twists);
    const std::array<Link<T>,n>& links = arm.links();
    Rigid<T> res = tool.bridge_trafo();
    for (std::size_t i=n; i-->0;){
        res = links[i].transform(phi[i])*res;
    }
    res = arm.world_trafo()*res;
    return res;
}

template<std::floating_point T, std::size_t n_joints>
struct NumericForwardResult {
    std::array<linalg::Vector<T,3>, n_joints> z;   // joint rotation axes, world
    std::array<linalg::Vector<T,3>, n_joints> p;   // points on the axes, world
    Rigid<T> tool_pose;             // tool pose, world
};

template<std::floating_point T, Twist tool_twist, Twist... twists>
void forward_numeric_inplace(   NumericForwardResult<T, sizeof...(twists)>& res,
                                std::type_identity_t<const linalg::Vector<T, sizeof...(twists)>&> phi,
                                const RevoluteArm<T, twists...>& arm,
                                const ToolLink<T,tool_twist>& tool)
{
    constexpr std::size_t n = sizeof...(twists);
    const std::array<Link<T>,n>& links = arm.links();
    Rigid<T> frame = arm.world_trafo();
    for(std::size_t i = 0; i < n; i++){
        frame = frame*links[i].transform(phi[i]);
        res.p[i] = frame.pos;
        res.z[i] = linalg::get_col(frame.ori,2);
    }
    frame = frame*tool.bridge_trafo();
    res.tool_pose = frame;
}

template<std::floating_point T, Twist tool_twist, Twist... twists>
NumericForwardResult<T, sizeof...(twists)> forward_numeric( std::type_identity_t<const linalg::Vector<T, sizeof...(twists)>&> phi,
                                                            const RevoluteArm<T, twists...>& arm,
                                                            const ToolLink<T,tool_twist>& tool)
{
    constexpr std::size_t n = sizeof...(twists);
    NumericForwardResult<T, n> res;
    forward_numeric_inplace(res, phi, arm, tool);
    return res;
}

}