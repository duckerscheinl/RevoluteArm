#pragma once
#include "kinematics/numeric/jacobian.hpp"
#include "linalg/matrix.hpp"
#include "kinematics/general.hpp"
#include "kinematics/arm_geometry.hpp"

namespace kinematics {

//   Converged:     ||W e|| <= tol            target reached
//   Stalled:       ||dphi|| <= step_tol      best compromise found, target not reached exactly
//   MaxIterations: neither within max_iter
//   Failed:        dls_step returned nullopt (NaN, or lambda = 0 at a singularity)
enum class IKStatus { Converged, Stalled, MaxIterations, Failed };

template<std::floating_point T, Twist tool_twist, Twist... twists>
IKStatus dls_inplace(   std::array<T, sizeof...(twists)>& seed,
                        const Rigid<T>& target,
                        const RevoluteArm<T, twists...>& arm, 
                        const ToolLink<T,tool_twist>& tool)
{
    constexpr const std::size_t n_joints = sizeof...(twists);
    NumericForwardResult<T, n_joints> fw_res = forward_numeric(seed, arm, tool);
    Rigid<T>& current = fw_res.tool_pose;
    linalg::Vector<T,12> dx = pose_error(target,current);

}

}